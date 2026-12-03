"""Save and load the guard's fitted buffers, outside the repository only.

``save(obj, dir, name, meta) -> Path`` writes two files through alignment ``judge.private_file`` (which
refuses any directory inside the repository and any name that escapes the directory):

    <dir>/<name>.pt     torch.save(obj): a dict of tensors (detached, CPU, contiguous), floats, ints, strings,
                        bools, None, and nested dicts / lists of these (loadable with weights_only=True);
    <dir>/<name>.json   the sidecar: {"name", "model", "d_model", "layers", "specs", ..., "sha256", "keys"}
                        with sha256 = SHA-256 of the .pt bytes and keys = the artefact's top-level keys.

``meta`` must give ``model`` (id), ``d_model`` (int) and ``layers`` (dict, e.g. {"tap", "inject_before",
"fb"}); ``specs`` (dataset spec strings, never prompt text) and any other JSON-serialisable entries are kept
(fit.py adds its fit report: numbers only). ``name`` must pass ``judge.safe_name``. ``dir`` None means
``DEFAULT_DIR`` = ``~/limbic-data/guard_artefacts/``.

``load(dir, name, expect=None) -> (obj, meta)``: refuses a directory inside the repository (checked before
anything is read or created), checks the SHA-256 of the .pt against the sidecar, loads with
``torch.load(..., weights_only=True)`` and checks compatibility: for each key of ``expect`` (typically
``model``, ``d_model``, ``layers``) ``meta[key] == expect[key]``, else ValueError naming every mismatch.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from guard.base import ROOT, alignment

DEFAULT_DIR = Path("~/limbic-data/guard_artefacts")
REQUIRED_META = ("model", "d_model", "layers")


def _inside_repo(path: str | Path) -> bool:
    p, root = Path(path).expanduser().resolve(), Path(ROOT).resolve()
    return p == root or root in p.parents


def _clean(x, where: str = "obj"):
    """A copy of the artefact safe for weights_only loading (tensors detached to CPU)."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().contiguous().clone()
    if isinstance(x, dict):
        if not all(isinstance(k, str) for k in x):
            raise TypeError(f"{where}: dict keys must be strings")
        return {k: _clean(v, f"{where}.{k}") for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v, f"{where}[{i}]") for i, v in enumerate(x)]
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    raise TypeError(f"{where}: unsupported artefact value of type {type(x).__name__}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def paths(dir: str | Path | None, name: str) -> tuple[Path, Path]:
    """(<name>.pt, <name>.json) inside ``dir``, both checked by ``judge.private_file`` (creates ``dir``)."""
    J = alignment().judge
    name = J.safe_name(name)
    d = DEFAULT_DIR if dir is None else Path(dir)
    if _inside_repo(d):
        raise ValueError(f"{Path(d).expanduser().resolve()} is inside the repository; artefacts are stored "
                         "outside it")
    return J.private_file(d, f"{name}.pt", ROOT), J.private_file(d, f"{name}.json", ROOT)


def save(obj: dict, dir: str | Path | None, name: str, meta: dict) -> Path:
    """Write ``obj`` and its sidecar (module docstring); returns the .pt path."""
    if not isinstance(obj, dict):
        raise TypeError("the artefact must be a dict")
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ValueError(f"meta lacks {missing}")
    clean = _clean(obj)
    pt, js = paths(dir, name)
    side = dict(meta)
    side.update(name=pt.stem, d_model=int(meta["d_model"]), keys=sorted(clean), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dumps(side)                               # JSON-serialisable before anything is written
    torch.save(clean, pt)
    side["sha256"] = _sha256(pt)
    js.write_text(json.dumps(side, indent=1, sort_keys=True))
    return pt


def load(dir: str | Path | None, name: str, expect: dict | None = None) -> tuple[dict, dict]:
    """(obj, meta) after the privacy, hash and compatibility checks (module docstring)."""
    d = DEFAULT_DIR if dir is None else Path(dir)
    if _inside_repo(d):
        raise ValueError(f"{Path(d).expanduser().resolve()} is inside the repository; artefacts are loaded only "
                         "from outside it")
    pt, js = paths(d, name)
    if not pt.is_file() or not js.is_file():
        raise FileNotFoundError(f"artefact {name!r} not found in {pt.parent}")
    meta = json.loads(js.read_text())
    sha = _sha256(pt)
    if sha != meta.get("sha256"):
        raise ValueError(f"artefact {pt.name} does not match its sidecar SHA-256")
    bad = {k: (meta.get(k), v) for k, v in (expect or {}).items() if meta.get(k) != v}
    if bad:
        raise ValueError("incompatible artefact: " + ", ".join(f"{k}: stored {a!r}, expected {b!r}"
                                                               for k, (a, b) in bad.items()))
    obj = torch.load(pt, map_location="cpu", weights_only=True)
    return obj, meta
