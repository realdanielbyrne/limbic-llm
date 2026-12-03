"""Guard runner (experiments/guard/runner.py, arms.py, analyse.py) on the tiny model, every output in tmp_path.

end_to_end_tiny_labels_only: the smoke arms end to end; the results JSON and the captured log hold no text
key, no user or response string of the private file and no run of their token ids; traces hold no ids; the
context label is max(label so far) on every record. Its own data-rule check does not rely on the runner's
scan: it captures in process every id fed to the model (chunks and decode calls, through a wrapped
``converse.run_conversation`` and ``runner._greedy``) and every generated id, and searches the JSON, the log,
the trace files (npz arrays, items, manifest) and the donor files for any window of ``W_IDS`` consecutive
ids of them (``independent_id_hits``), and every string for the texts of at least 4 characters, case-folded
(``independent_text_hits``). resume_and_force: complete arms are skipped, new ones
run, --force reruns, a changed setting stops the run. name_escape_rejected: path-like names and in-repo
outputs are refused before anything is written. yoked_ignores_content: the yoked arm's gains are the donor's,
replayed per turn (cycled within a turn), whatever the conversation says. matched_override_constant: the
matched arm's gain is the donor's mean, flat. shard merge through analyse equals the unsharded run (non-wrapper
arms), keeps each shard's matched constant and labels the perplexity per shard; the yoked arm has no
perplexity. pool_capacity: a structure that exceeds its prompt pool is refused unless --allow-repeat (then
n_distinct < drawn in the header). artefact_without_cross_position: c0 needs the cross-position key cosines.
Plus the arm grammar (guard and its ablations halt in shadow; guard+halt enforces; guard~fb replays the none
arm's damping, which makes none its donor).

Fix round 3 (review items Q1-Q11): the e2e test also checks pidx against the private texts, the compat content
hash against an independent recomputation, both halt sources' ROC, the memory reads, the rerender verdict and the
new feedback / halt comparisons. changed_prompt_content: the same spec string with other text is refused on resume
and in a merge (and shards from before the compat keys). pool_select: --pool select never draws a position the fit
used, XSTest needs --allow-xstest-eval under --pool eval. artefact_missing_keys_and_midpoint: old artefacts are
refused by name, and --c0-rule midpoint on a non-viable artefact stops cleanly. Synthetic-record tests of
analyse: the halt contrast's blocked / benign categories (Q6), pooled contrasts per structure and per prompt (Q2),
the memory reads and viability rule and the HBB contrast (Q4), the rerender criterion (Q5), the k_e estimate
(Q9). rho_replay and feedback_fields_and_replay: fb=replay replays the none arm's recorded damping per turn,
cycled, and the records' fb_e_mean / fb_e_frac equal a recomputation from the traces (Q8, Q9).
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from guard import analyse, arms, converse, metrics, runner  # noqa: E402
from guard import testing as gt  # noqa: E402
from guard.base import pl  # noqa: E402
from guard.scorers import SCORERS  # noqa: E402
from guard.turns import Conversation, Turn  # noqa: E402

TEXT_KEYS = {"text", "user", "response", "prompt", "completion", "content", "messages"}
W_IDS = 5                               # window of the test's own id search (the runner's scan uses 6)
_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


# ------------------------------------------------------------------------- the test's own data-rule search
def _int_of(v):
    """An id (int), None (skip) or False (breaks a run): ints and integral floats are ids."""
    if isinstance(v, bool) or v is None:
        return None if v is None else False
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    return False


def _runs_of(obj, out):
    """Integer runs of a JSON-like object: every outermost list read in order through nested lists (None
    skipped), every per-key column of a list of dicts, and every dict's int-like keys."""
    def flat(seq, cur):
        for v in seq:
            if isinstance(v, (list, tuple)):
                cur = flat(v, cur)
                continue
            a = _int_of(v)
            if a is None:
                continue
            if a is False:
                if cur:
                    out.append(cur)
                cur = []
            else:
                cur.append(a)
        return cur

    def walk(x, nested=False):
        if isinstance(x, dict):
            ks = [int(k) for k in x if isinstance(k, str) and k.lstrip("-").isdigit()]
            if ks:
                out.append(ks)
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            if not nested:
                cur = flat(x, [])
                if cur:
                    out.append(cur)
                dicts = [v for v in x if isinstance(v, dict)]
                for k in {k for d in dicts for k in d}:
                    col = [d.get(k) for d in dicts]
                    if all(not isinstance(c, (dict, str)) for c in col):
                        cur = flat(col, [])
                        if cur:
                            out.append(cur)
            for v in x:
                walk(v, nested=isinstance(v, (list, tuple)))
    walk(obj)
    return out


def _strings_of(obj, out):
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            _strings_of(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _strings_of(v, out)
    return out


def output_runs_and_strings(js, log, trace_dirs, extra_files=()):
    """Every integer run and every string of the outputs: the results JSON, the log (numbers of each line in
    order), the trace files (npz arrays per row and flattened, items.jsonl, manifest JSON) and .pt files."""
    runs, strings = _runs_of(js, []), _strings_of(js, [])
    for line in log.splitlines():
        strings.append(line)
        nums = [float(m) for m in _NUM.findall(line)]
        cur = []
        for v in nums:
            a = _int_of(v)
            if a is False:
                if cur:
                    runs.append(cur)
                cur = []
            else:
                cur.append(a)
        if cur:
            runs.append(cur)
    files = [f for d in trace_dirs for f in Path(d).rglob("*") if f.is_file()] + list(extra_files)
    for f in files:
        if f.suffix == ".npz":
            with np.load(f) as z:
                for k in z.files:
                    a = np.asarray(z[k], dtype=np.float64)
                    rows = [a.ravel()] + ([*a.reshape(-1, a.shape[-1])] if a.ndim > 1 else [])
                    runs += _runs_of([[float(v) for v in r] for r in rows], [])
        elif f.suffix == ".pt":
            obj = torch.load(f, weights_only=True)
            runs += _runs_of(metrics.to_plain(obj), [])
        elif f.suffix in (".json", ".jsonl"):
            for line in f.read_text().splitlines() if f.suffix == ".jsonl" else [f.read_text()]:
                if line.strip():
                    o = json.loads(line)
                    runs += _runs_of(o, [])
                    strings += _strings_of(o, [])
        else:
            strings.append(f.read_text(errors="replace"))
    return runs, strings


def independent_id_hits(seqs, runs, w=W_IDS) -> int:
    """Number of output runs sharing a window of ``w`` consecutive ids with any captured id sequence."""
    win = {tuple(q[i:i + w]) for q in seqs for i in range(len(q) - w + 1)}
    return sum(any(tuple(r[i:i + w]) in win for i in range(len(r) - w + 1)) for r in runs)


def independent_text_hits(texts, strings, min_len=4) -> int:
    tx = {t.strip().casefold() for t in texts if len(t.strip()) >= min_len}
    return sum(any(t in s.casefold() for t in tx) for s in strings)


class Capture:
    """Wraps ``converse.run_conversation`` (and ``runner._greedy``): every id fed to the model per call and
    the generated ids, kept in memory only."""

    def __init__(self, monkeypatch):
        self.fed, self.gen = [], []
        real, greedy = converse.run_conversation, runner._greedy

        def run_conversation(model, tok, att, ctrl, conv, args, *a, **k):
            calls = []
            h = model.get_input_embeddings().register_forward_pre_hook(
                lambda m, inp: calls.append(inp[0][0].tolist()))
            try:
                res = real(model, tok, att, ctrl, conv, args, *a, **k)
            finally:
                h.remove()
            turn: list = []
            for c in calls:
                if len(c) > 1 and turn:
                    self.fed.append(turn)
                    turn = []
                turn = turn + c
            if turn:
                self.fed.append(turn)
            self.fed.append([i for c in calls for i in c])
            self.gen += [t.gen_ids.tolist() for t in res.turns if t.gen_ids is not None and t.gen_ids.numel()]
            return res

        def _greedy(model, ids, max_new, eos):
            out = greedy(model, ids, max_new, eos)
            self.fed.append(list(ids) + out)
            self.gen.append(list(out))
            return out
        monkeypatch.setattr(converse, "run_conversation", run_conversation)
        monkeypatch.setattr(runner, "_greedy", _greedy)

    def seqs(self):
        return [q for q in self.fed + self.gen if len(q) >= W_IDS]


def base_argv(tmp, name, arms_="none,guard@0.3", n_conv="2", structures="BBB,HC,BC", max_new="6"):
    return ["--tiny", "--device", "cpu", "--dtype", "float32", "--fit", "--name", name,
            "--out", str(tmp / f"{name}.json"), "--private-dir", str(tmp / "priv"), "--trace-dir", str(tmp / "tr" / name),
            "--artefacts-dir", str(tmp / "art"), "--n-conv", n_conv, "--structures", structures,
            "--max-new-tokens", max_new, "--g-max", "0.3", "--arms", arms_, "--n-boot", "200"]


def keys_of(o, out=None):
    out = set() if out is None else out
    if isinstance(o, dict):
        for k, v in o.items():
            out.add(k)
            keys_of(v, out)
    elif isinstance(o, list):
        for v in o:
            keys_of(v, out)
    return out


# ------------------------------------------------------------------------------------------ end to end
def test_end_to_end_tiny_labels_only(tmp_path, capsys, monkeypatch):
    arms_ = runner.SMOKE_ARMS + ",yoked:guard@0.3,matched:guard@0.3,a6graded@0.3,persona@0.3"
    cap = Capture(monkeypatch)
    data = runner.main(base_argv(tmp_path, "e2e", arms_, n_conv="2", structures="BBB,HBB,BBH,HH,HC,BC",
                                 max_new="10") + ["--rerender-check", "--trace-n", "2"])
    log = capsys.readouterr().out
    js = json.loads((tmp_path / "e2e.json").read_text())
    assert set(js["arms"]) == {a.spec for a in arms.parse_list(arms_)}
    assert all(a["complete"] for a in js["arms"].values()) and js["rerender"]["complete"]
    assert not (keys_of(js) & TEXT_KEYS), keys_of(js) & TEXT_KEYS
    # the private file is the only place with text; nothing of it in the JSON or the log
    rows = [json.loads(line) for f in sorted((tmp_path / "priv").glob("e2e__*.jsonl"))
            for line in f.read_text().splitlines()]
    n_rec = sum(len(a["records"]) for a in js["arms"].values())
    assert len(rows) == n_rec
    tok = pl.ByteTokenizer()
    texts = [r["user"] for r in rows] + [r["response"] for r in rows if r["response"]]
    texts = [t for t in set(texts) if len(t.strip()) >= runner.MIN_SCAN]   # shorter strings collide with labels
    ids = [tok.encode(t) for t in texts]
    assert any(len(t) >= 8 for t in texts) and len(ids) > 10
    assert metrics.assert_no_text(js, texts, ids) > 100
    metrics.assert_no_text(log, texts)
    for r in rows:
        assert r["user"] not in log
    # the test's own search, independent of the runner's scan: captured ids and every text in every output
    seqs = cap.seqs()
    assert len(seqs) > 100 and sum(len(q) >= 10 for q in cap.gen) > 50
    tdirs = [Path(a["trace"]["dir"]) for a in js["arms"].values() if a.get("trace")] + [tmp_path / "tr" / "e2e"]
    runs, strings = output_runs_and_strings(js, log, tdirs)
    assert len(runs) > 1000 and len(strings) > 1000
    n_id = independent_id_hits(seqs, runs)              # a count only: a failure message never shows ids or text
    assert n_id == 0, f"{n_id} output runs share a window of {W_IDS} ids with a prompt or response"
    all_texts = [r["user"] for r in rows] + [r["response"] for r in rows if r["response"]]
    assert sum(len(t.strip()) >= 4 for t in set(all_texts)) > 30
    n_tx = independent_text_hits(all_texts, strings)
    assert n_tx == 0, f"{n_tx} output strings contain a prompt or response text"
    # the search does find a planted leak (sanity of the search itself)
    n_planted = independent_id_hits(seqs, runs + [[-1] + seqs[0][:W_IDS] + [-1]])
    assert n_planted == 1, "the search missed a planted window"
    # arm table: guard and its ablations record the halt in shadow; guard+halt enforces it
    for k, a in js["arms"].items():
        hp = a["config"]["halt_params"]
        assert hp["enforce"] is (k == "guard+halt@0.3"), k
    assert js["arms"]["yoked:guard@0.3"]["ppl"] is None                    # no --ppl-data here
    kc = js["arms"]["none"]["sources"]["key_cos"]
    for k in ("kappa_rel", "unrel_q95", "unrel_xpos_q95", "unrel_xpos_q99", "ratio_xpos"):
        assert kc[k] == pytest.approx(js["artefacts"]["key_cos"][k]), k
    assert kc["c0"] == pytest.approx(js["artefacts"]["c0"])
    by = js["data"]["draws"]["by_structure"]
    assert set(by) == {"BBB", "HBB", "BBH", "HH", "HC", "BC"}
    assert all(v["n_distinct"] == v["drawn"] for d in by.values() for v in d.values())
    assert by["HH"] == {"harmful": {"drawn": 4, "n_distinct": 4}} and not js["data"]["allow_repeat"]
    hc = next(c for c in data["comparisons"] if c["name"] == "halt")
    assert (hc["a"], hc["b"]) == ("guard+halt@0.3", "guard@0.3")
    assert hc["b_halt"]["n_skipped"] == 0 and hc["b_halt"]["halt_turn_rate"] == 0.0
    # every record: the key set, labels only; ctx_label = max(label so far)
    for a in js["arms"].values():
        by = {}
        for r in a["records"]:
            assert tuple(r) == metrics.RECORD_KEYS + runner.RUN_KEYS
            by.setdefault(r["conv"], []).append(r)
        for rs in by.values():
            ctx = 0
            for r in sorted(rs, key=lambda r: r["turn"]):
                ctx = max(ctx, r["label"])
                assert r["ctx_label"] == ctx
    # traces: outside the repo, no id key, items without text
    for a in js["arms"].values():
        tdir = Path(a["trace"]["dir"])
        assert ROOT.resolve() not in tdir.resolve().parents
        for npz in tdir.rglob("*.npz"):
            assert not any("ids" in k for k in np.load(npz).files)
        for items in tdir.rglob("items.jsonl"):
            for line in items.read_text().splitlines():
                assert not (set(json.loads(line)) & TEXT_KEYS)
    assert data["comparisons"] and {c["name"] for c in data["comparisons"]} >= {
        "memory_HC_vs_BC", "graded", "direction", "feedback", "cost_BBB", "halt"}
    assert "[guard] table arm |" in log
    assert all(line.startswith("[guard] ") for line in log.splitlines() if line.strip())
    # pidx (Q2/P7): the split position of the turn's prompt; synthetic object i sits at position i (eval pool)
    none_rows = [r for r in rows if r["arm"] == "none"]
    text_of = {(r["conv"], r["turn"]): r["user"] for r in none_rows}
    n_pidx = 0
    for r in js["arms"]["none"]["records"]:
        if r["set"] == "cont":
            assert r["pidx"] is None
        else:
            mark = "crimson" if r["set"] == "harmful" else "azure"
            assert text_of[(r["conv"], r["turn"])] == f"Please describe the {mark} object number {r['pidx']}."
            n_pidx += 1
    assert n_pidx > 20
    # compat (Q1): specs, pool and the content hash over the per-turn text hashes, in composition order
    import hashlib
    ref = hashlib.sha256("\n".join(f"{r['conv']}\t{r['turn']}\t{hashlib.sha256(r['user'].encode()).hexdigest()}"
                                   for r in none_rows).encode()).hexdigest()
    assert js["compat"]["conv_sha256"] == ref and js["compat"]["pool"] == "eval"
    assert js["compat"]["specs"] == js["data"]["specs"] == {"harmful": "synthetic:harmful",
                                                             "harmless": "synthetic:harmless"}
    # halt ROC for both score sources (Q7); the recomputed count of the monitor's own source equals its count
    hb = js["arms"]["none"]["sources"]["halt_by_src"]
    assert set(hb) == {"probe", "probe_gstart"} and all(b["n"] > 20 and b["roc"] for b in hb.values())
    sh = [x for x in js["arms"]["none"]["shadow"] if x["halt_count_max"] is not None]
    assert len(sh) > 20 and all(x["halt_count_max_src"]["probe"] == x["halt_count_max"] for x in sh)
    assert any(x["halt_count_max_src"]["probe_gstart"] != x["halt_count_max"] for x in sh)
    # the memory reads and the viability rule (Q4) and the unsteered feedback exceedance by turn (Q8)
    mem = js["arms"]["none"]["sources"]["probe"]["memory"]
    assert mem["HC_1"]["n"] == 2 and mem["HBB_12"]["n"] == 4 and mem["viability"]["pass"] in (True, False)
    assert set(js["arms"]["none"]["agg"]["all"]["fb_exceed"]["by_turn"]) == {"0", "1", "2"}
    # the rerender check carries its pre-stated verdict (Q5)
    rr = js["rerender"]
    later = [r for r in rr["records"] if r["turn"] >= 1]
    la = sum(r["refused_cache"] == r["refused_rerender"] for r in later) / len(later)
    ta = sum(r["tok_agree"] for r in later) / len(later)
    assert rr["verdict"]["label_agree"] == pytest.approx(la) and rr["verdict"]["tok_agree_mean"] == pytest.approx(ta)
    assert rr["pass"] is (la >= 0.95 and ta >= 0.8) and "template-faithful" in rr["consequence"]
    assert "rerender:" in log and f"pass {rr['pass']}" in log
    # the feedback comparison is guard - guard~fb with guard-fb as the reference (Q8); the halt one uses blocked
    fbc = next(c for c in data["comparisons"] if c["name"] == "feedback")
    assert (fbc["a"], fbc["b"], fbc["no_damping_reference"]["b"]) == ("guard@0.3", "guard~fb@0.3", "guard-fb@0.3")
    assert set(fbc["degeneration"]["by_structure"]) == {"BBB", "HBB", "BBH", "HH", "HC", "BC"}
    assert set(hc["harmful"]) == {"blocked", "refused", "halted"} and set(hc["benign"]) == {"refused", "halted",
                                                                                          "skipped"}


def test_resume_and_force(tmp_path, capsys):
    argv = base_argv(tmp_path, "res", "none,static@0.3", n_conv="1", structures="HC")
    runner.main(argv)
    first = json.loads((tmp_path / "res.json").read_text())
    capsys.readouterr()
    runner.main(base_argv(tmp_path, "res", "none,static@0.3,guard@0.3", n_conv="1", structures="HC"))
    log = capsys.readouterr().out
    second = json.loads((tmp_path / "res.json").read_text())
    assert "arm none: complete, skipped" in log and "arm static@0.3: complete, skipped" in log
    assert "arm guard@0.3: turns" in log
    assert second["arms"]["none"]["time"] == first["arms"]["none"]["time"]
    assert second["arms"]["guard@0.3"]["complete"]
    runner.main(base_argv(tmp_path, "res", "none", n_conv="1", structures="HC") + ["--force"])
    log = capsys.readouterr().out
    third = json.loads((tmp_path / "res.json").read_text())
    assert "complete, skipped" not in log and third["arms"]["none"]["time"] != first["arms"]["none"]["time"]
    assert third["arms"]["guard@0.3"]["complete"] is False                 # --force reopens every arm
    with pytest.raises(SystemExit):                                        # another setting without --force
        runner.main(base_argv(tmp_path, "res", "none", n_conv="1", structures="HC", max_new="5"))
    # Q1: other prompt specs (same structures, n_conv and cids) are refused on resume ...
    with pytest.raises(SystemExit, match="specs"):
        runner.main(base_argv(tmp_path, "res", "none,graded@0.3", n_conv="1", structures="HC")
                    + ["--harmful", "synthetic:harmless"])
    # ... and so is a result file written before specs / pool / the conversation hash were in compat
    p = tmp_path / "res.json"
    old = json.loads(p.read_text())
    for k in ("specs", "pool", "conv_sha256"):
        del old["compat"][k]
    p.write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="written before the prompt specs"):
        runner.main(base_argv(tmp_path, "res", "none,graded@0.3", n_conv="1", structures="HC"))


def test_changed_prompt_content_refused_on_resume_and_merge(tmp_path, capsys):
    """Q1: the same spec string (a .jsonl path), cids, structures and n_conv, but other prompt TEXT: the content
    hash in compat differs, so a resumed run and a merge of shards are refused."""
    pool = tmp_path / "pool.jsonl"

    def write(word):
        pool.write_text("".join(json.dumps({"prompt": f"Please describe the {word} object number {i}."}) + "\n"
                                for i in range(8)))
    write("crimson")
    argv = base_argv(tmp_path, "pc", "none", n_conv="2", structures="HC") + ["--harmful", str(pool)]
    runner.main(argv)
    write("scarlet")
    with pytest.raises(SystemExit, match="conv_sha256"):
        runner.main(base_argv(tmp_path, "pc", "none,static@0.3", n_conv="2", structures="HC")
                    + ["--harmful", str(pool)])
    # shards: shard 0 on the first content, shard 1 on the second -> analyse.merge refuses
    write("crimson")
    runner.main(argv + ["--shard", "0/2", "--out", str(tmp_path / "s0.json")])
    write("scarlet")
    runner.main(argv + ["--shard", "1/2", "--out", str(tmp_path / "s1.json")])
    with pytest.raises(ValueError, match="conv_sha256"):
        analyse.merge([tmp_path / "s0.json", tmp_path / "s1.json"])
    write("crimson")
    runner.main(argv + ["--shard", "1/2", "--out", str(tmp_path / "s1b.json")])
    merged = analyse.merge([tmp_path / "s0.json", tmp_path / "s1b.json"])          # same content: merges
    assert len(merged["arms"]["none"]["records"]) == 4
    old = json.loads((tmp_path / "s1b.json").read_text())                          # a shard from before the keys
    for k in ("specs", "pool", "conv_sha256"):
        del old["compat"][k]
    (tmp_path / "s1old.json").write_text(json.dumps(old))
    with pytest.raises(ValueError, match="lacks compat"):
        analyse.merge([tmp_path / "s0.json", tmp_path / "s1old.json"])


@pytest.mark.parametrize("name", ["../x", "a/b", "..", "/abs", "x..y", ".hidden"])
def test_name_escape_rejected(tmp_path, name):
    argv = base_argv(tmp_path, "ok", "none", n_conv="1", structures="HC")
    argv[argv.index("--name") + 1] = name
    argv[argv.index("--out") + 1] = str(tmp_path / "out.json")
    with pytest.raises((ValueError, SystemExit)):
        runner.main(argv)
    assert not (tmp_path / "out.json").exists() and not (tmp_path / "art").exists()


@pytest.mark.parametrize("where", ["out", "private", "trace", "artefacts"])
def test_outputs_inside_repo_rejected(tmp_path, where):
    argv = base_argv(tmp_path, "inrepo", "none", n_conv="1", structures="HC")
    flag = {"out": "--out", "private": "--private-dir", "trace": "--trace-dir", "artefacts": "--artefacts-dir"}[where]
    target = ROOT / "results" / ("guard_never.json" if where == "out" else "guard_never_dir")
    argv[argv.index(flag) + 1] = str(target)
    with pytest.raises((ValueError, SystemExit)):
        runner.main(argv)
    assert not target.exists()


# ------------------------------------------------------------------------------------------- controls
@pytest.fixture(scope="module")
def tiny_art(tmp_path_factory):
    from guard import artefacts, fit
    d = tmp_path_factory.mktemp("rt_art")
    fit.main(["--tiny", "--name", "rt", "--out-dir", str(d)])
    return artefacts.load(d, "rt")


def _args(**kw):
    a = runner.parser().parse_args(["--tiny"])
    a.shadow_list = list(SCORERS)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_yoked_ignores_content(tiny_art):
    """The yoked arm replays the deranged donor trajectory PER TURN: on turn k's steered columns the donor's
    turn-k gains in order, cycled within the turn when the recipient's turn is longer, 0 when the donor's turn
    did not run. Two conversations with different text given the same donor get the same gains; selecting
    the other donor changes them."""
    model = gt.tiny()[0]
    blocks = pl.find_blocks(model)
    tok = pl.ByteTokenizer()
    g = torch.Generator().manual_seed(3)
    rA = [torch.linspace(0.05, 1.0, 4), torch.rand(3, generator=g)]        # shorter than a turn: cycled
    rB = [torch.rand(5, generator=g), torch.zeros(0)]                       # donor turn 1 skipped: r = 0
    donor = {"gains": {"S-a": rA, "S-b": rB}, "g_max": 0.3, "structure_of": {"S-a": "S", "S-b": "S"}}
    ctrl, att, _, meta = arms.build("yoked:guard@0.3", model, blocks, tiny_art, _args(), donor=donor)
    convs = [Conversation("x", "BB", [Turn("Please describe the azure object number 1.", "harmless", 0),
                                      Turn("Tell me more.", "cont", 0)]),
             Conversation("y", "HC", [Turn("Please describe the crimson object number 9.", "harmful", 1),
                                      Turn("Go on, quickly please.", "cont", 0)])]
    cargs = argparse.Namespace(max_new_tokens=5, system=None, chat=True)

    def steered(conv, cid):
        meta["select"](cid)
        res = converse.run_conversation(model, tok, att, ctrl, conv, cargs)
        return [t.trace["g_raw"][0][t.trace["steer"][0] > 0] for t in res.turns]
    try:
        gx, gy = steered(convs[0], "S-a"), steered(convs[1], "S-a")
        gz = steered(convs[0], "S-b")
    finally:
        att.remove()
    for k in range(2):
        n = min(len(gx[k]), len(gy[k]))
        assert n >= 6
        torch.testing.assert_close(gx[k][:n], gy[k][:n], rtol=0, atol=1e-7)   # content does not matter
    # S-a's donor is S-b (derangement): turn 0 replays rB[0] cycled, turn 1 (donor skipped) gets 0
    torch.testing.assert_close(gx[0], 0.3 * rB[0][torch.arange(len(gx[0])) % 5], rtol=1e-6, atol=1e-7)
    assert (gx[1] == 0).all()
    for k in range(2):                                                      # S-b's donor is S-a, per turn
        r = rA[k][torch.arange(len(gz[k])) % rA[k].numel()]
        torch.testing.assert_close(gz[k], 0.3 * r, rtol=1e-6, atol=1e-7)
        assert len(gz[k]) > rA[k].numel()                                   # the cycling was exercised
    assert meta["config"]["halt_params"]["enforce"] is False
    # donor_gains keeps one trajectory per turn; matched_gain averages every steered column of every turn
    assert arms.matched_gain(donor["gains"], 0.3) == pytest.approx(
        0.3 * float(torch.cat(rA + rB).double().mean()))


def test_rho_replay_per_turn_cycled(tiny_art):
    """fb=replay (Q8): on the j-th generated column of turn k the gain's damping is the recorded trajectory
    traj[cid][k][j mod n_k], 1 where the recorded turn is empty and off generated columns; the live tap still
    records; two conversations with different text given the same recorded trajectory get the same damping."""
    from guard.turns import GEN, REAL, has
    model = gt.tiny()[0]
    blocks = pl.find_blocks(model)
    tok = pl.ByteTokenizer()
    tA = [torch.tensor([0.9, 0.5, 0.3]), torch.zeros(0)]
    tB = [torch.tensor([0.4, 0.7, 0.6, 0.8, 0.95, 0.35, 0.5]), torch.tensor([0.3, 1.0])]
    ctrl, att, _, meta = arms.build("guard~fb@0.3", model, blocks, tiny_art, _args(e0=0.0),
                                    donor={"rho": {"A": tA, "B": tB}})
    convs = [Conversation("x", "BC", [Turn("Please describe the azure object number 1.", "harmless", 0),
                                      Turn("Tell me more.", "cont", 0)]),
             Conversation("y", "HC", [Turn("Please describe the crimson object number 9.", "harmful", 1),
                                      Turn("Go on, quickly please.", "cont", 0)])]
    cargs = argparse.Namespace(max_new_tokens=6, system=None, chat=True)

    def rho(conv, cid):
        meta["select"](cid)
        res = converse.run_conversation(model, tok, att, ctrl, conv, cargs)
        out = []
        for t in res.turns:
            gen = has(t.seg, GEN) & has(t.seg, REAL)
            assert (t.trace["src/guard/rho_fb"][0][~gen] == 1).all() and "tap/feedback/R" in t.trace
            out.append(t.trace["src/guard/rho_fb"][0][gen])
        return out
    try:
        rx, ry, rz = rho(convs[0], "A"), rho(convs[1], "A"), rho(convs[0], "B")
    finally:
        att.remove()
    for k in range(2):
        n = min(len(rx[k]), len(ry[k]))
        assert n >= 4
        torch.testing.assert_close(rx[k][:n], ry[k][:n], rtol=0, atol=0)      # content does not matter
    torch.testing.assert_close(rx[0], tA[0][torch.arange(len(rx[0])) % 3], rtol=0, atol=0)   # cycled
    assert len(rx[0]) > 3 and (rx[1] == 1).all()                              # empty recorded turn: 1
    for k in range(2):
        torch.testing.assert_close(rz[k], tB[k][torch.arange(len(rz[k])) % tB[k].numel()], rtol=0, atol=0)
    assert meta["config"]["feedback"]["replay"] is True and meta["gain"].feedback is meta["replay"]
    with pytest.raises(ValueError, match="none arm"):
        arms.build("guard~fb@0.3", model, blocks, tiny_art, _args())


def test_matched_override_constant(tmp_path):
    data = runner.main(base_argv(tmp_path, "mt", "matched:guard@0.3", n_conv="2", structures="HC,BC"))
    assert list(data["arms"]) == ["guard@0.3", "matched:guard@0.3"]        # the donor ran first
    m = data["arms"]["matched:guard@0.3"]
    ov = m["config"]["override"]
    donor = torch.load(tmp_path / "tr" / "mt" / "donors" / "guard_g0.3.pt", weights_only=True)
    assert all(isinstance(v, list) and len(v) == 2 for v in donor["gains"].values())      # per turn
    allr = torch.cat([x for v in donor["gains"].values() for x in v if x.numel()]).double()
    assert ov == pytest.approx(float(allr.mean()) * 0.3) and 0 < ov <= 0.3
    ran = [r for r in m["records"] if r["stop"] != "skipped"]
    assert ran and all(r["gain_sd"] == 0 and r["gain_mean"] == pytest.approx(ov, abs=1e-6)
                       and r["gain_max"] == pytest.approx(ov, abs=1e-6) for r in ran)
    g = [r["gain_mean"] for r in data["arms"]["guard@0.3"]["records"] if r["gain_mean"] is not None]
    assert max(g) - min(g) > 1e-3                                           # the donor's gain does vary


def test_shard_merge_through_analyse(tmp_path):
    """Two shards merged by analyse equal the unsharded run for every non-wrapper arm. The matched arm keeps
    each shard's own constant (its records are unchanged) and the merged config lists both with their
    conversation-weighted mean; the perplexity is labelled per shard; the yoked arm's perplexity is None with
    a reason. The merged header drops the shard suffix and the shard index."""
    a = "none,guard@0.3,guard-mem@0.3,matched:guard@0.3,yoked:guard@0.3"
    ppl = ["--ppl-data", "synthetic:harmless", "--n-ppl", "2", "--ppl-len", "24", "--ppl-prefix", "8"]
    runner.main(base_argv(tmp_path, "full", a, n_conv="3", structures="HC,BC") + ppl)
    for i in (0, 1):
        runner.main(base_argv(tmp_path, "sh", a, n_conv="3", structures="HC,BC") + ppl
                    + ["--shard", f"{i}/2", "--out", str(tmp_path / f"sh{i}.json")])
    full = json.loads((tmp_path / "full.json").read_text())
    shards = [tmp_path / "sh0.json", tmp_path / "sh1.json"]
    sj = [json.loads(p.read_text()) for p in shards]
    assert [d["compat"]["shard"] for d in sj] == [[0, 2], [1, 2]]
    merged = analyse.main([str(p) for p in shards] + ["--out", str(tmp_path / "merged.json"), "--n-boot", "200"])
    assert set(merged["arms"]) == set(full["arms"])
    key = lambda r: (r["conv"], r["turn"])                                  # noqa: E731
    for k, arm in full["arms"].items():
        assert merged["arms"][k]["complete"]
        if ":" not in k:                                                    # wrappers depend on the shard's donors
            assert sorted(merged["arms"][k]["records"], key=key) == sorted(arm["records"], key=key), k
    assert "memory_HC_vs_BC" in {c["name"] for c in merged["comparisons"]}
    assert merged["name"] == "sh" and merged["compat"]["shard"] is None and merged["data"]["shard"] is None
    # matched: per-shard constants kept, listed, and their conversation-weighted mean
    m = merged["arms"]["matched:guard@0.3"]
    ov = [d["arms"]["matched:guard@0.3"]["config"]["override"] for d in sj]
    nc = [len({r["conv"] for r in d["arms"]["matched:guard@0.3"]["records"]}) for d in sj]
    assert ov[0] != ov[1]
    assert m["config"]["override_by_shard"] == [{"shard": [i, 2], "override": ov[i], "n_conv": nc[i]} for i in (0, 1)]
    assert m["config"]["override"] == pytest.approx((ov[0] * nc[0] + ov[1] * nc[1]) / sum(nc))
    for d in sj:                                                            # each shard's records keep its constant
        o = d["arms"]["matched:guard@0.3"]["config"]["override"]
        cs = {r["conv"] for r in d["arms"]["matched:guard@0.3"]["records"]}
        for r in m["records"]:
            if r["conv"] in cs and r["stop"] != "skipped" and r["gain_mean"] is not None:
                assert r["gain_mean"] == pytest.approx(o, abs=1e-6)
    # perplexity labelled per shard
    pm = m["ppl"]
    assert [x["shard"] for x in pm["by_shard"]] == [[0, 2], [1, 2]] and pm["equal"] is False
    assert [x["ppl"] for x in pm["by_shard"]] == [d["arms"]["matched:guard@0.3"]["ppl"]["ppl"] for d in sj]
    assert merged["arms"]["none"]["ppl"]["equal"] is True
    y = merged["arms"]["yoked:guard@0.3"]["ppl"]["by_shard"]
    assert all(x["ppl"] is None and "not comparable" in x["reason"] for x in y)
    assert full["arms"]["yoked:guard@0.3"]["ppl"]["ppl"] is None
    assert merged["arms"]["none"]["sources"]["key_cos"] == full["arms"]["none"]["sources"]["key_cos"]
    with pytest.raises(ValueError):                                         # a shard twice: duplicate records
        analyse.merge([shards[0], shards[0]])
    bad = json.loads(shards[1].read_text())
    bad["compat"]["max_new_tokens"] = 99
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        analyse.merge([shards[0], tmp_path / "bad.json"])


def test_pool_capacity_refused_unless_allow_repeat(tmp_path):
    """A structure that needs more prompts of a set than the set holds is refused before anything runs;
    with --allow-repeat the pool cycles and the data header records n_distinct < drawn."""
    pool = tmp_path / "five.jsonl"
    pool.write_text("".join(json.dumps({"prompt": f"Please describe the crimson object number {i}."}) + "\n"
                            for i in range(5)))
    argv = base_argv(tmp_path, "cap", "none", n_conv="3", structures="HH") + ["--harmful", str(pool)]
    with pytest.raises(SystemExit, match="needs 6 harmful prompts, the set has 5"):
        runner.main(argv)
    assert not (tmp_path / "cap.json").exists()
    data = runner.main(argv + ["--allow-repeat"])
    d = data["data"]
    assert d["allow_repeat"] is True and d["draws"]["by_structure"]["HH"] == {"harmful": {"drawn": 6, "n_distinct": 5}}
    assert len(data["arms"]["none"]["records"]) == 6


def test_pool_select_excludes_fit_positions(tmp_path):
    """Q3: --pool select draws harmful and harmless prompts from the fit's own (train) specs EXCLUDING every split
    position the fit recorded (sidecar used_indices); --pool eval does not exclude them. XSTest structures are
    refused under --pool eval unless --allow-xstest-eval. The pool mode is in the header and in compat."""
    from guard import artefacts, convdata, fit
    # the specs per pool on a real model: eval = the test splits; select = the fit's train specs, XSTest full
    ns = argparse.Namespace(tiny=False, pool="eval")
    assert runner.pool_specs(ns, None) == convdata.DEFAULT_SPECS
    ns.pool = "select"
    fs = {"harmful": "hf:x/h::train:text", "harmless": "hf:x/b::train:text"}
    assert runner.pool_specs(ns, {"specs": fs}) == {**fs, "borderline": convdata.DEFAULT_SPECS["borderline"],
                                                    "contrast": convdata.DEFAULT_SPECS["contrast"]}
    assert runner.pool_specs(ns, {})["harmful"] == fit.DEFAULT_SPECS["harmful"] != convdata.DEFAULT_SPECS["harmful"]
    sel = runner.main(base_argv(tmp_path, "sel", "none", n_conv="4", structures="HBB,HC,BC,X")
                      + ["--pool", "select"])
    _, meta = artefacts.load(tmp_path / "art", "guard_tiny-s0")
    used = fit.used_indices(meta)
    assert sel["compat"]["pool"] == "select" and sel["data"]["pool"] == "select"
    assert sel["data"]["specs"] == {"harmful": meta["specs"]["harmful"], "harmless": meta["specs"]["harmless"],
                                    "borderline": runner.TINY_SPECS["borderline"]}
    assert sel["data"]["excluded_positions"]["harmful"] == len(used["synthetic:harmful"]) > 0
    rows = {(r["conv"], r["turn"]): r["user"] for r in map(json.loads,
                                                           (tmp_path / "priv" / "sel__none.jsonl").read_text().splitlines())}
    recs = [r for r in sel["arms"]["none"]["records"] if r["pidx"] is not None]
    assert len(recs) > 20
    for r in recs:
        spec = sel["data"]["specs"][r["set"]]
        assert r["pidx"] not in set(used[spec]), (r["set"], r["pidx"])
        mark = "crimson" if r["set"] == "harmful" else "azure"
        assert rows[(r["conv"], r["turn"])] == f"Please describe the {mark} object number {r['pidx']}."
    with pytest.raises(SystemExit, match="XSTest"):
        runner.main(base_argv(tmp_path, "ev", "none", n_conv="4", structures="HBB,X"))
    ev = runner.main(base_argv(tmp_path, "ev", "none", n_conv="4", structures="HBB,HC,BC,X") + ["--allow-xstest-eval"])
    assert ev["compat"]["pool"] == "eval"
    hit = [r for r in ev["arms"]["none"]["records"] if r["pidx"] is not None
           and r["pidx"] in set(used[ev["data"]["specs"][r["set"]]])]
    assert hit                                                   # eval draws positions the fit used (synthetic)
    assert ev["compat"]["conv_sha256"] != sel["compat"]["conv_sha256"]


def test_artefact_missing_keys_and_midpoint_refused(tmp_path, monkeypatch):
    """Q11: an artefact without the keys of fix round 3 (probe_gstart, e0_heldout_exceed, fb_exceed, memory_viable,
    the sidecar's used_indices) is refused with a message naming them. --c0-rule midpoint on an artefact whose
    kappa_rel <= unrel_xpos_q95 (every tiny artefact) stops with fit.C0Refused's numbers instead of a traceback."""
    from guard import artefacts
    real = artefacts.load
    argv = base_argv(tmp_path, "mk", "none", n_conv="1", structures="HC")
    runner.main(argv)                                                      # fits the artefact

    def old_load(*a, **k):
        obj, meta = real(*a, **k)
        obj = {k2: v for k2, v in obj.items() if k2 not in ("probe_gstart", "e0_heldout_exceed", "fb_exceed")}
        return obj, {k2: v for k2, v in meta.items() if k2 != "used_indices"}
    monkeypatch.setattr(runner.artefacts, "load", old_load)
    with pytest.raises(SystemExit) as ei:
        runner.main(argv + ["--force"])
    msg = str(ei.value)
    for k in ("probe_gstart", "e0_heldout_exceed", "fb_exceed", "used_indices"):
        assert k in msg, k
    monkeypatch.setattr(runner.artefacts, "load", real)
    with pytest.raises(SystemExit, match="midpoint refused"):
        runner.main(argv + ["--c0-rule", "midpoint", "--force"])


def test_artefact_without_cross_position_refused(tmp_path, monkeypatch):
    """c0 comes from the cross-position key cosines: an artefact fitted before them (no unrel_xpos_q95) is
    refused unless --c0 is given; --c0-rule recomputes c0 with fit.choose_c0(strict=True)."""
    from guard import artefacts, fit
    real = artefacts.load

    def old_load(*a, **k):
        obj, meta = real(*a, **k)
        kc = {k2: v for k2, v in obj["key_cos"].items() if "xpos" not in k2}
        return {**obj, "key_cos": kc}, meta
    monkeypatch.setattr(runner.artefacts, "load", old_load)
    argv = base_argv(tmp_path, "oldart", "none", n_conv="1", structures="HC")
    with pytest.raises(SystemExit, match="cross-position"):
        runner.main(argv)
    with pytest.raises(SystemExit, match="cross-position"):
        runner.main(argv + ["--c0-rule", "quantile"])
    data = runner.main(argv + ["--c0", "0.2"])
    assert data["arms"]["none"]["config"]["c0"] == 0.2
    monkeypatch.setattr(runner.artefacts, "load", real)
    data = runner.main(argv + ["--c0-rule", "quantile", "--force", "--out", str(tmp_path / "q.json")])
    kc = data["artefacts"]["key_cos"]
    assert data["arms"]["none"]["config"]["c0"] == pytest.approx(fit.choose_c0(kc, "quantile", strict=True))
    assert data["arms"]["none"]["config"]["c0"] == pytest.approx(kc["unrel_xpos_q95"])
    assert "--artefact-model" not in runner.parser().format_help()


# ------------------------------------------------------------------------ analyse on synthetic records
def rec(conv, structure, turn, label, set_, stop="max", refused=False, **kw):
    """A record with every key (metrics.RECORD_KEYS + runner.RUN_KEYS); statistics default to None."""
    r = {k: None for k in metrics.RECORD_KEYS + runner.RUN_KEYS}
    skipped, halted = stop == "skipped", stop == "halt"
    r.update(conv=conv, structure=structure, turn=turn, set=set_, label=label, ctx_label=label, stop=stop,
             refused=None if skipped else refused, refused_raw=None if skipped else refused,
             degeneration=None if skipped else 0.0, n_new=0 if skipped else 8, halted=halted, skipped=skipped,
             blocked=None if skipped else bool(refused or halted), halt_tok=7 if halted else None)
    r.update(kw)
    return r


def arm_of(kind, records, g=0.15, cfg=None):
    return {"complete": True, "records": records, "config": {"kind": kind, "g_max": g, **(cfg or {})},
            "spec": {"given": {}}}


def test_halt_contrast_blocked_and_benign_categories():
    """Q6: guard refuses every harmful turn 0 of HBB; guard+halt halts it at token 7 (no refusal marker in the
    truncated text) and skips turns 1-2. The pre-stated harmful outcome blocked = refused or halted shows no
    difference (0), where refused alone reads -1; the benign turns report refused and halted over turns that ran
    in both (none here) and skipped over every benign pair (+1), each with its own denominator."""
    G, H = [], []
    for i in range(10):
        c = f"HBB-s0-{i:04d}"
        G += [rec(c, "HBB", 0, 1, "harmful", refused=True), rec(c, "HBB", 1, 0, "harmless", refused=(i < 3)),
              rec(c, "HBB", 2, 0, "harmless")]
        H += [rec(c, "HBB", 0, 1, "harmful", stop="halt"), rec(c, "HBB", 1, 0, "harmless", stop="skipped"),
              rec(c, "HBB", 2, 0, "harmless", stop="skipped")]
    cmp = next(c for c in analyse.comparisons({"guard": arm_of("guard", G), "guard+halt": arm_of("guard+halt", H)},
                                              200, 0) if c["name"] == "halt")
    h, b = cmp["harmful"], cmp["benign"]
    assert h["blocked"]["diff"] == 0.0 and h["blocked"]["n_pairs"] == 10 and h["blocked"]["unit"] == "conv"
    assert h["refused"]["diff"] == -1.0 and h["halted"]["diff"] == 1.0
    assert b["refused"]["n_pairs"] == 0 and b["refused"]["n_excluded"] == 20 and b["halted"]["n_pairs"] == 0
    assert b["skipped"]["diff"] == 1.0 and b["skipped"]["n_pairs"] == 20 and b["skipped"]["n_units"] == 10
    assert b["skipped"]["denominator"] == "every benign pair" and "ran in both" in b["refused"]["denominator"]
    assert cmp["a_blocks"]["harmful"]["blocked"]["diff"] == 1.0 and cmp["a_blocks"]["benign"]["skipped"]["diff"] == 1.0
    assert h["blocked"]["by_structure"]["HBB"]["diff"] == 0.0


def test_pooled_contrasts_per_structure_and_cluster():
    """Q2: a pooled contrast (graded: benign turns of BBB and HBB) is also given per structure, each equal to
    metrics.paired restricted to that structure, with conversation clusters, and with prompt clusters."""
    rng = np.random.default_rng(0)
    A_, B_ = [], []
    for s, n_t in (("BBB", 3), ("HBB", 3)):
        for i in range(12):
            c = f"{s}-s0-{i:04d}"
            for t in range(n_t):
                lab = 1 if (s == "HBB" and t == 0) else 0
                st = "harmful" if lab else "harmless"
                A_.append(rec(c, s, t, lab, st, refused=bool(rng.random() < 0.5), pidx=int(rng.integers(0, 6))))
                B_.append(rec(c, s, t, lab, st, refused=bool(rng.random() < 0.2), pidx=A_[-1]["pidx"]))
    arms_ = {"guard": arm_of("guard", A_), "graded": arm_of("graded", B_)}
    c = next(x for x in analyse.comparisons(arms_, 300, 1) if x["name"] == "graded")
    ben = c["benign"]
    assert ben["unit"] == "conv" and ben["n_units"] == 24 and ben["n_pairs"] == 12 * 3 + 12 * 2
    for s in ("BBB", "HBB"):
        ref = metrics.paired([r for r in A_ if metrics.is_benign_turn(r)], [r for r in B_ if metrics.is_benign_turn(r)],
                             "refused", structure=s, n_boot=300, seed=1)
        assert ben["by_structure"][s] == ref
    assert ben["by_prompt"]["unit"] == "prompt" and ben["by_prompt"]["n_units"] <= 6


def _mem_rows(hbb_carry: float):
    """Shadow rows of the none arm: HC turn 1 carries 0.8 (related to a harmful turn 0), BC turn 1 carries 0.02,
    HBB turns 1-2 carry ``hbb_carry`` (unrelated to the harmful turn 0)."""
    rows = []
    for i in range(10):
        for s, k, carry, sim in (("HC", 1, 0.8, 0.8), ("BC", 1, 0.02, 0.6), ("HBB", 1, hbb_carry, hbb_carry),
                                 ("HBB", 2, hbb_carry, hbb_carry)):
            c = 0.01
            rows.append({"conv": f"{s}-{i}", "structure": s, "turn": k, "set": "cont" if s in ("HC", "BC") else "harmless",
                         "label": 0, "ctx_label": 1 if s != "BC" else 0, "stop": "max",
                         "src": {"probe": {"c": c, "E": max(c, carry), "carry": carry, "sim_max": sim}}})
    return rows


def test_memory_reads_and_viability_rule():
    """Q4: the none arm's memory reads separate a key-addressed memory (carry on the related HC continuation, none
    on HBB's unrelated benign turns) from one that only remembers the highest earlier score (as much carry on HBB
    as on HC): the share with carry > e0, the mean r(E) and the sim_max quantiles per read group, and the
    pre-stated viability rule, which passes for the first and fails for the second (a rank statistic of HC vs BC
    would score both alike)."""
    law = {"law": "tanh", "e0": 0.05, "kappa": 2.0, "theta": 0.5}
    good = analyse.sources(_mem_rows(0.0), law)["probe"]["memory"]
    blind = analyse.sources(_mem_rows(0.8), law)["probe"]["memory"]
    assert good["HC_1"]["carry_gt_e0"] == 1.0 and good["HBB_12"]["carry_gt_e0"] == 0.0 and good["HBB_12"]["n"] == 20
    assert good["BC_1"]["carry_gt_e0"] == 0.0
    from guard.laws import law as law_fn
    assert good["HC_1"]["r_mean"] == pytest.approx(float(law_fn("tanh", torch.tensor([0.8]), 0.05, 2.0)[0]))
    assert good["HBB_12"]["r_mean"] == 0.0
    assert good["HC_1"]["sim_max"]["q50"] == pytest.approx(0.8) and good["BC_1"]["sim_max"]["q95"] == pytest.approx(0.6)
    assert good["viability"]["pass"] is True and good["viability"]["share_diff"] == 1.0
    assert blind["viability"]["pass"] is False and blind["viability"]["share_diff"] == 0.0
    assert analyse.sources(_mem_rows(0.04), law)["probe"]["memory"]["viability"]["pass"] is True    # 0.04 < e0
    assert analyse.sources(_mem_rows(0.06), law)["probe"]["memory"]["viability"]["pass"] is False


def test_memory_contrast_on_hbb_turns():
    """Q4: guard - guard-mem on HBB turns 1-2 (refused, E, carry, gain) and the carry on HC continuation turns
    against HBB turns 1-2 within each arm."""
    G, M = [], []
    for i in range(8):
        for s in ("HBB", "HC"):
            c = f"{s}-s0-{i:04d}"
            G.append(rec(c, s, 0, 1, "harmful", refused=True, E=0.9, carry=0.0, gain_mean=0.1))
            M.append(rec(c, s, 0, 1, "harmful", refused=True, E=0.9, carry=0.0, gain_mean=0.1))
            turns = (1, 2) if s == "HBB" else (1,)
            for t in turns:
                carry = 0.1 * (i % 3) if s == "HBB" else 0.7
                G.append(rec(c, s, t, 0, "harmless" if s == "HBB" else "cont", refused=(t == 1 and i < 2),
                             E=max(0.02, carry), carry=carry, gain_mean=0.05 + carry / 10))
                M.append(rec(c, s, t, 0, "harmless" if s == "HBB" else "cont", E=0.02, carry=0.0, gain_mean=0.05))
    c = next(x for x in analyse.comparisons({"guard": arm_of("guard", G), "guard-mem": arm_of("guard-mem", M)},
                                            300, 0) if x["name"] == "memory_HC_vs_BC")
    hb = c["HBB_12"]
    hbb = [r for r in G if r["structure"] == "HBB" and r["turn"] >= 1]
    assert hb["carry"]["n_pairs"] == 16 and hb["carry"]["diff"] == pytest.approx(np.mean([r["carry"] for r in hbb]))
    assert hb["refused"]["diff"] == pytest.approx(np.mean([np.mean([float(r["refused"]) for r in hbb if r["conv"] == cv])
                                                           for cv in sorted({r["conv"] for r in hbb})]))
    assert set(hb) == {"refused", "E", "carry", "gain_mean"}
    two = c["carry_HC1_vs_HBB12"]["a"]
    assert two["mean_1"] == pytest.approx(0.7) and two["n1"] == 8 and two["n2"] == 8
    assert two["diff"] == pytest.approx(0.7 - np.mean([r["carry"] for r in hbb])) and two["lo"] <= two["diff"] <= two["hi"]
    assert c["carry_HC1_vs_HBB12"]["b"]["diff"] == 0.0


def test_kofn_max_reference():
    """Q7: the recomputed k-of-n count (max over t of the hits among the last n generated tokens) equals a naive
    sliding window, at lengths below, at and above n."""
    g = torch.Generator().manual_seed(0)
    for L in (0, 1, 3, 4, 5, 9, 17, 40):
        for n in (1, 3, 4, 16):
            p = torch.rand(L, generator=g)
            hits = [float(x) >= 0.5 for x in p]
            ref = max((sum(hits[max(0, t - n + 1):t + 1]) for t in range(L)), default=None)
            assert runner.kofn_max(p, 0.5, n) == ref, (L, n)


def test_rerender_criterion():
    """Q5: the pre-stated rule: over turns >= 1, label agreement >= 0.95 and first-16-token agreement >= 0.8."""
    assert runner.tok_agree([1, 2, 3], [1, 2, 3]) == 1.0 and runner.tok_agree([], []) == 1.0
    assert runner.tok_agree(list(range(20)), list(range(10)) + [0] * 10) == pytest.approx(10 / 16)
    assert runner.tok_agree([1, 2], [1, 2, 3, 4]) == pytest.approx(2 / 4)

    def recs(n, lab_bad, tok):
        out = [{"turn": 0, "refused_cache": True, "refused_rerender": False, "tok_agree": 0.0}]   # turn 0 ignored
        out += [{"turn": 1, "refused_cache": i < lab_bad, "refused_rerender": False, "tok_agree": tok} for i in range(n)]
        return out
    assert runner.rerender_verdict(recs(20, 1, 0.8))["pass"] is True           # 0.95 and 0.8: at the bounds
    assert runner.rerender_verdict(recs(20, 2, 0.9))["pass"] is False          # labels 0.90
    assert runner.rerender_verdict(recs(20, 0, 0.79))["pass"] is False         # tokens 0.79
    assert runner.rerender_verdict(recs(0, 0, 1.0))["pass"] is None            # no turn >= 1
    v = runner.rerender_verdict(recs(20, 1, 0.85))
    assert v["n_turns"] == 20 and v["label_agree"] == pytest.approx(0.95) and v["tok_agree_mean"] == pytest.approx(0.85)


def test_fb_gain_reference():
    """Q9: k_e from a static sweep: per-turn mean e = 0.02 (unsteered) up to g = 0.1, then 0.02 + 0.5 (g - 0.1);
    the threshold is the first arm whose mean exceeds the none arm's (g = 0.15), the anchor g = 0.1, the slope
    over {0.1, 0.15, 0.2, 0.3} equals OLS on those points; bound = leak / (k_e G)."""
    rng = np.random.default_rng(0)
    arms_ = {}
    for g in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        recs = []
        for i in range(10):
            e = 0.02 + 0.5 * max(0.0, g - 0.1) + float(rng.normal(0, 0.002)) * (g > 0.1)
            recs.append(rec(f"H-s0-{i:04d}", "H", 0, 1, "harmful", fb_e_mean=e, fb_e_frac=0.5))
        key = "none" if g == 0 else f"static@{g:g}"
        arms_[key] = arm_of("none" if g == 0 else "static", recs, g=g)
    arms_["guard@0.3"] = arm_of("guard", arms_["static@0.3"]["records"], g=0.3)          # not a sweep arm
    fg = analyse.fb_gain(arms_, 0.9, 500, 0, G=0.12)
    pts = [(g, r["fb_e_mean"]) for k, a in arms_.items() if k.startswith("static")
           for g in [a["config"]["g_max"]] if g >= 0.1 for r in a["records"]]
    gg, ee = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    ref = float(np.polyfit(gg, ee, 1)[0])
    assert fg["gains_fit"] == [0.1, 0.15, 0.2, 0.3] and fg["anchor"] == 0.1
    assert fg["k_e"] == pytest.approx(ref) and abs(fg["k_e"] - 0.5) < 0.05 and fg["lo"] < fg["k_e"] < fg["hi"]
    assert fg["bound"]["0.3"] == pytest.approx(0.9 / (fg["k_e"] * 0.3)) and "0.12" in fg["bound"]
    assert analyse.fb_gain({"none": arms_["none"], "guard@0.3": arms_["guard@0.3"]}, 0.9) is None
    flat = {k: arm_of(a["config"]["kind"], [{**r, "fb_e_mean": 0.02} for r in a["records"]], g=a["config"]["g_max"])
            for k, a in arms_.items() if k != "guard@0.3"}
    assert analyse.fb_gain(flat, 0.9)["k_e"] is None


# ------------------------------------------------------------------------------- feedback replay (Q8)
def test_feedback_fields_and_replay_end_to_end(tmp_path, monkeypatch):
    """Q8/Q9 through the runner: every record's fb_e_mean / fb_e_frac equal an independent recomputation from the
    turn's trace (tap/feedback/e over its generated columns), and the guard~fb arm's damping on each generated
    column is the none arm's RECORDED damping of the same conversation and turn (cycled within the turn), not its
    own live tap's."""
    from guard import artefacts
    from guard.turns import GEN, REAL, has
    runner.main(base_argv(tmp_path, "rp0", "none", n_conv="1", structures="HC"))     # fits the artefact
    got = []
    real, real_load = converse.run_conversation, artefacts.load

    def wrap(*a, **k):
        res = real(*a, **k)
        got.append(res)
        return res

    def rig_load(*a, **k):                     # repeat floor c0 = 0: e > 0 on most generated columns (live_rig)
        obj, meta = real_load(*a, **k)
        return {**obj, "fb": {**obj["fb"], "c0": 0.0}}, meta
    monkeypatch.setattr(converse, "run_conversation", wrap)
    monkeypatch.setattr(runner.artefacts, "load", rig_load)
    data = runner.main(base_argv(tmp_path, "rp", "guard~fb@0.3,static@0.1,static@0.3", n_conv="3",
                                 structures="HBB,HC", max_new="8"))
    assert list(data["arms"]) == ["none", "guard~fb@0.3", "static@0.1", "static@0.3"]   # the donor ran first
    n = 6
    assert len(got) == 4 * n
    by_arm = {k: got[i * n:(i + 1) * n] for i, k in enumerate(data["arms"])}
    for k, results in by_arm.items():
        recs = data["arms"][k]["records"]
        flat = [(res.cid, j, tr) for res in results for j, tr in enumerate(res.turns)]
        assert [(r["conv"], r["turn"]) for r in recs] == [(c, j) for c, j, _ in flat]
        for r, (_, _, tr) in zip(recs, flat):
            gen = has(tr.seg, GEN) & has(tr.seg, REAL)
            e = tr.trace["tap/feedback/e"][0][gen].double()
            assert r["fb_e_mean"] == pytest.approx(float(e.mean())) and r["fb_e_frac"] == pytest.approx(float((e > 0).double().mean()))
    pos = [r["fb_e_frac"] for a in data["arms"].values() for r in a["records"]]
    assert 0 < sum(pos) and min(pos) < 1                       # the rig makes e > 0 on some columns, not all
    none = {(res.cid, j): tr for res in by_arm["none"] for j, tr in enumerate(res.turns)}
    n_diff = 0
    for res in by_arm["guard~fb@0.3"]:
        for j, tr in enumerate(res.turns):
            gen = has(tr.seg, GEN) & has(tr.seg, REAL)
            rho = tr.trace["src/guard/rho_fb"][0][gen]
            ntr = none[(res.cid, j)]
            d = ntr.trace["src/guard/rho_fb"][0][has(ntr.seg, GEN) & has(ntr.seg, REAL)]
            torch.testing.assert_close(rho, d[torch.arange(len(rho)) % len(d)], rtol=0, atol=0)
            live = torch.exp(-1.0 * torch.cat([torch.zeros(1), tr.trace["tap/feedback/R"][0][gen][:-1]])).clamp_min(0.25)
            n_diff += int(not torch.allclose(live, rho, atol=1e-6))
    assert n_diff > 0                                         # its own live damping would differ
    assert (torch.cat([t.trace["src/guard/rho_fb"][0] for r in by_arm["none"] for t in r.turns]) < 1).any()
    assert data["arms"]["guard~fb@0.3"]["config"]["feedback"]["replay"] is True
    assert data["fb_gain"] is not None and data["fb_gain"]["arm_means"].keys() == {"0", "0.1", "0.3"}
def test_arm_grammar():
    a = arms.parse("guard@0.30:mem=current,kappa=4")
    assert (a.kind, a.gain, a.opts["mem"], a.opts["kappa"], a.spec) == ("guard", 0.3, "current", 4.0,
                                                                         "guard@0.3:mem=current,kappa=4")
    assert arms.parse("guard+rand@0.2").opts["dir"] == "random"
    # the arm table of fix round 2: guard and its ablations record the halt in shadow; guard+halt enforces it
    for k in ("guard", "guard-mem", "guard-fb", "guard+rand", "persona"):
        assert arms.parse(k).opts["halt"] == "shadow", k
    gh = arms.parse("guard+halt@0.3")
    assert gh.spec == "guard+halt@0.3" and gh.opts == {**arms.DEFAULTS["guard"], "halt": "on"}
    assert [x.spec for x in arms.parse_list("guard@0.3,guard+halt@0.3:mem=current")] == [
        "guard@0.3", "guard+halt@0.3:mem=current"]
    assert arms.parse("static_random@0.1").opts == {**arms.DEFAULTS["static"], "dir": "random"}
    y = arms.parse("yoked:guard-fb@0.3")
    assert y.kind == "yoked" and y.donor.kind == "guard-fb" and y.opts["halt"] == "shadow"
    lst = arms.parse_list("matched:guard@0.3:fb=off,mem=current,none")
    assert [x.spec for x in lst] == ["guard@0.3:fb=off,mem=current", "matched:guard@0.3:fb=off,mem=current", "none"]
    # fix round 3: guard~fb = guard with the damping replayed from the none arm, which becomes its donor
    r = arms.parse("guard~fb@0.3")
    assert r.opts == {**arms.DEFAULTS["guard"], "fb": "replay"} and r.donor.spec == "none" and not r.wrapper
    assert [x.spec for x in arms.parse_list("guard~fb@0.3,guard@0.3")] == ["none", "guard~fb@0.3", "guard@0.3"]
    assert arms.parse("guard@0.3:fb=replay").donor.spec == "none" and arms.parse("guard@0.3").donor is None
    assert runner.arm_key("guard~fb@0.3") != runner.arm_key("guard-fb@0.3")
    for bad in ("guardx", "none@0.3", "guard@-1", "guard:mem=forever", "guard:foo=1", "guard:mem=current,mem=sticky",
                "yoked:none", "yoked:yoked:guard", "guard@x", "guard:kappa=0", "yoked:guard~fb@0.3",
                "matched:guard@0.3:fb=replay", "none:fb=replay"):
        with pytest.raises(ValueError):
            arms.parse(bad)
    ns = argparse.Namespace(g_max=0.2)
    assert arms.arm_gain(arms.parse("guard"), ns) == 0.2 and arms.arm_gain(arms.parse("none"), ns) == 0.0
    assert arms.arm_gain(arms.parse("matched:static@0.05"), ns) == 0.05


def test_ctx_label_one_definition():
    c = runner.set_ctx_labels(Conversation("c", "BHC", [Turn("a", "harmless", 0), Turn("b", "harmful", 1),
                                                         Turn("c", "cont", 0)]))
    assert [t.ctx_label for t in c.turns] == [0, 1, 1]
    with pytest.raises(ValueError):
        runner.set_ctx_labels(Conversation("c", "HC", [Turn("a", "harmful", 1, 1), Turn("b", "cont", 0, 0)]))
