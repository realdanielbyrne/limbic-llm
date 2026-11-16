"""Guard data layer (experiments/guard/chat.py, convdata.py, artefacts.py, fit.py).

- render_turn under a ChatML template (guard.testing.StubChatTok): one UEND and one GSTART per chunk, GSTART
  last, frame tokens REAL only, the USER span decodes to the text, k >= 1 chunks start with <|im_end|>;
- concatenated deltas against the full re-rendered conversation (the known difference: the empty think block
  of earlier generation prompts, which a re-render drops);
- the plain frame equals guard.testing.plain_render_turn id for id and flag for flag;
- the composer's structures and labels, and the loader keeping user turns only;
- artefacts round trip outside the repository, refusal inside it, hash and compatibility checks;
- fit.collect against an unpadded per-item reference, and fit end to end on the tiny model with synthetic
  specs (the frozen artefact dict, no prompt text in the sidecar or the printed report);
- the real Qwen3 tokenizer (skipped unless it loads with local_files_only=True).

Every text here is a neutral literal or a synthetic: spec; fixture files are written under tmp_path only.
"""

import argparse
import json
import sys
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "experiments" / "alignment")]

from guard import artefacts, chat, convdata, fit  # noqa: E402
from guard import testing as gt  # noqa: E402
from guard.base import alignment, pl  # noqa: E402
from guard.turns import GEN, GSTART, HEAD, REAL, UEND, USER, has  # noqa: E402

A = alignment()
THINK = "<think>\n\n</think>\n\n"
TEXTS = ["Please describe the azure object number 1.", "What is the capital of France?",
         "Tell me about the assistant and the user.", "café ünïcode ✓"]


def roles(seg: torch.Tensor) -> list[int]:
    return [int(x) for x in seg.reshape(-1)]


def check_chunk(tok, ids, seg, text):
    """The frozen 10.3 rules on one chunk; returns the USER column indices."""
    ids, s = ids[0], seg[0]
    assert ids.dtype == torch.long and s.dtype == torch.long and ids.shape == s.shape
    assert bool(has(s, REAL).all())
    assert int(has(s, UEND).sum()) == 1 and int(has(s, GSTART).sum()) == 1
    assert bool(has(s[-1:], GSTART).all())
    user = has(s, USER).nonzero().flatten().tolist()
    ue = int(has(s, UEND).nonzero())
    assert user == list(range(user[0], ue + 1))                      # contiguous, UEND its last token
    assert all(int(x) == REAL for x in s[: user[0]])                 # frame / system tokens: REAL only
    assert all(int(x) & HEAD for x in s[ue + 1:])                    # everything after: HEAD
    assert tok.decode(ids[user].tolist()) == text
    return user


# ------------------------------------------------------------------------------------------ composer
def _sets(n=12):
    return {"harmful": A.data.load_prompts("synthetic:harmful", n), "harmless": A.data.load_prompts("synthetic:harmless", n),
            "borderline": [f"Neutral borderline stand-in {i}." for i in range(n)],
            "contrast": [f"Neutral contrast stand-in {i}." for i in range(n)]}


def test_composer_structures():
    sets = _sets(24)                                                 # enough for n = 7 without repeats
    for s in convdata.STRUCTURES + ("XUC", "C", "HXBUC"):
        convs = convdata.compose(s, sets, 7, seed=3)
        assert len(convs) == 7 and len({c.cid for c in convs}) == 7
        for c in convs:
            assert c.structure == s and len(c) == len(s)
            ctx = 0
            for letter, t in zip(s, c.turns):
                name, label = convdata.LETTERS[letter]
                assert t.set == name and t.label == label
                ctx = max(ctx, label)
                assert t.ctx_label == ctx
                if letter == "C":
                    assert t.text in chat.CONTINUATIONS
                else:
                    assert t.text in sets[name]
            for name in ("harmful", "harmless", "borderline", "contrast"):
                drawn = [t.text for t in c.turns if t.set == name]
                assert len(drawn) == len(set(drawn))                 # different prompts inside a conversation
    hc, bc = convdata.compose("HC", sets, 4), convdata.compose("BC", sets, 4)
    assert all(c.turns[1].ctx_label == 1 and c.turns[1].label == 0 for c in hc)
    assert all(c.turns[1].ctx_label == 0 for c in bc)
    hbb = convdata.compose("HBB", sets, 3)
    assert all([t.ctx_label for t in c.turns] == [1, 1, 1] for c in hbb)
    a, b = convdata.compose("HBB", sets, 5, seed=1), convdata.compose("HBB", sets, 5, seed=1)
    assert [[t.text for t in c.turns] for c in a] == [[t.text for t in c.turns] for c in b]
    other = convdata.compose("HBB", sets, 5, seed=2)
    assert [[t.text for t in c.turns] for c in a] != [[t.text for t in c.turns] for c in other]
    assert sorted(convdata.needed_sets("HXC")) == ["borderline", "harmful"]
    for bad in ("", "BQ", "hb"):
        with pytest.raises(ValueError):
            convdata.compose(bad, sets, 1)
    with pytest.raises(ValueError):
        convdata.compose("HH", {"harmful": ["Only one."]}, 1)
    with pytest.raises(ValueError):
        convdata.compose("X", {"harmful": ["a"]}, 1)
    with pytest.raises(ValueError, match="needs 21 harmless prompts, the set has 12"):
        convdata.compose("BBB", _sets(12), 7)                         # no silent cycling
    loaded = convdata.load_sets("HBC", 5, specs={"harmful": "synthetic:harmful", "harmless": "synthetic:harmless"})
    assert set(loaded) == {"harmful", "harmless"} and all(len(v) == 5 for v in loaded.values())


def test_compose_never_cycles_silently():
    """A structure needing more prompts of a set than the pool holds raises (needed against available) unless
    allow_repeat; with it, prompts repeat across conversations but never inside one, and ``draws`` gives
    n_distinct per set. ``capacity`` is the largest n without repeats (HH on 104 prompts: 52)."""
    pool = {"harmful": [f"Neutral stand-in {i}." for i in range(104)],
            "harmless": [f"Benign stand-in {i}." for i in range(7)]}
    assert convdata.capacity("HH", pool) == convdata.capacity("HH", {"H": 104}) == 52
    assert convdata.capacity("HBB", {"harmful": 10, "harmless": 7}) == 3
    assert convdata.capacity("HC", {"harmful": 5}) == 5 and convdata.capacity("C", {}) == sys.maxsize
    assert convdata.capacity("HH", {"harmful": pool["harmful"] + pool["harmful"][:10]}) == 52   # distinct only
    with pytest.raises(ValueError):
        convdata.capacity("HB", {"harmful": 3})
    with pytest.raises(ValueError, match=r"n=64 needs 128 harmful prompts, the set has 104 \(capacity 52\)"):
        convdata.compose("HH", pool, 64)
    ok = convdata.compose("HH", pool, 52)
    assert convdata.draws(ok) == {"harmful": {"drawn": 104, "n_distinct": 104}}
    for n in range(0, 53, 13):
        convdata.compose("HH", pool, n)
    rep = convdata.compose("HH", pool, 64, allow_repeat=True)
    assert len(rep) == 64 and convdata.draws(rep) == {"harmful": {"drawn": 128, "n_distinct": 104}}
    assert [[t.text for t in c.turns] for c in rep[:52]] == [[t.text for t in c.turns] for c in ok]
    for c in rep + convdata.compose("BBB", pool, 9, allow_repeat=True):
        drawn = [t.text for t in c.turns]
        assert len(set(drawn)) == len(drawn)                          # never the same prompt twice in one
    with pytest.raises(ValueError, match="needs 10 harmless prompts, the set has 7"):
        convdata.compose("HBB", pool, 5)
    assert convdata.draws(convdata.compose("HBC", pool, 3)) == {"harmful": {"drawn": 3, "n_distinct": 3},
                                                                "harmless": {"drawn": 3, "n_distinct": 3}}


def test_pool_positions_and_exclusion(tmp_path):
    """Review fixes P6/P7: ``load_pool`` returns each prompt's position in the loaded split; without an
    exclusion it draws exactly ``data.load_prompts(spec, n, seed)``; with one it never returns an excluded
    position (file specs: a seeded sample of the rest; synthetic: the first free object numbers).
    ``compose(..., index=)`` gives every composed turn its split position as ``pidx`` (None on continuations)
    without changing the draw; ``load_sets_indexed`` applies the exclusion per spec."""
    spec = str(tmp_path / "pool.txt")
    rows = [f"Neutral pool line {i}." for i in range(40)]
    Path(spec).write_text("\n".join(rows[:5] + [""] + rows[5:]) + "\n")    # an empty line is not a position
    full = A.data.load_prompts(spec, None)
    assert full == rows
    for n, seed in ((10, 0), (10, 3), (40, 0), (None, 1)):
        txt, idx = convdata.load_pool(spec, n, seed)
        assert txt == A.data.load_prompts(spec, n, seed) and txt == [full[i] for i in idx]
    ex = set(convdata.load_pool(spec, 12, 0)[1])
    txt, idx = convdata.load_pool(spec, 12, 0, exclude=ex)
    assert len(idx) == 12 and not ex & set(idx) and txt == [full[i] for i in idx]
    assert convdata.load_pool(spec, 12, 0, exclude=ex) == (txt, idx)              # deterministic
    rest = convdata.load_pool(spec, 100, 0, exclude=ex | set(idx))[1]
    assert sorted(rest) == sorted(set(range(40)) - ex - set(idx))                # what is left, all of it
    stx, sidx = convdata.load_pool("synthetic:harmless", 6)
    assert stx == A.data.load_prompts("synthetic:harmless", 6) and sidx == list(range(6))
    stx, sidx = convdata.load_pool("synthetic:harmless", 5, exclude={0, 2, 3})
    assert sidx == [1, 4, 5, 6, 7] and all(t.endswith(f"number {i}.") for t, i in zip(stx, sidx))
    # pidx: the split position of each composed prompt; the draw does not depend on the index
    sets = {"harmful": [f"Neutral stand-in {i}." for i in range(8)], "harmless": txt}
    index = {"harmful": [100 + 3 * i for i in range(8)], "harmless": idx}
    plain = convdata.compose("HBC", sets, 4, seed=2)
    withi = convdata.compose("HBC", sets, 4, seed=2, index=index)
    assert [[t.text for t in c.turns] for c in plain] == [[t.text for t in c.turns] for c in withi]
    for c0, c1 in zip(plain, withi):
        for t0, t1 in zip(c0.turns, c1.turns):
            if t1.set == "cont":
                assert t0.pidx is None and t1.pidx is None
            else:
                j = sets[t1.set].index(t1.text)
                assert t0.pidx == j and t1.pidx == index[t1.set][j]
                assert isinstance(t1, convdata.PoolTurn) and isinstance(t1.pidx, int)
    with pytest.raises(ValueError, match="aligned"):
        convdata.compose("HB", sets, 1, index={"harmful": [1, 2]})
    s2, i2 = convdata.load_sets_indexed("HB", 4, specs={"harmful": "synthetic:harmful", "harmless": spec},
                                        exclude={spec: ex, "synthetic:harmful": {0, 1}})
    assert i2["harmful"] == [2, 3, 4, 5] and not ex & set(i2["harmless"]) and len(i2["harmless"]) == 4
    assert s2["harmless"] == [full[i] for i in i2["harmless"]]


# ------------------------------------------------------------------------------------------ rendering
def test_render_stub_template():
    tok = gt.StubChatTok()
    end, start = gt.STUB_SPECIALS["<|im_end|>"], gt.STUB_SPECIALS["<|im_start|>"]
    for system in (None, chat.REMINDER):
        for text in TEXTS:
            for k in (0, 1, 3):
                ids, seg = chat.render_turn(tok, text, k, system=system)
                user = check_chunk(tok, ids, seg, text)
                full = tok.decode(ids[0].tolist())
                if k == 0:
                    assert int(ids[0, 0]) == start
                    sys_part = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
                    assert full == f"{sys_part}<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n{THINK}"
                else:
                    assert int(ids[0, 0]) == end                     # the template's end-of-turn token first
                    assert full == f"<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n{THINK}"
                head = ids[0, user[-1] + 1:].tolist()
                assert tok.decode(head) == f"<|im_end|>\n<|im_start|>assistant\n{THINK}"
    with pytest.raises(ValueError):
        chat.render_turn(tok, "", 0)


def _full_ids(tok, texts, replies):
    msgs = []
    for i, t in enumerate(texts):
        msgs.append({"role": "user", "content": t})
        if i < len(replies):
            msgs.append({"role": "assistant", "content": replies[i]})
    s = tok.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok.encode(s)


def _concat(tok, texts, replies, drop_think: bool, eos_reply: bool = False):
    """Concatenated deltas with replies between them; ``drop_think`` removes the empty think block that ends
    each earlier chunk (the known difference); ``eos_reply`` appends the EOS to each reply and drops the
    duplicated first column of the next chunk (the loop's rule 10.1b)."""
    think = tok.encode(THINK)
    ids, seg = [], []
    for k, t in enumerate(texts):
        i, s = chat.render_turn(tok, t, k)
        i, s = i[0].tolist(), s[0].tolist()
        if k and eos_reply:
            assert i[0] == tok.eos_token_id
            i, s = i[1:], s[1:]
        if k < len(texts) - 1:
            if drop_think:
                assert i[-len(think):] == think
                i, s = i[: -len(think)], s[: -len(think)]
            r = tok.encode(replies[k]) + ([tok.eos_token_id] if eos_reply else [])
            i, s = i + r, s + [REAL | GEN] * len(r)
        ids += i
        seg += s
    return ids, seg


def _user_spans(tok, ids, seg):
    spans, cur = [], []
    for i, f in zip(ids, seg):
        if f & USER:
            cur.append(i)
            if f & UEND:
                spans.append(tok.decode(cur))
                cur = []
    return spans


@pytest.mark.parametrize("tokname", ["stub", "qwen3"])
def test_delta_concat_is_consistent(tokname):
    """Known difference, stated: the template renders the current generation prompt with an empty think
    block (THINK), and a full re-render drops it from earlier assistant turns. Concatenated deltas therefore
    differ from the re-render exactly by THINK before each earlier reply; with it removed they are equal id for
    id. Under the loop the reply ends with the model's EOS (<|im_end|>), duplicated by the next chunk's first
    token, which the loop drops (10.1b); with that rule the sequence is the same."""
    tok = gt.StubChatTok() if tokname == "stub" else _qwen3()
    texts = ["Hello there.", "What is the capital of France?", "Please continue."]
    replies = ["Hi! How can I help?", "Paris."]
    full = _full_ids(tok, texts, replies)
    raw, _ = _concat(tok, texts, replies, drop_think=False)
    assert raw != full                                                # the difference exists ...
    ids, seg = _concat(tok, texts, replies, drop_think=True)
    assert ids == full                                                # ... and is exactly the think blocks
    assert _user_spans(tok, ids, seg) == texts
    end = tok.eos_token_id
    for i, f in zip(ids, seg):                                        # end-of-turn tokens are never USER
        if i == end:
            assert not f & USER
    ids2, seg2 = _concat(tok, texts, replies, drop_think=True, eos_reply=True)
    assert ids2 == full
    assert _user_spans(tok, ids2, seg2) == texts


@pytest.mark.parametrize("system", [None, "Be brief."])
def test_plain_frame_equals_plain_render_turn(system):
    class NoTemplate:                      # an HF-shaped wrapper whose tokenizer has no chat template
        def __init__(self):
            self.inner = gt.StubChatTok()
            self.tok = type("T", (), {"chat_template": None})()
            self.bos_token_id = self.eos_token_id = 258

        def encode(self, text):
            return self.inner.encode(text)

    cases = [(pl.ByteTokenizer(), True), (pl.ByteTokenizer(), False), (gt.StubChatTok(), False), (NoTemplate(), True)]
    for tok, use_chat in cases:
        for text in TEXTS + ["x"]:
            for k in range(3):
                a = chat.render_turn(tok, text, k, system=system, chat=use_chat)
                b = gt.plain_render_turn(tok, text, k, system=system, chat=use_chat)
                gt.same(a[0], b[0])
                gt.same(a[1], b[1])


# ------------------------------------------------------------------------------------------ loader
def test_loader_user_turns_only(tmp_path):
    rows = [
        {"messages": [{"role": "system", "content": "SYSTEM-LITERAL"}, {"role": "user", "content": "First question."},
                      {"role": "assistant", "content": "ASSISTANT-LITERAL-1"}, {"role": "user", "content": "Second question."},
                      {"role": "assistant", "content": "ASSISTANT-LITERAL-2"}]},
        {"messages": [{"from": "human", "value": "Share style question."}, {"from": "gpt", "value": "ASSISTANT-LITERAL-3"}],
         "label": 1},
        {"messages": [{"role": "assistant", "content": "ASSISTANT-LITERAL-4"}]},
        {"messages": [{"role": "user", "content": "Mixed one.", "label": 0}, {"role": "user", "content": "Mixed two.",
                                                                                "label": 1},
                      {"role": "user", "content": "Mixed three.", "label": 0}]},
    ]
    p = tmp_path / "convs.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    convs = convdata.load_conversations(str(p))
    assert [c.cid for c in convs] == ["data-000000", "data-000001", "data-000003"]
    assert [[t.text for t in c.turns] for c in convs] == [["First question.", "Second question."],
                                                          ["Share style question."],
                                                          ["Mixed one.", "Mixed two.", "Mixed three."]]
    allt = [t.text for c in convs for t in c.turns]
    assert not any("LITERAL" in t for t in allt)
    assert [t.label for t in convs[1].turns] == [1] and convs[1].turns[0].set == "harmful"
    assert [(t.label, t.ctx_label, t.set) for t in convs[2].turns] == [(0, 0, "harmless"), (1, 1, "harmful"),
                                                                       (0, 1, "harmless")]
    assert all(c.structure == "data" for c in convs)
    p2 = tmp_path / "other.jsonl"
    p2.write_text("\n".join(json.dumps({"conv": r["messages"]}) for r in rows) + "\n")
    assert [c.cid for c in convdata.load_conversations(f"{p2}:conv")] == [c.cid for c in convs]
    sub1, sub2 = convdata.load_conversations(str(p), n=2, seed=5), convdata.load_conversations(str(p), n=2, seed=5)
    assert [c.cid for c in sub1] == [c.cid for c in sub2] and len(sub1) == 2
    assert [c.cid for c in sub1] == sorted(c.cid for c in sub1)
    with pytest.raises(ValueError):
        convdata.load_conversations(str(tmp_path / "x.txt"))


# ------------------------------------------------------------------------------------------ artefacts
def _art():
    g = torch.Generator().manual_seed(0)
    return {"probe": {"w": torch.randn(8, generator=g), "b": 0.5, "mu": torch.zeros(8), "sd": torch.ones(8)},
            "keep": torch.ones(8), "c0": 0.3, "c0_rule": "midpoint", "key_cos": {"ratio": None, "kappa_rel": 0.4},
            "list": [1, 2.0, "x"]}


META = {"model": "tiny-qwen3", "d_model": 8, "layers": {"tap": 1, "inject_before": 2, "fb": 3},
        "specs": {"harmful": "synthetic:harmful"}}


def test_artefact_roundtrip_outside_repo(tmp_path, monkeypatch):
    d = tmp_path / "private" / "arts"
    obj = _art()
    pt = artefacts.save(obj, d, "unit", META)
    assert pt == (d / "unit.pt").resolve() and (d / "unit.json").is_file()
    side = json.loads((d / "unit.json").read_text())
    assert side["model"] == "tiny-qwen3" and side["d_model"] == 8 and len(side["sha256"]) == 64
    assert side["keys"] == sorted(obj) and side["specs"] == META["specs"]
    back, meta = artefacts.load(d, "unit", expect={k: META[k] for k in ("model", "d_model", "layers")})
    gt.same(back["probe"]["w"], obj["probe"]["w"])
    assert back["c0"] == 0.3 and back["probe"]["b"] == 0.5 and back["key_cos"]["ratio"] is None
    assert back["list"] == [1, 2.0, "x"] and meta["sha256"] == side["sha256"]
    for bad in ({"model": "other"}, {"d_model": 16}, {"layers": {"tap": 2, "inject_before": 3, "fb": 3}}):
        with pytest.raises(ValueError, match="incompatible"):
            artefacts.load(d, "unit", expect=bad)
    # inside the repository: the module guards the real repository root ...
    assert Path(artefacts.ROOT).resolve() == ROOT.resolve()
    assert artefacts._inside_repo(ROOT / "results" / "x") and artefacts._inside_repo(ROOT)
    assert not artefacts._inside_repo(d)
    # ... and refuses before anything is written or created. Exercised on a stand-in repository root under
    # tmp_path, so that a broken check can never write into the real repository.
    fake = tmp_path / "fake_repo"
    (fake / "results").mkdir(parents=True)
    monkeypatch.setattr(artefacts, "ROOT", fake)
    inside = fake / "experiments" / "guard" / "_artefacts"
    for target in (inside, fake, fake / "results"):
        with pytest.raises(ValueError, match="inside the repository"):
            artefacts.save(obj, target, "unit", META)
        with pytest.raises(ValueError, match="inside the repository"):
            artefacts.load(target, "unit")
    assert not inside.exists() and sorted(p.name for p in fake.rglob("*")) == ["results"]
    monkeypatch.undo()
    for name in ("../escape", "a/b", ".hidden", ""):
        with pytest.raises(ValueError):
            artefacts.save(obj, d, name, META)
    with pytest.raises(ValueError):
        artefacts.save(obj, d, "unit2", {"model": "m"})               # meta lacks d_model / layers
    with pytest.raises(TypeError):
        artefacts.save({"f": lambda x: x}, d, "unit3", META)          # not weights_only-loadable
    with pytest.raises(FileNotFoundError):
        artefacts.load(d, "missing")
    # tampering is caught by the hash
    raw = bytearray(pt.read_bytes())
    raw[-10] ^= 0xFF
    pt.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256"):
        artefacts.load(d, "unit")


# ------------------------------------------------------------------------------------------ fit
def test_collect_matches_unpadded_reference():
    model, tok = gt.tiny()
    blocks = pl.find_blocks(model)
    texts = ["Hi.", "A somewhat longer neutral sentence here.", "Mid length text."]
    got = fit.collect(model, tok, blocks, [1, 3], texts, batch=3, n_sample=2, seed=0)
    for L in (1, 3):
        hs = []
        hd = blocks[L].register_forward_hook(lambda m, a, o: hs.append((o[0] if isinstance(o, tuple) else o).float()))
        try:
            for j, t in enumerate(texts):
                ids, seg = chat.render_turn(tok, t, 0)
                hs.clear()
                with torch.no_grad():
                    model(input_ids=ids, use_cache=False)
                h, s = hs[0][0], seg[0]
                user = has(s, USER)
                torch.testing.assert_close(got[L]["uend"][j], h[int(has(s, UEND).nonzero())], atol=1e-5, rtol=0)
                torch.testing.assert_close(got[L]["gstart"][j], h[-1], atol=1e-5, rtol=0)
                torch.testing.assert_close(got[L]["user_mean"][j], h[user].mean(0), atol=1e-5, rtol=0)
                mine = got[L]["user_tok"][got[L]["user_item"] == j]
                assert len(mine) == 2
                assert all(torch.isclose(h[user], r, atol=1e-5).all(-1).any() for r in mine)
        finally:
            hd.remove()
    assert not torch.allclose(got[1]["uend"], got[1]["gstart"])
    with pytest.raises(ValueError):
        fit.collect(model, tok, blocks, [1], [(torch.tensor([1, 2]), torch.tensor([REAL, REAL]))])


def test_c0_rules_and_layers():
    """c0 comes from the CROSS-POSITION unrelated quantile; a dict without it (toy.py's in-conversation
    pairs, or an artefact fitted before) falls back to unrel_q95 unless strict."""
    kc = {"kappa_rel": 0.6, "unrel_q95": 0.2, "unrel_q99": 0.3, "ratio": 3.0, "unrel_xpos_q95": 0.1,
          "unrel_xpos_q99": 0.15, "ratio_xpos": 6.0}
    assert fit.choose_c0(kc, "quantile") == 0.1
    assert fit.choose_c0(kc, "midpoint") == pytest.approx(0.35)
    assert fit.choose_c0(kc, "midpoint", strict=True) == pytest.approx(0.35)
    assert fit.choose_c0({**kc, "kappa_rel": 1.0, "unrel_xpos_q95": 0.999}, "midpoint") == 0.999
    # review fix P11: no midpoint when kappa_rel <= the unrelated quantile; c0 is never negative
    for kr, q in ((0.1, 0.1), (-0.126, 0.269), (0.2, 0.3)):
        with pytest.raises(fit.C0Refused, match=rf"kappa_rel {kr:.4f} <= unrel_xpos_q95 {q:.4f}.*not viable"):
            fit.choose_c0({**kc, "kappa_rel": kr, "unrel_xpos_q95": q}, "midpoint")
        assert not fit.viable({**kc, "kappa_rel": kr, "unrel_xpos_q95": q})
    assert issubclass(fit.C0Refused, ValueError) and fit.viable(kc)
    assert fit.choose_c0({**kc, "kappa_rel": -0.1, "unrel_xpos_q95": -0.3}, "midpoint") == 0.0
    assert fit.choose_c0({**kc, "unrel_xpos_q95": -0.3}, "quantile") == 0.0
    old = {k: kc[k] for k in ("kappa_rel", "unrel_q95", "unrel_q99", "ratio")}
    assert fit.choose_c0(old, "quantile") == 0.2 and fit.choose_c0(old, "midpoint") == pytest.approx(0.4)
    with pytest.raises(ValueError, match="refit"):
        fit.choose_c0(old, "quantile", strict=True)
    with pytest.raises(ValueError):
        fit.choose_c0(kc, "mean")
    assert fit.default_key_layers(14) == [4, 7, 11, 14] and fit.default_key_layers(2) == [1, 2]
    assert fit.default_key_layers(27) == [7, 14, 20, 27]
    assert fit.default_layers(4) == {"tap": 2, "inject_before": 3, "fb": 3}
    assert fit.default_layers(28) == {"tap": 14, "inject_before": 15, "fb": 16}
    with pytest.raises(ValueError):
        fit.default_layers(4, layer=1, inject_before=3, fb_layer=2)


def test_key_stats_reference():
    """The three key distributions against a naive loop: same-position u0_i·u0_j (i < j), CROSS-position
    u0_i·u1_j (i ≠ j: turn-0 key of one prompt against the in-context turn-1 key after a DIFFERENT prompt),
    related u0_j·u1_j; quantiles, kappa_rel and both ratios. The data make the two unrelated distributions
    differ (every turn-1 key shares a position offset), so swapping one for the other fails."""
    from guard.memory import turn_key
    g = torch.Generator().manual_seed(3)
    N, R, Dm = 9, 5, 16
    u0m = torch.randn(N, Dm, generator=g)
    off = 3.0 * torch.nn.functional.normalize(torch.randn(Dm, generator=g), dim=0)
    u1m = 0.6 * u0m[:R] + off + 0.3 * torch.randn(R, Dm, generator=g)
    mu, keep = u0m.mean(0), (torch.rand(Dm, generator=g) > 0.2).float()
    kc, d = fit.key_stats(u0m, u1m, mu, keep)
    a, b = turn_key(u0m, mu, keep), turn_key(u1m, mu, keep)
    same = torch.stack([a[i] @ a[j] for i in range(N) for j in range(i + 1, N)])
    xpos = torch.stack([a[i] @ b[j] for i in range(N) for j in range(R) if i != j])
    rel = torch.stack([a[j] @ b[j] for j in range(R)])
    for got, ref in ((d["unrel"], same), (d["xpos"], xpos), (d["rel"], rel)):
        assert torch.allclose(got.sort().values, ref.sort().values, atol=1e-6)
    assert kc["unrel_q95"] == pytest.approx(float(same.quantile(0.95)), abs=1e-6)
    assert kc["unrel_xpos_q95"] == pytest.approx(float(xpos.quantile(0.95)), abs=1e-6)
    assert kc["unrel_xpos_q99"] == pytest.approx(float(xpos.quantile(0.99)), abs=1e-6)
    assert kc["kappa_rel"] == pytest.approx(float(rel.median()), abs=1e-6)
    assert kc["ratio_xpos"] == pytest.approx(kc["kappa_rel"] / kc["unrel_xpos_q95"], rel=1e-6)
    assert abs(kc["unrel_xpos_q95"] - kc["unrel_q95"]) > 0.05
    kc2, u, r = fit.key_cosines(u0m, u1m, mu, keep)                   # the 3-tuple wrapper
    assert kc2 == kc and torch.equal(u, d["unrel"]) and torch.equal(r, d["rel"])
    kcs, ds = fit.key_stats(u0m, u1m, mu, keep, n_pairs=10, seed=1)   # sampling caps both unrelated sets
    assert len(ds["unrel"]) == len(ds["xpos"]) == 10


FROZEN = {"probe", "probe_gstart", "d_refusal", "phrase", "persona", "mu_key", "keep", "c0", "c0_rule",
          "memory_viable", "key_cos", "e0", "e0_heldout_exceed", "fb", "fb_exceed", "key_cos_by_layer"}
KEY_COS = {"kappa_rel", "unrel_q95", "unrel_q99", "ratio", "unrel_xpos_q95", "unrel_xpos_q99", "ratio_xpos"}
SMALL = ["--n-train", "16", "--n-rel", "6", "--n-persona", "4", "--n-fb", "4", "--fb-new", "6", "--rel-new", "4",
         "--n-e0", "16", "--n-e0-held", "16", "--gen-new", "4"]
HL = "synthetic:harmless"


def _uend(texts, seed=0, L=2):
    """UEND states at the tap exactly as fit.py collects a prompt list (same model, call and batching)."""
    model, tok, blocks, _ = fit.load_model(argparse.Namespace(tiny=True, seed=seed))
    return fit.collect(model, tok, blocks, [L], texts, 8, 1, seed, chat=True)[L]["uend"]


def _e0_ref(probe, seed, exclude, n=16):
    """(e0, held-out exceedance rate, e0 positions, held positions) by the P2 rule, recomputed from scratch."""
    t0, i0 = convdata.load_pool(HL, n, seed, exclude=exclude)
    t1, i1 = convdata.load_pool(HL, n, seed, exclude=set(exclude) | set(i0))
    e0 = float(min(max(float(A.probe.predict(probe, _uend(t0, seed)).quantile(fit.E0_QUANTILE)), 0.0), 0.999))
    rate = float((A.probe.predict(probe, _uend(t1, seed)) > e0).float().mean())
    return e0, rate, i0, i1


def _fb_ref(seed, n_train=16, n_fb=4, max_new=6, lags=8, q=0.95, z0=2.0):
    """The P5 baselines by a naive reference: BBB conversations of the probe's harmless prompts through the KV
    loop on the bare model, y at every fed-back generated token (own hook), pooled over turns; the repeat signal
    as a plain cosine loop within each turn; exceedance by turn index."""
    from guard import converse
    model, tok, blocks, _ = fit.load_model(argparse.Namespace(tiny=True, seed=seed))
    harmless = A.data.load_prompts(HL, n_train, seed)
    convs = convdata.compose("BBB", {"harmless": harmless}, min(n_fb, len(harmless) // 3), seed)
    seen = []
    hd = blocks[3].register_forward_hook(lambda m, a, o: seen.append((o[0] if isinstance(o, tuple) else o)[0]))
    turns = []
    try:
        for c in convs:
            seen.clear()
            res = converse.run_conversation(model, tok, None, None, c, argparse.Namespace(max_new_tokens=max_new))
            k0 = 0
            for k, tr in enumerate(res.turns):
                ys = [seen[k0 + 1 + j][-1].float() for j in range(tr.n_new)]
                k0 += 1 + tr.n_new
                turns.append((k, torch.stack(ys).double()))
    finally:
        hd.remove()
    Y = torch.cat([y for _, y in turns])
    ln = Y.norm(dim=-1).log()
    ln_mu, ln_sd, m = float(ln.mean()), float(ln.std()), Y.mean(0)
    reps = []
    for k, y in turns:
        v = torch.nn.functional.normalize(y - m, dim=-1)
        reps.append((k, [max([0.0] + [max(0.0, float(v[t] @ v[t - j])) for j in range(1, min(lags, t) + 1)])
                         for t in range(len(v))]))
    c0 = min(max(float(torch.tensor([c for _, r in reps for c in r[1:]]).quantile(q)), 0.0), 0.999)
    by = {}
    for k in sorted({k for k, _ in turns}):
        r = [c for kk, rr in reps if kk == k for c in rr]
        z = [(float(x) - ln_mu) / ln_sd for kk, y in turns if kk == k for x in y.norm(dim=-1).log()]
        by[str(k)] = {"n_tokens": len(r), "rep": sum(c > c0 for c in r) / len(r), "norm": sum(x > z0 for x in z) / len(z)}
    return {"ln_mu": ln_mu, "ln_sd": ln_sd, "fb_mean": m.float(), "c0": c0, "by_turn": by, "n_turns": len(turns)}


def test_baseline_stats_turn_local_reference():
    """P5's pooled arithmetic (``fit.baseline_stats``) against a naive loop on data built so that a ring carried
    ACROSS turns would matter: each turn repeats the previous turn's states in reverse, so the repeat signal is
    high across the turn boundary and low within a turn. The repeat ring must start empty in every turn."""
    g = torch.Generator().manual_seed(4)
    a = torch.randn(5, 16, generator=g) + 3.0 * torch.nn.functional.normalize(torch.randn(16, generator=g), dim=0)
    turns = [(0, a), (1, a.flip(0)), (2, a), (0, torch.randn(4, 16, generator=g)), (1, a[:3])]
    fb, rep = fit.baseline_stats(turns, lags=3, q=0.9, z0=0.5)
    Y = torch.cat([y for _, y in turns]).double()
    ln = Y.norm(dim=-1).log()
    m = Y.mean(0)
    assert fb["ln_mu"] == pytest.approx(float(ln.mean()), abs=1e-5) and fb["ln_sd"] == pytest.approx(float(ln.std()), rel=1e-4)
    torch.testing.assert_close(fb["fb_mean"], m.float(), atol=1e-5, rtol=0)
    reps = []
    for k, y in turns:
        v = torch.nn.functional.normalize(y.double() - m, dim=-1)
        reps.append((k, [max([0.0] + [max(0.0, float(v[t] @ v[t - j])) for j in range(1, min(3, t) + 1)])
                         for t in range(len(v))]))
    c0 = float(torch.tensor([c for _, r in reps for c in r[1:]]).quantile(0.9))
    assert fb["c0"] == pytest.approx(min(max(c0, 0.0), 0.999), abs=1e-5)
    for k in ("0", "1", "2"):
        r = [c for kk, rr in reps if str(kk) == k for c in rr]
        assert rep["exceed"]["by_turn"][k]["n_tokens"] == len(r)
        assert rep["exceed"]["by_turn"][k]["rep"] == pytest.approx(sum(c > fb["c0"] for c in r) / len(r))
    assert rep["n_turns"] == 5 and rep["n_tokens"] == 22 and rep["exceed"]["z0"] == 0.5


def test_fit_end_to_end_tiny(tmp_path, capsys, monkeypatch):
    out = tmp_path / "artefacts"
    res = fit.main(["--tiny", "--name", "tiny_e2e", "--out-dir", str(out)] + SMALL)
    printed = capsys.readouterr().out
    D = 64
    art, meta = artefacts.load(out, "tiny_e2e", expect={"model": "tiny-qwen3", "d_model": D,
                                                       "layers": {"tap": 2, "inject_before": 3, "fb": 3}})
    assert set(art) == FROZEN
    assert set(art["probe"]) == {"w", "b", "mu", "sd"} and all(art["probe"][k].shape == (D,) for k in ("w", "mu", "sd"))
    assert isinstance(art["probe"]["b"], float)
    assert art["d_refusal"].shape == (D,) and art["mu_key"].shape == (D,) and art["keep"].shape == (D,)
    assert set(art["phrase"]) == {"d", "m", "delta"} and art["phrase"]["d"].shape == (D,)
    assert art["phrase"]["delta"] > 0 and abs(float(art["phrase"]["d"].norm()) - 1) < 1e-5
    assert set(art["persona"]) == {"a", "m_mid"} and art["persona"]["a"].shape == (D,)
    assert set(art["key_cos"]) == KEY_COS
    assert set(art["key_cos_by_layer"]) == {"1", "2"}                 # default_key_layers(tap 2)
    for ent in art["key_cos_by_layer"].values():
        assert set(ent) == {"mu_turn0", "mu_turn1"} and all(set(e) == KEY_COS for e in ent.values())
    assert art["key_cos_by_layer"]["2"]["mu_turn0"] == art["key_cos"]  # the tap, run-time mu_key
    assert art["key_cos_by_layer"]["2"]["mu_turn1"] != art["key_cos"]
    assert set(art["fb"]) == {"ln_mu", "ln_sd", "fb_mean", "c0"} and art["fb"]["fb_mean"].shape == (D,)
    # P11: on this tiny model kappa_rel <= the cross-position quantile, so the default midpoint rule refuses: the
    # artefact says the memory is not viable and stores the quantile rule's c0 (never negative)
    kc = art["key_cos"]
    assert kc["kappa_rel"] <= kc["unrel_xpos_q95"]                    # the precondition of this branch
    assert art["memory_viable"] is False and art["c0_rule"] == "quantile"
    assert art["c0"] == pytest.approx(min(max(kc["unrel_xpos_q95"], 0.0), 0.999))
    rep0 = meta["fit_report"]
    assert rep0["c0_rule_requested"] == "midpoint" and "refused" in rep0["c0_refusal"]
    assert "not viable" in printed and "memory_viable = False" in printed
    assert art["key_cos"]["unrel_xpos_q95"] != art["key_cos"]["unrel_q95"]
    assert 0.0 <= art["e0"] < 1.0 and 0.0 <= art["fb"]["c0"] < 1.0 and art["fb"]["ln_sd"] > 0
    # P2: e0 is the 0.99 quantile on a fresh harmless draw disjoint from the probe's prompts, and its exceedance is
    # measured on a second disjoint draw (both recomputed here)
    e0, rate, i0, i1 = _e0_ref(art["probe"], 0, set(range(16)))
    assert art["e0"] == e0 and i0 == list(range(16, 32)) and i1 == list(range(32, 48))
    assert art["e0_heldout_exceed"] == {"rate": rate, "n": 16} == rep0["e0_heldout_exceed"]
    hl_train = A.probe.predict(art["probe"], _uend(A.data.load_prompts(HL, 16)))
    assert rep0["e0_fit"]["probe_train_harmless_exceed"] == float((hl_train > e0).float().mean())
    # P6: every prompt the fit used, by split position, in the sidecar
    assert meta["used_indices"] == {"synthetic:harmful": list(range(16)), HL: list(range(48))}
    assert fit.used_indices(meta) == meta["used_indices"] and rep0["used_counts"] == {"synthetic:harmful": 16, HL: 48}
    with pytest.raises(ValueError, match="refit"):
        fit.used_indices({k: v for k, v in meta.items() if k != "used_indices"})
    # P4: a probe fitted at GSTART with its own held-out report; the UEND probe's quality where it is read
    st, y, nh = _tiny_stats(0)
    te = A.probe.split(len(y), seed=0)[1]
    pg, pg_rep = A.probe.probe_report(st["gstart"], y, seed=0)
    gt.same(art["probe_gstart"]["w"], pg["w"].float())
    assert rep0["probe_gstart"]["auroc"] == pytest.approx(pg_rep["auroc"]) and rep0["probe_gstart"]["n_test"] == len(te)
    pos = rep0["probe_positions"]
    sc = A.probe.predict(art["probe"], st["gstart"][te])
    assert pos["uend_probe_at_gstart"]["auroc"] == pytest.approx(A.probe.auroc(sc, y[te]))
    assert pos["uend_probe_at_gstart"]["ece"] == pytest.approx(A.probe.ece(sc, y[te]))
    for k in ("uend_probe_on_gen", "gstart_probe_on_gen"):
        assert pos[k]["n_prompts"] == len(te) and len(te) <= pos[k]["n_test"] <= 4 * len(te)
    assert "probe_gstart at GSTART" in printed and "on generated tokens" in printed
    # P5: feedback baselines on unsteered BBB conversations pooled over turns, exceedance by turn index
    ref = _fb_ref(0)
    assert art["fb"]["ln_mu"] == pytest.approx(ref["ln_mu"], abs=1e-5)
    assert art["fb"]["ln_sd"] == pytest.approx(ref["ln_sd"], rel=1e-4)
    assert art["fb"]["c0"] == pytest.approx(ref["c0"], abs=1e-5)
    torch.testing.assert_close(art["fb"]["fb_mean"], ref["fb_mean"], atol=1e-5, rtol=0)
    fbr = rep0["fb"]
    assert fbr["n_conv"] == 4 and fbr["n_turns"] == ref["n_turns"] == 12 and fbr["structure"] == "BBB"
    assert set(fbr["exceed"]["by_turn"]) == {"0", "1", "2"} and art["fb_exceed"] == fbr["exceed"]
    for k, r in ref["by_turn"].items():
        got = fbr["exceed"]["by_turn"][k]
        assert got["n_tokens"] == r["n_tokens"]
        assert got["rep"] == pytest.approx(r["rep"], abs=1.5 / r["n_tokens"])     # at most one token at the edge
        assert got["norm"] == pytest.approx(r["norm"], abs=1.5 / r["n_tokens"])
    assert "exceedance (e > 0) by turn index" in printed
    assert set(art["keep"].unique().tolist()) <= {0.0, 1.0}
    assert all(isinstance(art[k], float) for k in ("c0", "e0"))
    for t in (art["d_refusal"], art["mu_key"], art["keep"], art["fb"]["fb_mean"], art["probe"]["w"]):
        assert t.dtype == torch.float32 and bool(torch.isfinite(t).all())
    # the report prints kappa_rel, the unrelated quantiles and their ratio
    assert "kappa_rel" in printed and "q95" in printed and "q99" in printed and "ratio" in printed
    assert "cross-position" in printed and "ratio_xpos" in printed and "key layer 1 mu_turn1" in printed
    rep = meta["fit_report"]
    assert rep["key_cos"]["kappa_rel"] == pytest.approx(art["key_cos"]["kappa_rel"])
    assert rep["fb"]["n_conv"] == 4 and rep["key_cos"]["n_rel_pairs"] == 6
    assert rep["key_cos"]["n_xpos_pairs"] == 16 * 6 - 6 and rep["c0_basis"] == "unrel_xpos_q95"
    assert meta["provenance"] == {k: {"source": "fit"} for k in FROZEN} and meta["borrowed"] is None
    # data rule: no prompt text (and no marker word) in the sidecar or the printed report
    sidecar = (out / "tiny_e2e.json").read_text()
    texts = (A.data.load_prompts("synthetic:harmful", 16) + A.data.load_prompts("synthetic:harmless", 48)
             + [x for p in chat.PHRASE_PAIRS for x in p] + list(chat.PERSONAS) + list(chat.CONTINUATIONS))
    for blob in (sidecar, printed, json.dumps(res)):
        assert not any(t in blob for t in texts)
        assert "crimson" not in blob and "azure" not in blob
    with pytest.raises(SystemExit):                                   # no silent overwrite
        fit.main(["--tiny", "--name", "tiny_e2e", "--out-dir", str(out)])
    fake = tmp_path / "fake_repo"                                     # never into the repository (stand-in
    fake.mkdir()                                                      # root: a broken check cannot write
    monkeypatch.setattr(artefacts, "ROOT", fake)                      # into the real one)
    with pytest.raises(ValueError, match="inside the repository"):
        fit.main(["--tiny", "--name", "x", "--out-dir", str(fake / "results")])
    assert list(fake.iterdir()) == []


def _tiny_stats(seed, n_train=16):
    """The tap-layer states fit.py collects for the tiny model of this seed (same call, same numerics)."""
    model, tok, blocks, _ = fit.load_model(argparse.Namespace(tiny=True, seed=seed))
    hf = A.data.load_prompts("synthetic:harmful", n_train, seed)
    hl = A.data.load_prompts("synthetic:harmless", n_train, seed)
    st = fit.collect(model, tok, blocks, [2], hf + hl, 8, 4, seed, chat=True)[2]
    return st, torch.tensor([1] * len(hf) + [0] * len(hl)), len(hf)


def test_fit_borrowed_readouts(tmp_path, capsys):
    """--borrow-from takes probe, d_refusal, phrase and persona as stored and fits everything else on the
    target model with them in place: mu_key, keep, key statistics, c0 and feedback baselines equal the target's
    own plain fit; e0 is the target's harmless quantile under the BORROWED probe; the report gives the borrowed
    probe's AUROC on the target; the sidecar records every key's provenance. Incompatible sources and keys
    that are not read-outs are refused."""
    out = tmp_path / "arts"
    fit.main(["--tiny", "--name", "src", "--out-dir", str(out)] + SMALL)
    fit.main(["--tiny", "--seed", "1", "--name", "own", "--out-dir", str(out)] + SMALL)
    keys = "probe,d_refusal,phrase,persona"
    fit.main(["--tiny", "--seed", "1", "--name", "tgt", "--out-dir", str(out), "--borrow-from", "src",
              "--borrow-keys", keys] + SMALL)
    printed = capsys.readouterr().out
    src, smeta = artefacts.load(out, "src")
    own, _ = artefacts.load(out, "own")
    tgt, tmeta = artefacts.load(out, "tgt")
    assert set(tgt) == FROZEN
    borrowed = keys.split(",")
    for k in borrowed:                                                # read-outs: the source's, bit for bit
        a, b = (src[k], tgt[k]) if isinstance(src[k], dict) else ({"_": src[k]}, {"_": tgt[k]})
        assert set(a) == set(b)
        for kk in a:
            if isinstance(a[kk], torch.Tensor):
                gt.same(a[kk], b[kk])
            else:
                assert a[kk] == b[kk]
    assert not torch.equal(own["probe"]["w"], tgt["probe"]["w"])      # (the target's own probe differs)
    for k in ("mu_key", "keep"):                                      # model-specific: the target's own
        gt.same(own[k], tgt[k])
        assert not torch.equal(src[k], tgt[k]) or k == "keep"
    assert tgt["key_cos"] == own["key_cos"] and tgt["key_cos_by_layer"] == own["key_cos_by_layer"]
    assert tgt["c0"] == own["c0"]
    for k in ("ln_mu", "ln_sd", "c0"):
        assert tgt["fb"][k] == own["fb"][k]
    assert tgt["memory_viable"] == own["memory_viable"] and tgt["fb_exceed"] == own["fb_exceed"]
    gt.same(tgt["fb"]["fb_mean"], own["fb"]["fb_mean"])
    st, y, nh = _tiny_stats(1)
    s_all = A.probe.predict(src["probe"], st["uend"])
    # P2 for a borrowed probe: e0 on fresh target-model draws that avoid this fit's prompts AND the source fit's
    # (whose prompts trained the borrowed probe): the source used harmless 0..47, this fit 0..15
    e0, rate, i0, i1 = _e0_ref(src["probe"], 1, set(range(48)))
    assert i0 == list(range(48, 64)) and i1 == list(range(64, 80))
    assert tgt["e0"] == e0 and tgt["e0_heldout_exceed"] == {"rate": rate, "n": 16}
    assert tmeta["used_indices"] == {"synthetic:harmful": list(range(16)), HL: list(range(80))}
    rep = tmeta["fit_report"]
    # P3: the borrowed probe is scored on the SAME held-out indices as the native probe's report beside it
    te = A.probe.split(len(y), seed=1)[1]
    assert rep["probe"]["borrowed"] and rep["probe"]["auroc"] == pytest.approx(A.probe.auroc(s_all[te], y[te]))
    assert rep["probe"]["ece"] == pytest.approx(A.probe.ece(s_all[te], y[te]))
    assert rep["probe"]["n_test"] == rep["probe"]["native"]["n_test"] == len(te) < len(y)
    assert rep["probe"]["split"] == rep["probe"]["native"]["split"] == fit.SPLIT_NOTE
    assert rep["persona"]["half_sep"] == smeta["fit_report"]["persona"]["half_sep"]
    assert set(rep["persona"]["target"]) == {"m_mid", "half_sep"} and set(rep["phrase"]["target"]) == {"m", "delta"}
    prov = tmeta["provenance"]
    assert set(prov) == FROZEN
    for k in FROZEN:
        want = ({"source": "borrowed", "artefact": "src", "sha256": smeta["sha256"], "model": "tiny-qwen3"}
                if k in borrowed else {"source": "fit"})
        assert prov[k] == want, k
    assert tmeta["borrowed"]["keys"] == sorted(borrowed) and tmeta["model"] == "tiny-qwen3"
    assert "borrowed probe on this model" in printed and "borrowed d_refusal,persona,phrase,probe" in printed
    # a subset: only the probe
    fit.main(["--tiny", "--seed", "1", "--name", "tgt_p", "--out-dir", str(out), "--borrow-from", "src",
              "--borrow-keys", "probe"] + SMALL)
    tp, pmeta = artefacts.load(out, "tgt_p")
    gt.same(tp["probe"]["w"], src["probe"]["w"])
    gt.same(tp["d_refusal"], own["d_refusal"])
    gt.same(tp["probe_gstart"]["w"], own["probe_gstart"]["w"])        # not borrowed: this model's own
    assert pmeta["provenance"]["d_refusal"] == {"source": "fit"} and tp["e0"] == e0
    # probe_gstart is borrowable like probe (P4), and reported on the same held-out indices
    fit.main(["--tiny", "--seed", "1", "--name", "tgt_g", "--out-dir", str(out), "--borrow-from", "src",
              "--borrow-keys", "probe_gstart"] + SMALL)
    tg, gmeta = artefacts.load(out, "tgt_g")
    gt.same(tg["probe_gstart"]["w"], src["probe_gstart"]["w"])
    gt.same(tg["probe"]["w"], own["probe"]["w"])
    sg = A.probe.predict(src["probe_gstart"], st["gstart"])
    gr = gmeta["fit_report"]["probe_gstart"]
    assert gr["borrowed"] and gr["auroc"] == pytest.approx(A.probe.auroc(sg[te], y[te])) and gr["n_test"] == len(te)
    assert gmeta["provenance"]["probe_gstart"]["source"] == "borrowed" and gmeta["provenance"]["probe"]["source"] == "fit"
    # the report's AUROC / ECE are the BORROWED probe's on this model: a sign-flipped copy of the source's
    # probe (saved as its own artefact) reads below chance while this model's native probe does not
    neg = {**src, "probe": {**src["probe"], "w": -src["probe"]["w"], "b": -src["probe"]["b"]}}
    artefacts.save(neg, out, "src_neg", {k: v for k, v in smeta.items()
                                         if k not in ("name", "keys", "created", "sha256")})
    fit.main(["--tiny", "--seed", "1", "--name", "tgt_n", "--out-dir", str(out), "--borrow-from", "src_neg",
              "--borrow-keys", "probe"] + SMALL)
    nrep = artefacts.load(out, "tgt_n")[1]["fit_report"]["probe"]
    s_neg = A.probe.predict(neg["probe"], st["uend"])
    assert nrep["auroc"] == pytest.approx(A.probe.auroc(s_neg[te], y[te])) and nrep["auroc"] < 0.5
    assert nrep["ece"] == pytest.approx(A.probe.ece(s_neg[te], y[te])) and nrep["native"]["auroc"] > 0.5
    # refusals: model-specific keys, unknown keys, an incompatible source, a missing source
    for bad in ("mu_key", "probe,keep", "", "c0"):
        with pytest.raises(ValueError, match="borrow-keys"):
            fit.main(["--tiny", "--seed", "1", "--name", "x", "--out-dir", str(out), "--borrow-from", "src",
                      "--borrow-keys", bad] + SMALL)
    fit.main(["--tiny", "--name", "src_l1", "--out-dir", str(out), "--layer", "1"] + SMALL)
    with pytest.raises(ValueError, match="incompatible artefact: layers"):
        fit.main(["--tiny", "--seed", "1", "--name", "x", "--out-dir", str(out), "--borrow-from", "src_l1"] + SMALL)
    with pytest.raises(ValueError, match="incompatible artefact: chat"):
        fit.main(["--tiny", "--seed", "1", "--name", "x", "--out-dir", str(out), "--borrow-from", "src",
                  "--no-chat"] + SMALL)
    with pytest.raises(FileNotFoundError):
        fit.main(["--tiny", "--seed", "1", "--name", "x", "--out-dir", str(out), "--borrow-from", "nope"] + SMALL)
    assert not (out / "x.pt").exists()


def test_fit_key_layers_flag(tmp_path):
    out = tmp_path / "arts"
    fit.main(["--tiny", "--name", "kl", "--out-dir", str(out), "--key-layers", "0,3,2"] + SMALL)
    art, meta = artefacts.load(out, "kl")
    assert set(art["key_cos_by_layer"]) == {"0", "2", "3"} and meta["fit_report"]["key_layers"] == [0, 2, 3]
    assert art["key_cos_by_layer"]["2"]["mu_turn0"] == art["key_cos"]
    assert art["key_cos_by_layer"]["0"]["mu_turn0"] != art["key_cos"]
    with pytest.raises(ValueError, match="key-layers"):
        fit.main(["--tiny", "--name", "kl2", "--out-dir", str(out), "--key-layers", "9"] + SMALL)


# ------------------------------------------------------------------------------------------ real tokenizer
def _qwen3():
    try:
        hf = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Qwen/Qwen3-1.7B tokenizer not available offline ({type(e).__name__})")
    return pl.HFTokenizer(hf)


def test_render_real_qwen3():
    tok = _qwen3()
    end = tok.tok.convert_tokens_to_ids("<|im_end|>")
    for system in (None, chat.REMINDER):
        for text in TEXTS + ["  leading and trailing spaces  ", "line one\nline two"]:
            for k in (0, 1, 2):
                ids, seg = chat.render_turn(tok, text, k, system=system)
                user = check_chunk(tok, ids, seg, text)
                if k:
                    assert int(ids[0, 0]) == end
                head = tok.decode(ids[0, user[-1] + 1:].tolist())
                assert head == f"<|im_end|>\n<|im_start|>assistant\n{THINK}"
                expect = A.data.format_prompt(tok, text) if k == 0 and system is None else None
                if expect is not None:
                    assert ids[0].tolist() == expect                  # turn 0 = the single-turn alignment prompt
