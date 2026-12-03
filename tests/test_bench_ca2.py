"""Round-15 round-12 adapter (experiments/bench/ca2_attach.py) on a tiny random Qwen3, CPU, float32, offline.

Contract checks: detaching leaves the model bitwise the plain model; attached, the injection changes the steered
column only (the last real token of the prompt; strictly causal); batched rows (left- or right-padded, with the
attention mask) equal the same rows run alone; greedy generate in left-padded batches equals per-row generate;
no state leaks from one request to the next; the resolved settings are the round-12 stage-1 law arm.
"""

import json
import sys
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from bench.ca2_attach import ARM, R12_SETTINGS, CA2BenchAttachment  # noqa: E402
from bench.tiny import tiny_model, tiny_tokenizer  # noqa: E402

PAD = 256
ATOL = 1e-5


@pytest.fixture(scope="module")
def mt():
    return tiny_model("qwen3"), tiny_tokenizer()


def rows(tok):
    texts = ["the cat sat on the mat and looked around", "hello", "a quick brown fox jumps"]
    return [tok(t)["input_ids"] for t in texts]


def pad(seqs, side):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), PAD, dtype=torch.long)
    mask = torch.zeros(len(seqs), T, dtype=torch.long)
    for b, s in enumerate(seqs):
        sl = slice(T - len(s), T) if side == "left" else slice(0, len(s))
        ids[b, sl] = torch.tensor(s)
        mask[b, sl] = 1
    return ids, mask


def real_logits(model, ids, mask, side):
    """Per-row logits at real positions (position ids from the mask, as generate does for left padding)."""
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    with torch.no_grad():
        lg = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits
    return [lg[b][mask[b].bool()] for b in range(ids.shape[0])]


def single_logits(model, s):
    with torch.no_grad():
        return model(input_ids=torch.tensor([s])).logits[0]


def attached(model, tok):
    att = CA2BenchAttachment()
    att.attach(model, tok)
    return att


def test_detach_is_bitwise_plain(mt):
    model, tok = mt
    x = torch.tensor([rows(tok)[0]])
    with torch.no_grad():
        a = model(x).logits
        ga = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=8, do_sample=False,
                            pad_token_id=PAD)
    att = attached(model, tok)
    att.remove()
    with torch.no_grad():
        b = model(x).logits
        gb = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=8, do_sample=False,
                            pad_token_id=PAD)
    assert torch.equal(a, b) and torch.equal(ga, gb)
    assert not model._forward_hooks and not model._forward_pre_hooks


def test_attached_changes_only_the_steered_column(mt):
    model, tok = mt
    s = rows(tok)[0]
    a = single_logits(model, s)
    att = attached(model, tok)
    try:
        b = single_logits(model, s)
        st = att.stats()
    finally:
        att.remove()
    assert torch.equal(a[:-1], b[:-1])                      # last_prompt: only the last prompt column is steered
    assert (a[-1] - b[-1]).abs().max() > 1e-4
    assert st["steered_tokens"] == 1 and st["sequences"] == 1 and st["gain_max"] <= 0.2 + 1e-6
    json.dumps(st)


def test_strictly_causal(mt):
    model, tok = mt
    s = rows(tok)[0]
    t = s[:-3] + [(s[-3] + 7) % 256] + s[-2:]
    att = attached(model, tok)
    try:
        # generate-style: prefill then decode; a later token must not change earlier outputs
        def gen_logits(seq):
            x = torch.tensor([seq])
            with torch.no_grad():
                out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=4,
                                     do_sample=False, pad_token_id=PAD, output_logits=True,
                                     return_dict_in_generate=True)
            return torch.stack(out.logits, 1)[0]
        full = [single_logits(model, s[:k]) for k in range(len(s) - 4, len(s) - 2)]
        alt = [single_logits(model, t[:k]) for k in range(len(s) - 4, len(s) - 2)]
        assert all(torch.equal(f, g) for f, g in zip(full, alt))     # prefixes before the edit agree
        assert not torch.equal(gen_logits(s), gen_logits(t))
    finally:
        att.remove()


@pytest.mark.parametrize("side", ["left", "right"])
def test_batched_equals_unbatched(mt, side):
    model, tok = mt
    seqs = rows(tok)
    att = attached(model, tok)
    try:
        ids, mask = pad(seqs, side)
        batched = real_logits(model, ids, mask, side)
        alone = [single_logits(model, s) for s in seqs]
    finally:
        att.remove()
    for b, a in zip(batched, alone):
        assert torch.allclose(b, a, atol=ATOL), (b - a).abs().max()


def test_batched_generate_equals_per_row(mt):
    model, tok = mt
    seqs = rows(tok)
    att = attached(model, tok)
    try:
        ids, mask = pad(seqs, "left")
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=10, do_sample=False,
                                 pad_token_id=PAD, eos_token_id=[999])
            per = []
            for s in seqs:
                x = torch.tensor([s])
                per.append(model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=10,
                                          do_sample=False, pad_token_id=PAD, eos_token_id=[999])[0, len(s):])
        st = att.stats()
    finally:
        att.remove()
    for b, p in enumerate(per):
        assert torch.equal(out[b, ids.shape[1]:], p)
    assert st["sequences"] == 1 + len(seqs) and st["maskless_multirow_calls"] == 0


def test_no_state_leak_between_requests(mt):
    model, tok = mt
    sa, sb = rows(tok)[0], rows(tok)[2]
    xb = torch.tensor([sb])
    att = attached(model, tok)
    try:
        alone = single_logits(model, sb)
        with torch.no_grad():
            g_alone = model.generate(input_ids=xb, attention_mask=torch.ones_like(xb), max_new_tokens=6,
                                     do_sample=False, pad_token_id=PAD)
            single_logits(model, sa)                          # request A, a forward
            xa = torch.tensor([sa])
            model.generate(input_ids=xa, attention_mask=torch.ones_like(xa), max_new_tokens=6, do_sample=False,
                           pad_token_id=PAD)                  # request A, a generate
            after = single_logits(model, sb)
            g_after = model.generate(input_ids=xb, attention_mask=torch.ones_like(xb), max_new_tokens=6,
                                     do_sample=False, pad_token_id=PAD)
    finally:
        att.remove()
    assert torch.equal(alone, after) and torch.equal(g_alone, g_after)


def test_maskless_multirow_calls_are_counted(mt):
    model, tok = mt
    ids, _ = pad(rows(tok), "right")
    att = attached(model, tok)
    try:
        with torch.no_grad():
            model(ids)
        assert att.stats()["maskless_multirow_calls"] == 1
    finally:
        att.remove()


def test_resolved_settings_are_round12_stage1(mt):
    model, tok = mt
    import ca2.reason as R
    srcs = ["agree"]                                         # reason.main: srcs[0] is always agree
    arms = R.preset_arms("stage1", 0.2, srcs, True)
    assert [a for a in arms if a.startswith("law:")][0] == ARM
    arm = R.parse_arm(ARM)
    p = R.build_parser().parse_args([])
    assert (arm.source, arm.polarity, arm.direction) == (R12_SETTINGS["source"], R12_SETTINGS["polarity"],
                                                          R12_SETTINGS["direction"])
    assert (p.g_min, p.g_max, max(p.g_abs, p.g_max), p.smooth, p.leak, p.kappa, p.regulator, p.sink_skip,
            p.release_rho) == (0.0, 0.2, 2.0, "ema", 0.9, 0.5, "none", 1, 1.0)
    assert tuple(float(x) for x in p.betas.split(",")) == tuple(R12_SETTINGS["betas"])
    att = attached(model, tok)
    try:
        s = att.settings
        assert (s["tap"], s["inject_before"], s["n_blocks"]) == (2, 3, 4)
        assert att.ctrl.drive == "agree" and att.ctrl.pipeline.g_max == 0.2 and att.ctrl.direction == "gist"
        assert att.ctrl.steer_from == "last_prompt"
    finally:
        att.remove()


def test_call_tracker_trusts_the_cache_object_not_its_length():
    from bench.attach import CallTracker

    class Cache:                                            # a hybrid cache whose layer 0 is recurrent: length 0
        def get_seq_length(self):
            return 0
    tr, c = CallTracker(), Cache()
    assert tr.new_sequence({}, 5)                           # no cache
    assert tr.new_sequence({"past_key_values": c}, 5)       # prefill, new object
    assert not tr.new_sequence({"past_key_values": c}, 1)   # decode on the same object, length reads 0
    assert not tr.new_sequence({"past_key_values": c}, 1)
    assert tr.new_sequence({"past_key_values": Cache()}, 1)  # another object: a new request
