"""Round-15 OpenAI-compatible server (experiments/bench/serve.py) on a tiny random Qwen3, CPU, offline.

Endpoints return well-formed OpenAI responses; max_tokens, stop strings, stop ids and finish reasons behave as
the OpenAI / vLLM APIs do; concurrent greedy requests (micro-batched) give the same text as sequential ones, with
and without the round-12 attachment; the completions BOS rule and the thinking-off option.
"""

import json
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from bench.ca2_attach import CA2BenchAttachment  # noqa: E402
from bench.models import chat_kwargs, stop_ids  # noqa: E402
from bench.serve import QWEN_GEN, QWEN_NO_THINK, Engine, make_server  # noqa: E402
from bench.tiny import tiny_model, tiny_tokenizer  # noqa: E402


@pytest.fixture(scope="module", params=["plain", "r12"])
def server(request):
    model, tok = tiny_model("qwen3"), tiny_tokenizer()
    att = None
    if request.param == "r12":
        att = CA2BenchAttachment()
        att.attach(model, tok)
    eng = Engine(model, tok, att, "tiny", stop_ids(model, tok), chat_kwargs(tok), max_batch=4, wait_ms=50,
                 verbose=False)
    httpd = make_server(eng)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", eng
    httpd.shutdown()
    if att is not None:
        att.remove()


def call(base, path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def test_models_and_health(server):
    base, _ = server
    m = call(base, "/v1/models")
    assert m["object"] == "list" and m["data"][0]["id"] == "tiny" and m["data"][0]["object"] == "model"
    assert call(base, "/health")["status"] == "ok"


def test_completions_shape_and_length(server):
    base, _ = server
    r = call(base, "/v1/completions", {"model": "x", "prompt": "hello world", "max_tokens": 5, "temperature": 0})
    assert r["object"] == "text_completion" and len(r["choices"]) == 1
    ch = r["choices"][0]
    assert isinstance(ch["text"], str) and ch["finish_reason"] in ("stop", "length") and ch["index"] == 0
    u = r["usage"]
    assert u["completion_tokens"] <= 5 and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]
    if ch["finish_reason"] == "length":
        assert u["completion_tokens"] == 5


def test_stop_string_cuts_text(server):
    base, _ = server
    full = call(base, "/v1/completions", {"prompt": "abc", "max_tokens": 24, "temperature": 0})["choices"][0]
    if len(full["text"]) < 4:
        pytest.skip("tiny model produced too little text")
    stop = full["text"][2:4]
    r = call(base, "/v1/completions", {"prompt": "abc", "max_tokens": 24, "temperature": 0, "stop": [stop]})
    ch = r["choices"][0]
    assert ch["finish_reason"] == "stop" and stop not in ch["text"] and full["text"].startswith(ch["text"])


def test_chat_completions(server):
    base, _ = server
    r = call(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6,
                                             "temperature": 0})
    assert r["object"] == "chat.completion"
    msg = r["choices"][0]["message"]
    assert msg["role"] == "assistant" and isinstance(msg["content"], str)
    assert r["usage"]["completion_tokens"] <= 6


def test_bad_requests(server):
    base, _ = server
    for body in ({"prompt": "a", "n": 2}, {"prompt": 3}, {"messages": []}):
        path = "/v1/chat/completions" if "messages" in body else "/v1/completions"
        with pytest.raises(urllib.error.HTTPError) as e:
            call(base, path, body)
        assert e.value.code == 400


def test_concurrent_equals_sequential(server):
    base, eng = server
    prompts = ["one two three", "x", "the quick brown fox jumps over", "zz top"]
    body = lambda p: {"prompt": p, "max_tokens": 8, "temperature": 0}
    seq = [call(base, "/v1/completions", body(p))["choices"][0]["text"] for p in prompts]
    before = eng.stats()["counts"]["max_batch_seen"]
    with ThreadPoolExecutor(4) as ex:
        con = list(ex.map(lambda p: call(base, "/v1/completions", body(p))["choices"][0]["text"], prompts))
    assert con == seq
    st = call(base, "/stats")
    assert st["counts"]["max_batch_seen"] >= max(before, 2)
    if eng.att is not None:
        assert st["attachment"]["sequences"] > 0


def test_encoding_rules():
    tok = tiny_tokenizer()
    model = tiny_model("qwen3")
    eng = Engine(model, tok, None, "tiny", stop_ids(model, tok), chat_kwargs(tok), verbose=False,
                 completion_think_off=True)
    ids = eng.encode_prompt("<|im_start|>user\nhi<|im_end|>\n" + QWEN_GEN)
    assert tok.decode(ids).endswith(QWEN_GEN + QWEN_NO_THINK)
    chat = tok.decode(eng.encode_chat([{"role": "user", "content": "hi"}]))
    assert chat.endswith(QWEN_GEN + QWEN_NO_THINK)            # thinking off through the template
    assert stop_ids(model, tok)[:1] == [258] and 256 in stop_ids(model, tok)
