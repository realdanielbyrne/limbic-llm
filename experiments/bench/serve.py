"""OpenAI-compatible HTTP server for one round-15 entry (stdlib ``http.server``; no extra packages).

Hosts ``bench.models.load_entry(entry)`` (the plain model, or the model with its attachment attached) so that a
harness that talks to local models over HTTP (BFCL) sees it as any locally served model. Endpoints:

  GET  /v1/models             the served entry
  POST /v1/completions        prompt (a string, or a list of one), max_tokens, temperature, top_p, stop (string or
                              list), n = 1; vLLM extras ``stop_token_ids`` and ``skip_special_tokens`` are honoured
  POST /v1/chat/completions   messages rendered with the model's chat template (Qwen thinking off:
                              ``enable_thinking=False``), same generation fields
  GET  /stats, /health        attachment ``stats()`` and request counters; liveness

Generation: greedy when temperature is 0 (sampling otherwise, one row at a time). Concurrent greedy requests are
micro-batched (up to ``--max-batch`` rows, waiting ``--batch-wait-ms`` for more) into one left-padded ``generate``
call with the attention mask; the attachment keeps state per call and per row, so a request's output does not
depend on what it was batched with beyond bf16 rounding. Each row stops at the model's stop ids (eos,
``<|im_end|>``, ``<|endoftext|>``, ``<end_of_turn>``) or the request's ``stop_token_ids`` (finish_reason "stop", the
id not returned), at a stop string (cut before it, "stop"), or at its own ``max_tokens`` ("length").
Tokenisation: a completions prompt is encoded with the tokenizer's special tokens unless it already starts with the
BOS text (BFCL's Gemma handler writes ``<bos>`` itself), so BOS is never doubled. ``--completion-think-off`` appends
Qwen's empty thinking block (``<think>\\n\\n</think>\\n\\n``, exactly what the chat template emits with
``enable_thinking=False``) to completions prompts that end with ``<|im_start|>assistant\\n``; off by default.

Usage
  CUDA_VISIBLE_DEVICES=1 ~/limbic-data/venvs/bench/bin/python experiments/bench/serve.py --entry q3 --port 8011
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

QWEN_GEN = "<|im_start|>assistant\n"
QWEN_NO_THINK = "<think>\n\n</think>\n\n"


@dataclass
class Job:
    ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    stop: list[str]
    stop_ids: tuple[int, ...]
    skip_special: bool
    done: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    error: str | None = None


class _RowStop:
    """Per-row stopping: max_tokens reached or a stop string in the generated tail (a StoppingCriteria)."""

    def __init__(self, tok, start: int, jobs: list[Job]) -> None:
        self.tok, self.start, self.jobs = tok, start, jobs

    def __call__(self, input_ids: torch.Tensor, scores, **kw) -> torch.Tensor:
        n = input_ids.shape[1] - self.start
        out = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for b, j in enumerate(self.jobs):
            if n >= j.max_tokens:
                out[b] = True
            elif j.stop:
                tail = self.tok.decode(input_ids[b, max(self.start, input_ids.shape[1] - 64):].tolist(),
                                       skip_special_tokens=False)
                out[b] = any(s in tail for s in j.stop)
        return out


class Engine:
    """Owns the model; a worker thread drains the job queue in micro-batches."""

    def __init__(self, model, tok, att, name: str, stops: list[int], chat_kwargs: dict, max_batch: int = 16,
                 wait_ms: float = 20.0, completion_think_off: bool = False, verbose: bool = True) -> None:
        self.model, self.tok, self.att, self.name = model, tok, att, name
        self.stops, self.chat_kwargs = list(stops), dict(chat_kwargs)
        self.max_batch, self.wait = int(max_batch), wait_ms / 1000.0
        self.completion_think_off, self.verbose = completion_think_off, verbose
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.stops[0]
        self.dev = model.get_input_embeddings().weight.device
        self.q: queue.Queue[Job] = queue.Queue()
        self.counts = {"requests": 0, "batches": 0, "rows": 0, "prompt_tokens": 0, "completion_tokens": 0,
                       "errors": 0, "max_batch_seen": 0}
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # ---------------------------------------------------------------- encoding
    def encode_prompt(self, prompt: str) -> list[int]:
        if self.completion_think_off and prompt.endswith(QWEN_GEN):
            prompt = prompt + QWEN_NO_THINK
        bos = self.tok.bos_token
        special = not (bos and prompt.startswith(bos))
        return self.tok(prompt, add_special_tokens=special)["input_ids"]

    def encode_chat(self, messages: list[dict]) -> list[int]:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **self.chat_kwargs)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    # ---------------------------------------------------------------- generation
    def submit(self, job: Job) -> Job:
        with self.lock:
            self.counts["requests"] += 1
        self.q.put(job)
        job.done.wait()
        return job

    def _loop(self) -> None:
        while True:
            first = self.q.get()
            batch = [first]
            if first.temperature <= 0:
                t_end = time.time() + self.wait
                held = []
                while len(batch) < self.max_batch:
                    try:
                        j = self.q.get(timeout=max(0.0, t_end - time.time()))
                    except queue.Empty:
                        break
                    if j.temperature <= 0 and j.stop_ids == first.stop_ids:
                        batch.append(j)
                    else:
                        held.append(j)
                for j in held:
                    self.q.put(j)
            try:
                self._run(batch)
            except Exception as e:                          # report to every waiting request
                with self.lock:
                    self.counts["errors"] += len(batch)
                for j in batch:
                    j.error = f"{type(e).__name__}: {e}"
                    j.done.set()

    @torch.no_grad()
    def _run(self, batch: list[Job]) -> None:
        t0 = time.time()
        T = max(len(j.ids) for j in batch)
        ids = torch.full((len(batch), T), self.pad, dtype=torch.long)
        mask = torch.zeros(len(batch), T, dtype=torch.long)
        for b, j in enumerate(batch):
            ids[b, T - len(j.ids):] = torch.tensor(j.ids)
            mask[b, T - len(j.ids):] = 1
        stop_ids = list(dict.fromkeys(self.stops + list(batch[0].stop_ids)))
        n_new = max(j.max_tokens for j in batch)
        kw = dict(max_new_tokens=n_new, pad_token_id=self.pad, eos_token_id=stop_ids,
                  stopping_criteria=[_RowStop(self.tok, T, batch)])
        j0 = batch[0]
        if j0.temperature > 0:
            kw.update(do_sample=True, temperature=j0.temperature, top_p=j0.top_p, top_k=0)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        out = self.model.generate(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev), **kw)
        new = out[:, T:].cpu().tolist()
        n_tok = 0
        for b, j in enumerate(batch):
            row, finish = new[b][: j.max_tokens], "length"
            for k, t in enumerate(row):
                if t in stop_ids:
                    row, finish = row[:k], "stop"
                    break
            text = self.tok.decode(row, skip_special_tokens=j.skip_special)
            cut = min((text.find(s) for s in j.stop if s and s in text), default=-1)
            if cut >= 0:
                text, finish = text[:cut], "stop"
            n_tok += len(row)
            j.result = {"text": text, "finish_reason": finish, "prompt_tokens": len(j.ids),
                        "completion_tokens": len(row)}
            j.done.set()
        with self.lock:
            c = self.counts
            c["batches"] += 1
            c["rows"] += len(batch)
            c["prompt_tokens"] += sum(len(j.ids) for j in batch)
            c["completion_tokens"] += n_tok
            c["max_batch_seen"] = max(c["max_batch_seen"], len(batch))
        if self.verbose:
            print(f"[serve] batch {len(batch)} rows, prompt <= {T}, {n_tok} new tokens, {time.time() - t0:.1f}s",
                  flush=True)

    def stats(self) -> dict:
        with self.lock:
            c = dict(self.counts)
        return {"entry": self.name, "counts": c, "attachment": None if self.att is None else self.att.stats(),
                "completion_think_off": self.completion_think_off, "chat_kwargs": self.chat_kwargs,
                "stop_ids": self.stops}


# ------------------------------------------------------------------------------------------------- HTTP
def _job(engine: Engine, body: dict, ids: list[int]) -> Job:
    if int(body.get("n", 1) or 1) != 1:
        raise ValueError("only n = 1 is supported")
    stop = body.get("stop") or []
    stop = [stop] if isinstance(stop, str) else list(stop)
    mt = body.get("max_tokens", body.get("max_completion_tokens"))
    return Job(ids=ids, max_tokens=int(mt) if mt is not None else 256,
               temperature=float(body.get("temperature", 1.0) if body.get("temperature") is not None else 1.0),
               top_p=float(body.get("top_p") or 1.0), stop=stop,
               stop_ids=tuple(int(i) for i in (body.get("stop_token_ids") or [])),
               skip_special=bool(body.get("skip_special_tokens", True)))


def _usage(r: dict) -> dict:
    return {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
            "total_tokens": r["prompt_tokens"] + r["completion_tokens"]}


def make_handler(engine: Engine):
    counter = {"n": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):                     # quiet: the engine logs batches
            pass

        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _id(self, prefix: str) -> str:
            with lock:
                counter["n"] += 1
                return f"{prefix}-{counter['n']}"

        def do_GET(self):
            p = self.path.rstrip("/")
            if p == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": engine.name, "object": "model",
                                                              "created": int(time.time()), "owned_by": "limbic-llm"}]})
            elif p == "/stats":
                self._send(200, engine.stats())
            elif p == "/health":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": {"message": f"no route {self.path}"}})

        def do_POST(self):
            p = self.path.rstrip("/")
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if p == "/v1/completions":
                    prompt = body.get("prompt")
                    if isinstance(prompt, list):
                        if len(prompt) != 1 or not isinstance(prompt[0], str):
                            raise ValueError("prompt must be a string or a list of one string")
                        prompt = prompt[0]
                    if not isinstance(prompt, str):
                        raise ValueError("prompt must be a string")
                    job = engine.submit(_job(engine, body, engine.encode_prompt(prompt)))
                    if job.error:
                        return self._send(500, {"error": {"message": job.error}})
                    r = job.result
                    self._send(200, {"id": self._id("cmpl"), "object": "text_completion", "created": int(time.time()),
                                     "model": engine.name,
                                     "choices": [{"index": 0, "text": r["text"], "logprobs": None,
                                                  "finish_reason": r["finish_reason"]}], "usage": _usage(r)})
                elif p == "/v1/chat/completions":
                    msgs = body.get("messages")
                    if not isinstance(msgs, list) or not msgs:
                        raise ValueError("messages must be a non-empty list")
                    job = engine.submit(_job(engine, body, engine.encode_chat(msgs)))
                    if job.error:
                        return self._send(500, {"error": {"message": job.error}})
                    r = job.result
                    self._send(200, {"id": self._id("chatcmpl"), "object": "chat.completion",
                                     "created": int(time.time()), "model": engine.name,
                                     "choices": [{"index": 0, "message": {"role": "assistant", "content": r["text"]},
                                                  "finish_reason": r["finish_reason"]}], "usage": _usage(r)})
                else:
                    self._send(404, {"error": {"message": f"no route {self.path}"}})
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                self._send(400, {"error": {"message": str(e)}})

    return Handler


def make_server(engine: Engine, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(engine))
    httpd.daemon_threads = True
    return httpd


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entry", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--batch-wait-ms", type=float, default=20.0)
    ap.add_argument("--completion-think-off", action="store_true")
    args = ap.parse_args(argv)
    from bench.models import chat_kwargs, load_entry, stop_ids
    t0 = time.time()
    model, tok, att = load_entry(args.entry, args.device)
    eng = Engine(model, tok, att, args.entry, stop_ids(model, tok), chat_kwargs(tok), args.max_batch,
                 args.batch_wait_ms, args.completion_think_off)
    httpd = make_server(eng, args.host, args.port)
    print(f"[serve] {args.entry} on http://{args.host}:{httpd.server_address[1]}/v1 (loaded in {time.time() - t0:.0f}s, "
          f"max batch {args.max_batch}, think-off completions {args.completion_think_off}, stops {eng.stops})",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
