"""Replay an augur/LLMServingSim JSONL trace against a real `vllm serve`.

Prompts are sent as the same token ids augur would use (augur.trace.workload builds
them), with exact output lengths (`min_tokens = max_tokens`, `ignore_eos`; a call with structured outputs ends at its
grammar's stop token, or at max_tokens) and
request ids `augur.<call_id>.`, so a real run lines up with an augur run call
for call (start the server with `--scheduler-cls augur.verify.hooks.Logging...`
and AUGUR_STEP_LOG set to also get its step log). Flat requests are sent at
their arrival times; a session's next call is sent when the previous one
finishes plus its recorded tool wait.

Writes per-call results in augur's CSV format, plus the generated token ids
(JSONL), which differ from the trace's recorded outputs: the model generates
its own tokens.

    python -m augur.verify.client --url http://localhost:8000 --model Qwen/Qwen3-1.7B \\
        --workload trace.jsonl --output out/real.csv
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import time

import aiohttp

from augur.trace.metrics import CallRecord, Recorder, ensure_parent_dir
from augur.trace.workload import Call, Session, Workload


class Client:
    def __init__(self, url: str, model: str, workload: Workload, tokens_out: str | None,
                 max_concurrency: int | None = None, request_timeout_s: float | None = None,
                 prefill_url: str | None = None):
        self.prefill_url = prefill_url and prefill_url.rstrip("/") + "/v1/completions"
        self._slots = asyncio.Semaphore(max_concurrency) if max_concurrency else None
        self.request_timeout_ns = int(request_timeout_s * 1e9) if request_timeout_s else None
        self.url = url.rstrip("/") + "/v1/completions"
        self.model = model
        self.workload = workload
        self.recorder = Recorder()
        self.failed: list[tuple[str, str]] = []
        self._ids = 0
        self._t0 = 0
        self._tok_f = open(tokens_out, "w") if tokens_out else None
        self.on_first_token = None  # optional callback(call), e.g. a router that counts calls still in prefill

    def _now(self) -> int:
        return time.monotonic_ns() - self._t0

    async def _send(self, http: aiohttp.ClientSession, call: Call) -> bool:
        """Send the call once it has a slot, and record it. False if the client gave up on it."""
        async with self._slots or contextlib.nullcontext():
            await self._send_now(http, call)
        return not (self.recorder.cancelled and self.recorder.cancelled[-1].call_id == call.call_id)

    async def _send_now(self, http: aiohttp.ClientSession, call: Call) -> None:
        rec = CallRecord(num_id=self._ids, call_id=call.call_id, instance_id=0, model=self.model,
                         input_toks=len(call.prompt_ids), output_toks=call.output_toks,
                         arrival_ns=self._now(), session_id=call.session_id, index=call.index)
        self._ids += 1
        body = {"model": self.model, "prompt": call.prompt_ids, "max_tokens": call.output_toks,
                "min_tokens": call.output_toks, "ignore_eos": True, "temperature": 0.0,
                "stream": True, "return_token_ids": True}
        # in a header: the vLLM Router gives no cache credit to a body with a field it does not know, such as request_id
        headers = {"X-Request-Id": f"augur.{call.call_id}."}
        if call.structured is not None:  # the call ends at its grammar's stop token, or at max_tokens
            body.update(min_tokens=0, ignore_eos=False, structured_outputs=call.structured)
        if call.priority:  # a server on the fcfs policy refuses any priority, so only send one that was set
            body["priority"] = call.priority
        if self.prefill_url:
            try:
                body["kv_transfer_params"] = await self._prefill(http, call, body)
            except (aiohttp.ClientError, TimeoutError, ConnectionError, RuntimeError) as e:
                self.failed.append((call.call_id, f"prefill: {type(e).__name__}: {e}"))
                return
            rec.prefill_done_ns = self._now()
            headers["X-Request-Id"] = f"augur.{call.call_id}@d."
        generated: list[int] = []
        limits = [x for x in (call.cancel_after_ns, self.request_timeout_ns) if x is not None]
        patience = asyncio.timeout(min(limits) / 1e9 if limits else None)
        try:
            async with patience:  # leaving the block closes the connection, on which the server aborts the request
                async with http.post(self.url, json=body, headers=headers) as resp:
                    if resp.status != 200:
                        self.failed.append((call.call_id, f"HTTP {resp.status}: {(await resp.text())[:200]}"))
                        return
                    async for raw in resp.content:
                        line = raw.decode().strip()
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        chunk = json.loads(line[6:])
                        for choice in chunk.get("choices", []):
                            ids = choice.get("token_ids") or []
                            n = len(ids) if ids else (1 if choice.get("text") else 0)
                            if n:
                                if not rec.token_times and self.on_first_token:
                                    self.on_first_token(call)
                                rec.token_times.extend([self._now()] * n)
                                generated.extend(ids)
        except (aiohttp.ClientError, TimeoutError, ConnectionError) as e:
            if not patience.expired():
                self.failed.append((call.call_id, f"{type(e).__name__}: {e}"))
                return
            rec.end_ns, rec.cancelled = self._now(), True
            self.recorder.cancelled.append(rec)
            self._write_tokens(call, generated)
            return
        rec.end_ns = self._now()
        if len(rec.token_times) != call.output_toks and not (call.structured and 0 < len(rec.token_times) < call.output_toks):
            self.failed.append((call.call_id, f"{len(rec.token_times)} of {call.output_toks} tokens"))
            return
        self.recorder.done.append(rec)
        self._write_tokens(call, generated)

    async def _prefill(self, http: aiohttp.ClientSession, call: Call, body: dict) -> dict:
        """Prefill/decode: one token from the prefill server, as vLLM's proxy asks for it; returns what the decode server
        needs to pull the KV. Called by: _send_now."""
        ask = {**body, "stream": False, "max_tokens": 1, "min_tokens": 1,
               "kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False, "remote_engine_id": None,
                                      "remote_block_ids": None, "remote_host": None, "remote_port": None}}
        async with http.post(self.prefill_url, json=ask, headers={"X-Request-Id": f"augur.{call.call_id}@p."}) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:200]}")
            params = (await resp.json()).get("kv_transfer_params")
        if not params:
            raise RuntimeError("the prefill server returned no kv_transfer_params (is it a kv_producer?)")
        return params

    def _write_tokens(self, call: Call, generated: list[int]) -> None:
        if self._tok_f:
            self._tok_f.write(json.dumps({"call_id": call.call_id, "output_tok_ids": generated}) + "\n")

    async def _session(self, http, s: Session) -> None:
        while s.next_index < len(s.sub_requests):
            call = self.workload.next_call(s, self._now())
            if not await self._send(http, call):
                return  # its user is gone
            if s.next_index < len(s.sub_requests) and call.tool_wait_ns:
                await asyncio.sleep(call.tool_wait_ns / 1e9)

    async def run(self) -> Recorder:
        timeout = aiohttp.ClientTimeout(total=None)
        # No connection cap: aiohttp's default of 100 would queue calls in the client.
        # vLLM closes a connection idle for 5 s; drop ours well before, or a call sent at that instant is lost
        async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=2)) as http:
            self._t0 = time.monotonic_ns()
            tasks = []
            for e in self.workload.entries():
                wait = e.arrival_ns - self._now()
                if wait > 0:
                    await asyncio.sleep(wait / 1e9)
                tasks.append(asyncio.create_task(
                    self._session(http, e) if isinstance(e, Session) else self._send(http, e)))
            await asyncio.gather(*tasks)
        if self._tok_f:
            self._tok_f.close()
        return self.recorder


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="augur.verify.client")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--workload", required=True)
    p.add_argument("--num-entries", type=int, default=None)
    p.add_argument("--output", required=True, help="per-call CSV (augur / fork format)")
    p.add_argument("--tokens-out", default=None, help="generated token ids per call (JSONL)")
    p.add_argument("--filler-vocab", type=int, default=150000,
                   help="unrecorded prompt tokens get in-vocabulary ids below this (default suits Qwen3)")
    p.add_argument("--max-concurrency", type=int, default=None, help="as augur's: calls sent and unanswered at most")
    p.add_argument("--request-timeout-s", type=float, default=None,
                   help="as augur's: close the connection of a call unanswered for this long (a call's own "
                        "cancel_after_ns counts too)")
    p.add_argument("--prefill-url", default=None, help="prefill/decode: the prefill server; --url is then the decode server's")
    a = p.parse_args(argv)
    ensure_parent_dir(a.output)
    ensure_parent_dir(a.tokens_out)
    client = Client(a.url, a.model, Workload(a.workload, max_entries=a.num_entries, filler_vocab=a.filler_vocab),
                    a.tokens_out, a.max_concurrency, a.request_timeout_s, a.prefill_url)
    rec = asyncio.run(client.run())
    rec.write_csv(a.output)
    summary = rec.summary()
    summary["failed"] = len(client.failed)
    summary["clock_start_ns"] = client._t0  # the CSV's time zero on the step log's clock
    print(json.dumps(summary, indent=2, default=float))
    for cid, why in client.failed[:5]:
        print("failed:", cid, why, file=sys.stderr)
    return 1 if client.failed else 0


if __name__ == "__main__":
    sys.exit(main())
