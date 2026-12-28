"""``--router sharing-aware``: each call goes to the engine where it adds the least waiting, counting KV that requests share once.

Not a vLLM Router policy: augur's own, to find out what a router gains from knowing that decodes reading the same KV
blocks run faster together (the profile's ``shared_kv``). It sees what a proxy in front of the engines sees: the prompts it
sent where, first tokens, ends of streams, and each engine's KV cache size. For a call of ``p`` prompt tokens and an engine
with ``n`` calls in flight, the waiting it adds, in ns:

* prefill: ``u`` = the tokens of the prompt the engine was not sent before (at least 1). They wait for the prefill already
  queued there, and delay the ``n`` calls there by their own time.
* decode: a step's time is a straight line in the calls, their distinct KV tokens and the KV tokens read again by another
  call (``fit_step``, from the GPU's profile). The new call pays the longer step for its whole output, those there for half
  of theirs. The output length is the mean of the calls finished so far.
* memory: distinct KV tokens above the engine's cache wait until that much is freed.

``decode="unshared"`` prices every KV token as distinct in the step, and is otherwise the same: what is left is load balancing.
``decode="off"`` leaves the step out.
"""

from __future__ import annotations

import hashlib
import heapq
from collections import Counter, OrderedDict, defaultdict
from typing import NamedTuple

import numpy as np

from augur.cost import SeqWork, StepShape
from augur.sim.router import TOKEN_WIDTH, PrefixTree, _Policy

CHUNK = 64  # tokens per hash: prompts are compared in pieces of this many
FIRST_OUTPUT = 128  # output tokens assumed until a call has finished


class StepLine(NamedTuple):
    """Step time in ns: base + per_call * calls + per_kv * distinct KV tokens + per_shared * KV tokens read again."""
    base: float
    per_call: float
    per_kv: float
    per_shared: float
    per_prefill: float  # per token of a prefill chunk

    def decode_ns(self, calls: int, distinct: float, shared: float) -> float:
        return self.base + self.per_call * calls + self.per_kv * distinct + self.per_shared * shared


def fit_step(cost, kv_tokens: int, max_calls: int = 64, chunk: int = 2048) -> StepLine:
    """The line through made-up decode batches that fit in ``kv_tokens`` of cache, priced by ``cost``; least squares on
    relative errors, no coefficient below zero. Called by: cli.main."""
    rows, times = [], []

    def add(n, kv, common):
        seqs = tuple(SeqWork(1, kv, True, shared_kv=common if i else 0) for i in range(n))
        rows.append((1, n, n * kv - (n - 1) * common, (n - 1) * common))
        times.append(cost.step_ns(StepShape(seqs)))
    calls = [n for n in (1, 2, 4, 8, 16, 32, 64) if n <= max_calls]
    for n in calls:
        for kv in (1024, 2048, 4096, 8192, 16384, 24576):
            for part in (0, 0.25, 0.5, 0.75, 0.95) if n > 1 else (0,):
                common = int(kv * part) // 16 * 16
                if n * kv - (n - 1) * common <= kv_tokens:
                    add(n, kv, common)
    x, y = np.array(rows, float), np.array(times, float)
    x, use = x / y[:, None], list(range(4))
    while True:  # drop coefficients that come out negative, one at a time
        c = np.linalg.lstsq(x[:, use], np.ones(len(y)), rcond=None)[0]
        if (c >= 0).all():
            break
        use.pop(int(c.argmin()))
    line = np.zeros(4)
    line[use] = c
    prefill = (cost.step_ns(StepShape((SeqWork(chunk, 0, False),))) - line[0]) / chunk
    return StepLine(*map(float, line), max(float(prefill), 1.0))


class _Engine:
    """What the router remembers of one engine. Called by: SharingAware."""

    __slots__ = ("sent", "reading", "kv", "prefill")

    def __init__(self) -> None:
        self.sent: OrderedDict[bytes, None] = OrderedDict()  # chunks sent there, least recently used first
        self.reading: Counter[bytes] = Counter()  # chunks of the calls in flight
        self.kv = 0  # their KV tokens, shared ones counted for each call
        self.prefill = 0  # tokens of theirs still to prefill

    @property
    def distinct(self) -> int:
        return len(self.reading) * CHUNK


def _leading(chunks: list[bytes], held) -> int:
    """How many of the first chunks are in ``held``. A chunk's hash covers all before it, and ``held`` never drops one
    before those that follow it, hence the bisection."""
    lo, hi = 0, len(chunks)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if chunks[mid - 1] in held:
            lo = mid
        else:
            hi = mid - 1
    return lo


class SharingAware(_Policy):
    needs = "engines"  # first tokens tell it which prefills are done, as for kv-aware

    def __init__(self, step_line: StepLine | None = None, kv_tokens: int = 0, max_tree_size: int = 1 << 25,
                 decode: str = "shared") -> None:
        super().__init__()
        if step_line is None or kv_tokens <= 0:
            raise ValueError("sharing-aware routing needs a step time line and the engines' KV cache size")
        if decode not in ("shared", "unshared", "off"):
            raise ValueError(f"decode must be shared, unshared or off, got {decode!r}")
        self.line, self.kv_tokens, self.decode = step_line, kv_tokens, decode
        self.max_chunks = max(1, max_tree_size // TOKEN_WIDTH // CHUNK)
        self.state: dict[int, _Engine] = defaultdict(_Engine)
        self._calls: dict[str, tuple[int, list[bytes], int, int]] = {}  # call id -> engine, chunks, tokens, output tokens
        self._prefill_of: dict[str, int] = {}  # call id -> its prefill tokens, until its first token
        self._finished = self._outputs = 0

    @property
    def mean_output(self) -> float:
        return self._outputs / self._finished if self._finished else FIRST_OUTPUT

    def release(self, call, at_ns: int = 0) -> None:
        super().release(call, at_ns)
        if call.call_id in self._calls:
            self._calls[call.call_id] = (*self._calls[call.call_id][:3], call.output_toks)

    def _apply_releases(self, now_ns: int) -> None:
        while self._releases and self._releases[0][0] <= now_ns:
            cid = heapq.heappop(self._releases)[2]
            if self._engine_of.pop(cid, None) is not None:
                self._ended(cid)

    def _ended(self, cid: str) -> None:
        """The call's response has ended: its KV is read by one call less. Called by: _apply_releases."""
        eid, chunks, tokens, outputs = self._calls.pop(cid)
        e = self.state[eid]
        self._count(eid, -1)
        e.kv -= tokens
        for c in chunks:
            e.reading[c] -= 1
            if not e.reading[c]:
                del e.reading[c]
        e.prefill -= self._prefill_of.pop(cid, 0)
        self._finished += 1
        self._outputs += outputs

    def first_token(self, call, at_ns: int) -> None:
        tokens = self._prefill_of.pop(call.call_id, 0)
        if tokens:
            self.state[self._calls[call.call_id][0]].prefill -= tokens

    def added_wait(self, e: _Engine, n: int, chunks: list[bytes], tokens: int) -> float:
        """ns of waiting a call with these prompt chunks adds on ``e`` with ``n`` calls in flight, its own included.
        Called by: choose."""
        line, out = self.line, self.mean_output
        uncached = max(tokens - _leading(chunks, e.sent) * CHUNK, 1)
        common = _leading(chunks, e.reading) * CHUNK
        wait = (e.prefill + uncached + n * uncached) * line.per_prefill
        distinct = e.distinct + tokens - common
        shared = e.kv + tokens - distinct
        new = line.decode_ns(n + 1, distinct, max(shared, 0))
        if self.decode != "off":
            old = line.decode_ns(n, e.distinct, max(e.kv - e.distinct, 0)) if n else 0.0
            step = new
            if self.decode == "unshared":
                old = line.decode_ns(n, e.kv, 0) if n else 0.0
                step = line.decode_ns(n + 1, e.kv + tokens, 0)
            wait += out * step + (n * out / 2 * (step - old) if n else 0.0)
        over = distinct - self.kv_tokens
        if over > 0 and n:  # a call holds its KV for its whole output, so the cache turns over once in that time
            wait += over / self.kv_tokens * out * new
        return wait

    def choose(self, call, engines, now_ns):
        chunks, tokens = _chunks(call.prompt_ids), len(call.prompt_ids)
        eid = min((self.added_wait(self.state[i], n, chunks, tokens), n, i)
                  for i, n in ((e.engine_id, self.in_flight[e.engine_id]) for e in engines))[2]
        e = self.state[eid]
        self._prefill_of[call.call_id] = uncached = max(tokens - _leading(chunks, e.sent) * CHUNK, 1)
        self._calls[call.call_id] = (eid, chunks, tokens, 0)
        e.prefill += uncached
        e.kv += tokens
        e.reading.update(chunks)
        for c in reversed(chunks):  # the first chunk ends up the most recent, so a prompt is dropped from its end
            e.sent[c] = None
            e.sent.move_to_end(c)
        while len(e.sent) > self.max_chunks:
            e.sent.popitem(last=False)
        return eid


def _chunks(prompt_ids) -> list[bytes]:
    """A hash for each full chunk of the prompt, each covering all tokens up to its end. Called by: choose."""
    key, h, out = PrefixTree.key(prompt_ids), hashlib.blake2b(digest_size=16), []
    for i in range(0, len(key) - CHUNK * 8 + 1, CHUNK * 8):
        h.update(key[i:i + CHUNK * 8])
        out.append(h.digest())
    return out
