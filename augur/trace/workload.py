"""Workload loader: JSONL traces in LLMServingSim's format.

Every line is either a flat request or an agentic session (it has
``sub_requests``); a file may mix them. Semantics follow the fork's router:

* A flat request arrives at ``arrival_time_ns``.
* A session's first call arrives at the session's ``arrival_time_ns``. Call
  ``i+1`` is released at call ``i``'s completion plus call ``i``'s
  ``tool_duration_ns`` (the wait *after* that call).
* ``priority`` (optional, default 0; lower runs first under ``--scheduling-policy priority``) goes to vLLM with
  the request; a session's calls each carry their own.
* ``input_toks`` / ``output_toks`` set the prompt and output lengths.
  ``input_tok_ids`` drive prefix caching only: the prompt's ids are the
  recorded ones, and any tokens past them are filled with ids unique to the
  request, so that tail never hits the cache (the fork leaves it unhashed).
  ``output_tok_ids`` are what the simulated model emits; past them, unique ids.  A call whose outputs
  are all recorded is ``recorded``: ngram speculation then verifies its drafts against them.
* ``structured_outputs`` (optional): a request's structured-output constraint as vLLM's StructuredOutputsParams takes
  it, e.g. ``{"json": {...schema...}}``, ``{"regex": ...}``, ``{"choice": [...]}`` or ``{"grammar": ...}``. The call
  then ends at the grammar's stop token as in vLLM, so ``output_toks`` is its ``max_tokens`` (a bound), and recorded
  outputs may be shorter than it.
* ``cancel_after_ns`` (optional): the client gives up on the call this long after sending it (it closed the page, or
  timed out). vLLM aborts the request as on a real disconnect; a session ends with the call it gave up on.

The file is streamed: sessions are read in arrival order, and a session's
calls are kept only until the session ends.
"""

from __future__ import annotations

import functools
import importlib.util
import itertools
import json
import os
import random
import re
import zlib
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

# Filler ids live far above any real vocabulary, each request in its own range.
_FILLER_BASE = 1 << 40
_FILLER_STRIDE = 1 << 24
_INT32_FILLER = 1 << 20  # the first filler id when ids must fit 32 bits: still above any vocabulary


@dataclass
class Call:
    call_id: str
    session_id: str | None
    index: int  # position in the session (0 for flat requests)
    arrival_ns: int  # set when released
    prompt_ids: list[int]
    output_toks: int
    output_ids: list[int]
    tool_wait_ns: int  # wait after this call before the session's next one
    after_step_start: bool = False  # replay only: reached the engine just after a step began
    priority: int = 0  # vLLM request priority (only --scheduling-policy priority looks at it)
    recorded: bool = False  # output_ids are all recorded ids (none is filler): speculation can verify against them
    arrival_time: float | None = None  # replay only: the logged Request.arrival_time (real vLLM stamps the wall clock)
    cancel_after_ns: int | None = None  # the client gives up this long after sending the call
    cancel_ns: int | None = None  # when it gives up, once sent (cancel_after_ns, --request-timeout-s)
    abort_ns: int | None = None  # replay only: when the logged engine aborted the call
    structured: dict | None = None  # vLLM StructuredOutputsParams kwargs (json | regex | choice | grammar | json_object | structural_tag)


@dataclass
class Session:
    session_id: str
    arrival_ns: int
    sub_requests: list[dict]
    next_index: int = 0
    shift: int = 0  # --replicate-sessions: added to every recorded token id of this copy (mod REPLICA_VOCAB)


@functools.cache
def _vllm_int32() -> bool:
    """Whether the installed vLLM keeps token ids in 32 bits (looks for its token buffer without importing vLLM)."""
    spec = importlib.util.find_spec("vllm")
    return any(os.path.exists(os.path.join(d, "v1", "token_buffer.py")) for d in (spec.submodule_search_locations or ())) \
        if spec else False


class _Filler:
    """Token ids for the parts of a prompt/output the trace did not record.

    Default: ids far above any vocabulary, each request in its own range
    (never equal to anything, so never a false prefix-cache hit). With
    ``vocab``: pseudo-random ids inside the vocabulary, seeded by the call id
    and part, which a real vLLM server accepts; augur and a real run then
    build identical prompts whatever order calls are released in."""

    def __init__(self, vocab: int | None = None, int32: bool = False) -> None:
        self._n = itertools.count()
        self.vocab = vocab
        self._next = _INT32_FILLER if int32 else None  # int32: ids handed out one after another instead of in wide ranges

    def _base(self, count: int) -> int:
        """The first of ``count`` ids no request has yet (32-bit ones start over after 2 billion tokens)."""
        if self._next is None:
            return _FILLER_BASE + next(self._n) * _FILLER_STRIDE
        if self._next + count >= 1 << 31:
            self._next = _INT32_FILLER
        base, self._next = self._next, self._next + count
        return base

    def lazy(self, count: int, key: str):
        """The ids ``ids(count, key)`` would return, as a sequence that holds only the part being read (an output is
        read in order as the call decodes, so a call in flight need not hold all of it). Called by: make_call."""
        if self.vocab:
            return _LazyRandom(zlib.crc32(key.encode()), self.vocab, count)
        base = self._base(count)
        return range(base, base + count)

    def ids(self, count: int, key: str = "") -> list[int]:
        if self.vocab:
            return _randranges(random.Random(zlib.crc32(key.encode())), 1000, self.vocab, count)
        base = self._base(count)
        return list(range(base, base + count))


class _Deferred:
    """A prompt ``head`` + ``count`` filler ids, drawn only when read. With --workers the main process only needs the
    length, and pickling ships the recipe: the worker that unpickles it draws the ids (the same, being seeded by key)."""

    __slots__ = ("head", "key", "count", "vocab", "_ids")

    def __init__(self, head: list[int], key: str, count: int, vocab: int) -> None:
        self.head, self.key, self.count, self.vocab, self._ids = head, key, count, vocab, None

    def ids(self) -> list[int]:
        if self._ids is None:
            ids = _randranges(random.Random(zlib.crc32(self.key.encode())), 1000, self.vocab, self.count)
            self._ids = self.head + ids if self.head else ids
        return self._ids

    def __len__(self) -> int:
        return len(self.head) + self.count

    def __getitem__(self, i):
        return self.ids()[i]

    def __iter__(self):
        return iter(self.ids())

    def __reduce__(self):
        return _draw, (self.head, self.key, self.count, self.vocab)


def _draw(head, key, count, vocab) -> list[int]:
    return _Deferred(head, key, count, vocab).ids()


def _randranges(rng: random.Random, lo: int, hi: int, count: int) -> list[int]:
    """``[rng.randrange(lo, hi) for _ in range(count)]``, the same ids, from 32-bit words drawn in bulk. randrange
    takes the top k bits of the generator's next 32-bit word (k = bit length of hi - lo) and draws again while that is
    out of range; getrandbits(32 * m) returns the next m words, the first in the lowest bits. ``rng`` ends further on
    than randrange would leave it (the last batch is not used up). Called by: _Filler.ids (long prompts: 15% of an SWE-bench run's event loop went to randrange)."""
    n = hi - lo
    k = n.bit_length()
    if count <= 0 or n <= 0 or k > 32:
        return [rng.randrange(lo, hi) for _ in range(count)]
    out = np.empty(0, dtype=np.int64)
    while len(out) < count:
        m = int((count - len(out)) * (1 << k) / n) + 64
        words = np.frombuffer(rng.getrandbits(32 * m).to_bytes(4 * m, "little"), dtype="<u4")
        r = (words >> np.uint32(32 - k)).astype(np.int64)
        out = np.concatenate([out, r[r < n]])
    return _interned(out[:count] + lo, hi)


class _LazyRandom:
    """``_randranges(Random(seed), 1000, hi, n)`` made a window at a time. The first k ids do not depend on n, so a
    window is the prefix up to its end, cut: more generation work than one go, but a decoding call holds
    ``_WINDOW`` ids instead of its whole output."""

    __slots__ = ("seed", "hi", "n", "lo", "win")
    _WINDOW = 128

    def __init__(self, seed: int, hi: int, n: int) -> None:
        self.seed, self.hi, self.n, self.lo, self.win = seed, hi, n, 0, []

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(self.n))]
        if i < 0:
            i += self.n
        if not 0 <= i < self.n:
            raise IndexError(i)
        if not self.lo <= i < self.lo + len(self.win):
            self.lo = i - i % self._WINDOW
            end = min(self.lo + self._WINDOW, self.n)
            self.win = _randranges(random.Random(self.seed), 1000, self.hi, end)[self.lo:]
        return self.win[i - self.lo]


_INTS: dict[int, np.ndarray] = {}


def _interned(ids: np.ndarray, hi: int) -> list[int]:
    """``ids.tolist()`` with each id the one shared int object for its value: a prompt or output id then costs the
    8-byte list slot instead of 40, and a request in flight holds several lists of them (the call, vLLM's Request)."""
    if hi > 1 << 20:
        return ids.tolist()
    table = _INTS.get(hi)
    if table is None:
        table = _INTS[hi] = np.arange(hi, dtype=np.int64).astype(object)
    return table[ids].tolist()


@dataclass
class Workload:
    """Streams top-level entries (flat requests and sessions) in file order."""

    path: str
    max_entries: int | None = None
    # False: the simulated model emits ids unique to the request instead of the
    # recorded outputs, as when a real model generates its own text (a later
    # turn then hits the prefix cache on the earlier prompt only).
    recorded_outputs: bool = True
    # Set to (at most) the model's regular vocabulary to keep filler ids valid
    # for a real server, e.g. 150000 for Qwen3 (its special tokens start at 151643).
    filler_vocab: int | None = None
    # Output ids a real run generated (augur.verify.client --tokens-out), by call id: they replace the trace's
    # (or the unique ids) so that calls whose generations coincide share prefix-cache blocks, as they did there.
    output_tokens: str | None = None
    # K > 1 (--replicate-sessions): every session K times, as ``<id>-r<k>``, arriving up to ``replica_jitter_s`` later
    # than the original (copy 0 is the original). Copies k > 0 have every recorded token id shifted by a copy-specific
    # amount, so they share no prefix with each other while keeping the original's sharing inside a copy. A copy
    # holds the original's records, not its own: a cluster of hundreds of engines costs no more memory per session.
    replicas: int = 1
    replica_jitter_s: float = 5.0
    # N > 0 (--group-prefix-tokens): every session (or flat request) belongs to one of ``prefix_groups`` groups, drawn from its
    # name, and each of its prompts starts with the group's own N tokens: the system prompt of a product or team. Copies of
    # a session draw their own group, so sharing crosses copies, which otherwise have no token in common.
    group_prefix_tokens: int = 0
    prefix_groups: int = 1
    int32_filler: bool | None = None  # filler ids fit 32 bits: LMCache and vLLM 0.34+ store them so. None: if vLLM needs it
    growing_sessions: bool = False  # filler prompts of one session are the starts of one text, as an agent's turns are
    defer_filler: bool = False  # --workers: leave drawing a prompt's filler ids to the worker (see _Deferred)
    _filler: _Filler = field(default_factory=_Filler)
    _generated: dict = field(default_factory=dict)
    _group_heads: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.group_prefix_tokens < 0 or self.prefix_groups < 1:
            raise ValueError("--group-prefix-tokens must be 0 or more and --prefix-groups at least 1")
        if self.growing_sessions and not self.filler_vocab:
            raise ValueError("--growing-sessions needs --filler-vocab (ids drawn by name)")
        self._filler = _Filler(self.filler_vocab, _vllm_int32() if self.int32_filler is None else self.int32_filler)
        if self.output_tokens:
            with open(self.output_tokens) as f:
                self._generated = {r["call_id"]: r["output_tok_ids"] for r in map(json.loads, f)}

    def _replicated(self) -> Iterator[Session]:
        rng = random.Random(0)
        with open(self.path) as f:
            base = [(i, json.loads(line)) for i, line in enumerate(f) if line.strip()]
        copies = []
        for k in range(self.replicas):
            for line_no, d in base:
                if "sub_requests" not in d:
                    raise ValueError("--replicate-sessions replicates sessions; the workload has flat requests")
                if not d["sub_requests"]:
                    continue
                jitter = int(rng.random() * self.replica_jitter_s * 1e9) if k else 0
                copies.append((int(d["arrival_time_ns"]) + jitter, k, line_no, d))
        copies.sort(key=lambda c: c[:3])
        for n, (arrival, k, line_no, d) in enumerate(copies):
            if self.max_entries is not None and n >= self.max_entries:
                return
            sid = str(d.get("session_id", f"session_{line_no}"))
            yield Session(session_id=f"{sid}-r{k}", arrival_ns=arrival, sub_requests=d["sub_requests"],
                          shift=REPLICA_STRIDE * k)

    def entries(self) -> Iterator[Call | Session]:
        if self.replicas > 1:
            yield from self._replicated()
            return
        with open(self.path) as f:
            n = 0
            for line_no, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                if self.max_entries is not None and n >= self.max_entries:
                    return
                d = json.loads(line)
                if "sub_requests" in d:
                    subs = d["sub_requests"]
                    if not subs:  # the fork skips empty sessions silently
                        continue
                    sid = str(d.get("session_id", f"session_{line_no}"))
                    yield Session(session_id=sid, arrival_ns=int(d["arrival_time_ns"]), sub_requests=subs)
                else:
                    yield self.make_call(d, call_id=f"req_{line_no}", session_id=None, index=0,
                                         arrival_ns=int(d["arrival_time_ns"]))
                n += 1

    def _group_head(self, name: str) -> list[int]:
        """The shared first tokens of the prompts of ``name`` (a session, or a flat request). Called by: make_call."""
        if not self.group_prefix_tokens:
            return []
        g = zlib.crc32(name.encode()) % self.prefix_groups
        if g not in self._group_heads:
            self._group_heads[g] = _randranges(random.Random(zlib.crc32(f"group {g}".encode())), 1000,
                                               self.filler_vocab or REPLICA_VOCAB, self.group_prefix_tokens)
        return self._group_heads[g]

    def make_call(self, d: dict, call_id: str, session_id: str | None, index: int, arrival_ns: int,
                  shift: int = 0) -> Call:
        n_in = int(d["input_toks"])
        n_out = int(d["output_toks"])
        rec_in = list(d.get("input_tok_ids") or ())[:n_in]
        if shift:
            rec_in = [(t + shift) % REPLICA_VOCAB for t in rec_in]
        head = self._group_head(session_id or call_id)
        if len(rec_in) < n_in:
            # the first ids of a name do not depend on how many are drawn, so a longer turn starts with a shorter one
            key = (session_id if self.growing_sessions and session_id is not None and not rec_in else call_id) + "/in"
            if self.defer_filler and self.filler_vocab:
                rec_in = _Deferred(head + rec_in, key, n_in - len(rec_in), self.filler_vocab)
            else:
                rec_in = head + rec_in + self._filler.ids(n_in - len(rec_in), key)
        elif head:
            rec_in = head + rec_in
        rec_out = list(d.get("output_tok_ids") or ())[:n_out] if self.recorded_outputs else []
        if shift:
            rec_out = [(t + shift) % REPLICA_VOCAB for t in rec_out]
        rec_out = self._generated.get(call_id, rec_out)[:n_out]
        structured = d.get("structured_outputs")
        if structured is not None and not isinstance(structured, dict):
            raise ValueError(f"{call_id}: structured_outputs must be an object like {{\"json\": {{...}}}}, got {structured!r}")
        cancel = d.get("cancel_after_ns")
        if cancel is not None and int(cancel) <= 0:
            raise ValueError(f"{call_id}: cancel_after_ns must be positive, got {cancel!r}")
        recorded = n_out > 0 and (len(rec_out) == n_out or bool(structured and rec_out))
        if not rec_out and n_out:
            rec_out = self._filler.lazy(n_out, call_id + "/out")
        elif len(rec_out) < n_out and not (structured and rec_out):
            rec_out += self._filler.ids(n_out - len(rec_out), call_id + "/out")
        return Call(call_id=call_id, session_id=session_id, index=index, arrival_ns=arrival_ns,
                    prompt_ids=rec_in, output_toks=n_out, output_ids=rec_out, recorded=recorded,
                    tool_wait_ns=int(d.get("tool_duration_ns", 0) or 0), priority=int(d.get("priority", 0) or 0),
                    structured=structured, cancel_after_ns=None if cancel is None else int(cancel))

    def next_call(self, s: Session, arrival_ns: int) -> Call:
        i = s.next_index
        s.next_index += 1
        return self.make_call(s.sub_requests[i], call_id=f"{s.session_id}#{i}", session_id=s.session_id,
                              index=i, arrival_ns=arrival_ns, shift=s.shift)


REPLICA_VOCAB = 151643  # Qwen's regular vocabulary: a shifted id stays below the special tokens
REPLICA_STRIDE = 104729  # a prime, so two copies' ids differ by more than a small offset


_BENCH_RID = re.compile(r"^(?:cmpl-)?bench-[0-9a-f]{8}-(\d+)-")


def strip_pd_suffix(rid: str) -> str:
    """The call id of a PD half (<call>@p, <call>@d). A session id may itself
    contain "@". Called by: call_id, Coordinator._cid."""
    return rid[:-2] if rid.endswith(("@p", "@d")) else rid


def call_id(rid: str) -> str:
    """The workload call id inside a request id.

    augur's trace client sends ``augur.<call_id>.``, which real vLLM wraps as
    ``cmpl-augur.<call_id>.-0`` (plus any internal suffix). Inside augur the
    request id is the call id, with ``@p`` / ``@d`` for PD halves."""
    if "augur." in rid:
        return rid.split("augur.", 1)[1].split(".", 1)[0]
    m = _BENCH_RID.match(rid)
    if m:  # `vllm bench serve`: request i of the benchmark is augur's req_<i>
        return f"req_{m.group(1)}"
    return strip_pd_suffix(rid)
