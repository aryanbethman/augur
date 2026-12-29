"""LMCache on the virtual clock: its vLLM connector and cache manager, unmodified, with no server process and no GPU.

LMCache (checked with 0.5.9 on vLLM 0.33 and 0.6.0rc2 on vLLM 0.36) runs as a server beside vLLM. Its connector (``LMCacheMPConnector``) lives in vLLM's scheduler
and worker and talks to the server through one interface, ``RequestClient``. Here:

* The scheduler half of the connector is LMCache's own, inside vLLM's own scheduler: which chunks to look up, what to
  load, which chunks to store and when, which blocks to hold until a store has read them.
* The server's cache is LMCache's own ``BaseL1Manager`` (locks, staging, admission) with its own eviction policy and
  ``L1EvictionController`` (watermark, ratio, a check once a second). Only the memory is missing: ``_Pool`` counts bytes.
* ``LMCacheServer`` stands in for the server process: it answers the client's calls after the RPC time and moves KV over
  the GPU's link, in the order and on the one copy stream per GPU the server uses, all on the virtual clock.
* ``SimLMCacheWorker`` stands in for the connector's worker half (start_load_kv, wait_for_save, get_finished).

In a replay (``--replay-durations``) the server's cache plays no part: ``ReplayClient`` gives every lookup the answer the
log has, at the schedule that first saw it, and loads and stores end when the log says.

Not modelled: L2 storage behind the CPU tier, unfull chunks, lazy offload, KV events, fragmentation of the CPU pool.
Needs ``pip install lmcache``. Checked against real LMCache runs: docs/accuracy.md section 9.
"""

from __future__ import annotations

import heapq
import itertools
from collections import Counter
from dataclasses import dataclass
from unittest.mock import patch

from augur.sim.offload import POLLS_AT_STEP_END
from augur.trace.workload import call_id

try:
    from lmcache.integration.vllm import vllm_multi_process_adapter as _adapter
    from lmcache.integration.vllm.lmcache_mp_metadata import LMCacheMPConnectorMetadata
    from lmcache.v1.common.token_hasher import TokenHasher
    from lmcache.v1.distributed.api import L1BackendType, MemoryResidency, MemorySegment, MemoryTags, ObjectKey
    from lmcache.v1.distributed.config import EvictionConfig, L1ManagerConfig, L1MemoryManagerConfig
    from lmcache.v1.distributed.error import L1Error
    from lmcache.v1.distributed.l1_manager.base import BaseL1Manager
    from lmcache.v1.distributed.storage_controllers.eviction_controller import L1EvictionController
    from lmcache.v1.transport.futures import MessagingFuture
except ImportError as e:
    raise ImportError(f"--lmcache-gib needs LMCache 0.5.9 or later (pip install 'augur[lmcache]'): {e}") from e

CONNECTOR = "LMCacheMPConnector"
CONNECTOR_MODULE = "lmcache.integration.vllm.lmcache_mp_connector"
EVICTION_PERIOD_NS = 1_000_000_000  # the server's eviction loop looks at the pool once a second
NEVER_S = 10**6  # LMCache's wall-clock timeouts, locks' lifetimes and heartbeats: none may fire in a simulation
NEVER_NS = 10**18  # replay: a copy whose end the log does not have
# Connector settings augur does not model: refused rather than silently ignored.
UNMODELLED = ("lmcache.mp.save_unfull_chunk", "lmcache.mp.lazy_offload", "lmcache.mp.transfer_intermediate_tensors",
              "lmcache.mp.server_urls", "lmcache.mp.autostart")


@dataclass(frozen=True)
class LMCacheSpec:
    """One LMCache server. ``eviction``, ``watermark`` and ``ratio`` are the server's --eviction-* flags."""

    size_bytes: int
    chunk_size: int = 256
    eviction: str = "LRU"
    watermark: float = 0.8
    ratio: float = 0.2
    rpc_ns: int = 200_000  # one request and its answer between vLLM and the server
    extra: tuple = ()  # more kv_connector_extra_config entries, as (key, value)


class _Block:
    """An allocation in the pool: what the L1 manager asks of a memory object."""

    __slots__ = ("size", "owner")

    def __init__(self, size: int) -> None:
        self.size, self.owner = size, 0

    def get_size(self) -> int:
        return self.size

    def set_l1_manager(self, l1_manager_id: int) -> None:
        self.owner = l1_manager_id


class _Pool:
    """The server's CPU memory as a byte count (LMCache's L1MemoryManagerProtocol). A layout is an object's size."""

    def __init__(self, size_bytes: int) -> None:
        self.size, self.used = size_bytes, 0

    def allocate(self, layout_desc: int, count: int):
        if self.used + layout_desc * count > self.size:
            return L1Error.OUT_OF_MEMORY, []
        self.used += layout_desc * count
        return L1Error.SUCCESS, [_Block(layout_desc) for _ in range(count)]

    def free(self, mem_objs):
        self.used -= sum(m.size for m in mem_objs)
        return L1Error.SUCCESS

    def get_memory_usage(self) -> tuple[int, int]:
        return self.used, self.size

    def get_l1_memory_desc(self):
        return None

    def close(self) -> None:
        return None

    def memcheck(self) -> bool:
        return 0 <= self.used <= self.size


class _L1(BaseL1Manager):
    @property
    def backend_type(self) -> L1BackendType:
        return L1BackendType.DRAM

    def get_memory_tags(self) -> MemoryTags:
        return MemoryTags(segment=MemorySegment.DRAM, residency=MemoryResidency.LOCAL)


def _done(result=None) -> MessagingFuture:
    f = MessagingFuture()
    f.set_result(result)
    return f


class LMCacheServer:
    """The LMCache server of one host, shared by the engines whose clients it made (``client``). Time only moves in
    ``advance``, which every engine's step calls first. Called by: Client, SimLMCacheWorker, Coordinator."""

    def __init__(self, spec: LMCacheSpec) -> None:
        self.spec = spec
        self.pool = _Pool(spec.size_bytes)
        self.l1 = _L1(L1ManagerConfig(memory_config=L1MemoryManagerConfig(size_in_bytes=spec.size_bytes, use_lazy=False),
                                      write_ttl_seconds=NEVER_S, read_ttl_seconds=NEVER_S), self.pool)
        # Its thread is never started: ``advance`` does the once-a-second pass on the virtual clock.
        self.evictor = L1EvictionController(self.l1, EvictionConfig(eviction_policy=spec.eviction,
                                                                    trigger_watermark=spec.watermark,
                                                                    eviction_ratio=spec.ratio))
        self.hasher = TokenHasher(spec.chunk_size)
        self.now = 0
        self._next_tick = EVICTION_PERIOD_NS
        self._events: list = []  # (time, order, function)
        self._order = itertools.count()
        self.stored_tokens = self.loaded_tokens = self.dropped_tokens = self.evictions = 0

    def at(self, t: int, fn) -> None:
        heapq.heappush(self._events, (max(t, self.now), next(self._order), fn))

    def advance(self, t: int) -> None:
        """Do everything the server does up to and including ``t``."""
        while True:
            due = self._events[0][0] if self._events else None
            if self._next_tick <= t and (due is None or self._next_tick <= due):
                self.now = self._next_tick
                self._evict()
                self._next_tick += EVICTION_PERIOD_NS
                if self.pool.used < self.spec.watermark * self.pool.size:  # nothing changes until the next event
                    until = t if due is None else min(t, due)
                    self._next_tick += max(0, (until - self._next_tick) // EVICTION_PERIOD_NS) * EVICTION_PERIOD_NS
            elif due is not None and due <= t:
                self.now, _, fn = heapq.heappop(self._events)
                fn()
            else:
                self.now = max(self.now, t)
                return

    def _evict(self) -> None:
        """One pass of L1EvictionController.eviction_loop."""
        used, total = self.l1.get_memory_usage()
        if used / total < self.spec.watermark:
            return
        before = self.pool.used
        for action in self.evictor._eviction_policy.get_eviction_actions(self.spec.ratio,
                                                                         key_eligible_filter=self.l1.is_key_evictable):
            self.evictor.execute_eviction_action(action)
        self.evictions += self.pool.used < before

    def client(self) -> "Client":
        return Client(self)


class _Session:
    """A request as the server knows it: its chunk hashes so far, and the chunks a lookup locked for it."""

    def __init__(self) -> None:
        self.keys: list[ObjectKey] = []
        # chunk index -> read locks held (a lookup sent again after vLLM's own hit shrank locks a chunk twice)
        self.locked: Counter[int] = Counter()
        self.lookup = None  # the key of its latest lookup


class Client:
    """LMCache's RequestClient for one engine: the calls its connector makes, answered by the shared server."""

    def __init__(self, server: LMCacheServer) -> None:
        self.server = server
        self.model_name = ""  # as the connector names it in its keys (from its first lookup)
        self.bytes_per_token = 0  # KV bytes of a token on all of the engine's GPUs (SimEngine sets it)
        self.sessions: dict[str, _Session] = {}
        self.waiting: dict[str, int] = {}  # request -> when the answer to its lookup is here

    # ---- the scheduler half's calls
    def get_chunk_size(self):
        return _done(self.server.spec.chunk_size)

    def get_experimental(self):
        return _done([])

    def ping(self, instance_id=None):
        return _done(True)

    def report_block_allocation(self, *args):
        return _done()

    def clear(self, force: bool = False):
        self.server.l1.clear(force)
        return _done()

    def close(self) -> None:
        return None

    def report_request_snapshot(self, snapshot):
        return _done()  # observability (0.6)

    def lookup(self, key, tp_size: int, engine_id: str | None = None):
        s = self.sessions.setdefault(key.request_id, _Session())
        s.lookup, self.model_name = key, key.model_name
        return _done()  # its answer's time is in the status query's, sent at once

    def query_prefetch_status(self, request_id: str):
        f = MessagingFuture()
        t = self.waiting[request_id] = self.server.now + 2 * self.server.spec.rpc_ns
        self.server.at(t, lambda: self._answer_lookup(request_id, f))
        return f

    def _answer_lookup(self, request_id: str, f) -> None:
        """MPCacheServer lookup with no L2: lock the longest run of resident chunks from the lookup's start on. The part
        below the start is vLLM's own prefix-cache hit: only its recency is refreshed."""
        self.waiting.pop(request_id, None)
        s = self.sessions.get(request_id)
        if s is None:  # the request ended first
            f.set_result(0)
            return
        chunk, l1 = self.server.spec.chunk_size, self.server.l1
        keys = self._keys(s, s.lookup, s.lookup.end)
        first = min(s.lookup.start // chunk, len(keys))
        l1.touch_keys(keys[:first])
        hit = first
        while hit < len(keys) and l1.get_object_state(keys[hit]) is not None:
            hit += 1
        if hit > first:
            l1.reserve_read(keys[first:hit])
            s.locked.update(range(first, hit))
        f.set_result(hit * chunk)

    def free_lookup_locks(self, key, tp_size: int, extra_ranges=()):
        s = self.sessions.get(key.request_id)
        if s is not None:
            for start, end in ((key.start, key.end), *extra_ranges):
                self._unlock(s, start, end)
        return _done()

    def end_session(self, request_id: str):
        s = self.sessions.pop(request_id, None)
        self.waiting.pop(request_id, None)
        if s is not None:
            # Locks of a lookup whose request was aborted before its load: LMCache lets them expire (300 s); here they go
            # at once, as there is no expiry on the virtual clock.
            for i, n in sorted(s.locked.items()):
                for _ in range(n):
                    self.server.l1.finish_read([s.keys[i]])
            self.server.l1.touch_keys([k for k in s.keys if self.server.l1.get_object_state(k) is not None])
        return _done()

    # ---- the worker half's calls
    def store(self, key, after_ns: int, copy):
        """STORE: reserve the chunks that are neither resident nor being written, copy them out, admit them. Returns when
        it is done. ``copy(bytes, not before)`` books the GPU's copy stream."""
        s = self.sessions.setdefault(key.request_id, _Session())
        chunk, l1 = self.server.spec.chunk_size, self.server.l1
        size = chunk * self.bytes_per_token
        keys = self._keys(s, key, key.end)[key.start // chunk:]
        got = l1.reserve_write(keys, [False] * len(keys), size)
        mine = [k for k in keys if got[k][0] == L1Error.SUCCESS]
        self.server.dropped_tokens += chunk * sum(1 for k in keys if got[k][0] == L1Error.OUT_OF_MEMORY)
        end = copy(size * len(mine), after_ns) if mine else after_ns
        if mine:
            self.server.stored_tokens += chunk * len(mine)
            self.server.at(end, lambda: l1.finish_write(mine))
        return end

    def retrieve(self, key, skip_tokens: int, after_ns: int, copy):
        """RETRIEVE: copy the locked chunks in and let them go. Returns when it is done."""
        s, chunk = self.sessions[key.request_id], self.server.spec.chunk_size
        tokens = key.end - key.start - skip_tokens
        end = copy(tokens * self.bytes_per_token, after_ns)
        self.server.loaded_tokens += tokens
        held = self._take(s, key.start, key.end)
        self.server.at(end, lambda: self.server.l1.finish_read(held))
        return end

    # ---- helpers
    def _unlock(self, s: _Session, start: int, end: int) -> None:
        held = self._take(s, start, end)
        if held:
            self.server.l1.finish_read(held)

    def _take(self, s: _Session, start: int, end: int) -> list[ObjectKey]:
        """One lock of every chunk locked in [start, end) tokens, no longer the session's: its keys."""
        chunk = self.server.spec.chunk_size
        mine = [i for i in range(start // chunk, end // chunk) if s.locked[i] > 0]
        s.locked.subtract(mine)
        return [s.keys[i] for i in mine]

    def _keys(self, s: _Session, key, end: int) -> list[ObjectKey]:
        """The object keys of the request's chunks in [0, end), hashed as LMCache does (a rolling hash, so a request that
        grew is hashed from where it was)."""
        chunk, n = self.server.spec.chunk_size, end // self.server.spec.chunk_size
        if len(s.keys) < n:
            have = len(s.keys)
            packed = key.token_bytes[4 * have * chunk:4 * n * chunk]  # four bytes a token
            prefix = s.keys[-1].chunk_hash if have else None
            s.keys += [ObjectKey(h, self.model_name, 0, 0, key.cache_salt)
                       for h in self.server.hasher.compute_packed_chunk_hashes(packed, prefix_hash=prefix)]
        return s.keys[:n]


class ReplayClient(Client):
    """A logged run's server for one engine: answers and ends of copies from the log (ReplayCost), no cache behind them.
    Called by: SimEngine."""

    def __init__(self, server: LMCacheServer, log) -> None:
        super().__init__(server)
        self.answers = {c: list(a) for c, a in log.lookups.items()}
        self.loads_end = {c: list(t) for c, t in log.loads_end_ns.items()}
        self.let_go_ns = log.let_go_ns

    def query_prefetch_status(self, request_id: str):
        f, left = MessagingFuture(), self.answers.get(call_id(request_id))
        if not left:
            return f  # the log ends, or the client gave up, before an answer
        t, tokens = left.pop(0)

        def answer():
            self.waiting.pop(request_id, None)
            f.set_result(tokens)
        if t <= self.server.now:
            answer()
        else:
            self.waiting[request_id] = t
            self.server.at(t, answer)
        return f

    def free_lookup_locks(self, key, tp_size: int, extra_ranges=()):
        return _done()

    def end_session(self, request_id: str):
        self.sessions.pop(request_id, None)
        self.waiting.pop(request_id, None)
        return _done()

    def store(self, key, after_ns: int, copy):
        self.server.stored_tokens += key.end - key.start
        return after_ns  # what the log knows of a store is when it let the blocks go (let_go_ns)

    def retrieve(self, key, skip_tokens: int, after_ns: int, copy):
        self.server.loaded_tokens += key.end - key.start - skip_tokens
        left = self.loads_end.get(call_id(key.request_id))
        return left.pop(0) if left else NEVER_NS


class SimLMCacheWorker:
    """The connector's worker half and its GPU's copy stream, with SimOffloadWorker's interface. Called by:
    SimWorker.execute_model, Coordinator (next_end, deliverable)."""

    metadata_type = LMCacheMPConnectorMetadata

    @property
    def polls_at_step_end(self) -> bool:
        """As in augur.sim.offload; LMCache allows it since 0.6. Called by: SimWorker._offload_output."""
        from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
        return POLLS_AT_STEP_END and "supports_transfer_polling" in vars(LMCacheMPConnector)

    def __init__(self, client: Client, link, tensor_parallel_size: int) -> None:
        self.client, self.link, self.tp = client, link, tensor_parallel_size
        self._stream_free = 0  # stores and loads share the server's one stream for this GPU
        self._stores: dict[str, int] = {}  # request -> when its latest store is done
        self._loads: dict[str, int] = {}
        self._hold: set[str] = set()  # requests vLLM keeps the blocks of until they are reported as sent
        self._ended: set[str] = set()  # requests the engine has reported as finished
        self.finished_sending: set[str] = set()
        self.job_ns: list[tuple[bool, int]] = []

    def pre_forward(self, meta, now_ns: int, gpu_free_ns: int) -> int:
        return now_ns  # every load is asynchronous: nothing holds the step

    def post_forward(self, meta, forward_end_ns: int, poll_ns: int):
        """start_load_kv and wait_for_save behind this step's forward, then get_finished. Returns (finished_recving,
        None) and leaves ``finished_sending``."""
        self._hold |= meta.delay_free_req_ids
        arrives = max(self.client.server.now + self.client.server.spec.rpc_ns // 2, forward_end_ns)
        for r in meta.requests:
            if r.direction == "RETRIEVE":
                key = _Range(r.request_id, r.op, r.cache_salt)
                self._loads[r.request_id] = self.client.retrieve(key, r.op.skip_first_n_tokens, arrives, self._copy_in)
        for r in meta.requests:
            if r.direction == "STORE":
                key = _Range(r.request_id, r.op, r.cache_salt)
                self._stores[r.request_id] = self.client.store(key, arrives, self._copy_out)
        loaded = {r for r, t in self._loads.items() if t <= poll_ns}
        for r in loaded:
            del self._loads[r]
        for r in [r for r, t in self._stores.items() if t <= poll_ns]:
            del self._stores[r]
        logged = getattr(self.client, "let_go_ns", None)
        self.finished_sending = {r for r in self._hold & self._ended
                                 if (r not in self._stores if logged is None else logged.get(call_id(r), NEVER_NS) <= poll_ns)}
        self._hold -= self.finished_sending
        self._ended &= self._hold | set(self._stores)
        return loaded, None

    def engine_finished(self, request_ids) -> None:
        """Requests vLLM is done with, as get_finished hears of them. Called by: SimWorker.execute_model."""
        self._ended |= set(request_ids)

    def commit_loads(self, forward_end_ns: int) -> None:
        return None  # DP rounds are refused

    def next_end(self) -> int | None:
        """The next moment something the engine waits for is there: a load, a store holding a finished request's blocks,
        the answer to a lookup."""
        logged = getattr(self.client, "let_go_ns", None)
        if logged is None:
            held = [t for r, t in self._stores.items() if r in self._hold]
        else:
            held = [logged[c] for r in self._hold & self._ended if (c := call_id(r)) in logged]
        return min([t for t in (*self._loads.values(), *held, *self.client.waiting.values()) if t < NEVER_NS], default=None)

    def deliverable(self, now_ns: int) -> bool:
        end = self.next_end()
        return end is not None and end <= now_ns

    def _copy_in(self, nbytes: int, after_ns: int) -> int:
        return self._copy(True, nbytes, after_ns)

    def _copy_out(self, nbytes: int, after_ns: int) -> int:
        return self._copy(False, nbytes, after_ns)

    def _copy(self, is_load: bool, nbytes: int, after_ns: int) -> int:
        """Every GPU of the engine moves its share at the same time."""
        start = max(after_ns, self._stream_free)
        self._stream_free = start + self.link.transfer_ns(nbytes // self.tp)
        self.job_ns.append((is_load, self._stream_free - start))
        return self._stream_free


class _Range:
    """What the server reads of a store or load request's key."""

    __slots__ = ("request_id", "token_bytes", "start", "end", "cache_salt")

    def __init__(self, request_id, op, cache_salt) -> None:
        self.request_id, self.token_bytes, self.start, self.end = request_id, op.token_bytes, op.start, op.end
        self.cache_salt = cache_salt


def mismatch() -> str | None:
    """Why this LMCache cannot run with this vLLM, or None. Called by: connector_config, tests."""
    from importlib.metadata import version

    from vllm.v1 import kv_cache_interface
    v = version("lmcache")
    group = getattr(kv_cache_interface, "KVCacheGroup", None)  # since 0.34; 0.36 dropped the attribute LMCache 0.5 reads
    if v.startswith("0.5.") and group is not None and not hasattr(group, "distinct_specs"):
        return f"LMCache {v} does not run with vLLM {version('vllm')}, on a real server either: it needs LMCache 0.6"
    return None


def connector_config(spec: LMCacheSpec) -> dict:
    """KVTransferConfig arguments of an engine with LMCache, as --kv-transfer-config takes them on a real server.
    Called by: SimEngine._kv_transfer_config."""
    if why := mismatch():
        raise ValueError(why)
    extra = dict(spec.extra)
    bad = [k for k in UNMODELLED if extra.get(k)]
    if bad:
        raise ValueError(f"--lmcache-extra-config: augur does not model {', '.join(bad)}")
    extra.update({"lmcache.mp.host": "grpc://augur", "lmcache.mp.port": 0, "lmcache.mp.mq_timeout": NEVER_S,
                  "lmcache.mp.heartbeat_interval": NEVER_S,
                  # How another process would map the GPU's KV memory; the other way needs vLLM 0.36 to measure a real GPU.
                  "lmcache.mp.use_vmm_api": False})
    return {"kv_connector": CONNECTOR, "kv_connector_module_path": CONNECTOR_MODULE, "kv_role": "kv_both",
            "kv_connector_extra_config": extra}


def clients_from(client: Client):
    """While this context is open, connectors being built get ``client`` in place of a network one."""
    return patch.object(_adapter.RequestClientFactory, "create", staticmethod(lambda url, **kw: client))
