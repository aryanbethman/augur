"""Tiered KV offload: simulated secondary tiers under vLLM's TieringOffloadingManager.

vLLM's tiering (kv_offload/tiering) puts secondary tiers behind the CPU
tier: chunks stored to the CPU cascade to every secondary tier, and a chunk
found only in a secondary tier is promoted back to the CPU before it can be
loaded to the GPU. All of that runs unmodified here; augur supplies

* ``SimMemoryTier``: a secondary tier of memory (CXL, a remote DRAM pool)
  with a capacity, LRU eviction, and transfers costing latency + bytes /
  bandwidth on two FIFO lanes (writes to the tier, reads from it), timed on
  the virtual clock. A chunk is readable once its write completes; chunks
  being read are not evicted.
* ``SharedMemoryTier``: the same tier when several engines share it (``MemoryPool``), as hosts on one CXL switch would:
  what one engine stored, the others find.
* ``SimTieringOffloadingSpec``: vLLM's TieringOffloadingSpec with the CPU
  tier's buffer as an anonymous private mapping, not a /dev/shm file (a
  simulator never touches it, and many engines' tiers would not fit
  /dev/shm's free-space check).

Tier calls happen inside an engine step; ``tier_clock_ns`` on the engine's
SimContext says when on the virtual clock (the step's start while it
schedules, the step's outputs landing while vLLM applies them).
"""

from __future__ import annotations

import bisect
import contextlib
import heapq
import itertools
import mmap
import weakref
from collections import Counter, OrderedDict
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from itertools import islice
from typing import Any, ClassVar

import numpy as np
from typing_extensions import override
from vllm.v1.kv_offload.base import LookupResult, Medium, OffloadKey, ReqContext
from vllm.v1.kv_offload.tiering import spec as tiering_spec
from vllm.v1.kv_offload.tiering.base import JobResult, SecondaryTierManager, TransferJob
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from augur.sim.offload import OffloadLink

try:
    from vllm.v1.kv_offload.tiering.base import SecondaryTierRequestContext as _RequestContext  # 0.36
except ImportError:
    from vllm.v1.kv_offload.base import RequestOffloadingContext as _RequestContext

GIB = 1 << 30
_MAP_NORESERVE = getattr(mmap, "MAP_NORESERVE", 0x4000)  # Linux value; Python's mmap module does not export it

# Engine clocks by key: the tier config carries the key (it must be plain data).
_clocks: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()


def register_clock(key: str, clock: Any) -> None:
    """Make an engine's clock (an object with ``tier_clock_ns`` and a ``tiers``
    list, its SimContext) available to the tiers its config names it in.
    Called by: SimEngine.__init__."""
    _clocks[key] = clock


# Named tier presets: ``--kv-offload-tier NAME:GIB`` takes (GB/s, latency ns) from here.
# "cxl" is LLMServingSim's CXL memory (cluster config key cxl_mem), per device:
#   configs/cluster/single_node_cxl_instance.json   "cxl_mem": {"mem_size": 1024, "mem_latency": 250,
#                                                              "mem_bw": 60, "num_devices": 4}
#   docs/docs/examples/memory-tiers/cxl-memory.mdx  documents mem_bw as GB/s per device and mem_latency as ns
# (the fork's config_builder defaults num_devices to 1; its example uses 4, which adds up to 240 GB/s, so give
# that as --kv-offload-tier cxl:GIB:240:250). Those are the fork's example values, not a measured CXL device.
TIER_PRESETS = {"cxl": (60.0, 250)}


class _NoPreset(ValueError):
    pass


@dataclass(frozen=True)
class TierSpec:
    """One simulated secondary tier, as ``--kv-offload-tier NAME:GIB[:GBPS[:LATENCY_NS]]`` gives it
    (NAME:GIB alone needs NAME in TIER_PRESETS)."""

    name: str
    capacity_bytes: int
    gbps: float
    latency_ns: int = 0
    shared_by: int = 1  # engines whose tiers of this name are one pool (--kv-tier-shared-by)
    pool_gbps: float | None = None  # what the pool moves each way for all of them together (--kv-tier-pool-gbps)

    @classmethod
    def parse(cls, text: str) -> "TierSpec":
        """Called by: cli.main."""
        parts = text.split(":")
        try:
            if len(parts) not in (2, 3, 4) or not parts[0]:
                raise ValueError
            if len(parts) == 2:
                if parts[0] not in TIER_PRESETS:
                    raise _NoPreset
                gib = float(parts[1])
                gbps, latency = TIER_PRESETS[parts[0]]
            else:
                gib, gbps = float(parts[1]), float(parts[2])
                latency = int(parts[3]) if len(parts) == 4 else 0
            if gib <= 0 or gbps <= 0 or latency < 0:
                raise ValueError
        except _NoPreset:
            raise ValueError(f"tier {text!r}: {parts[0]!r} has no preset (presets: {', '.join(TIER_PRESETS)}); "
                             "give NAME:GIB:GBPS[:LATENCY_NS]") from None
        except ValueError:
            raise ValueError(f"tier {text!r}: expected NAME:GIB[:GBPS[:LATENCY_NS]] (name, capacity in GiB > 0, "
                             "bandwidth in GB/s > 0, latency in ns >= 0; GBPS and LATENCY_NS only "
                             "for a name without a preset)") from None
        return cls(parts[0], int(gib * GIB), gbps, latency)

    def tier_config(self, clock_key: str, engine_id: int = 0, run: str = "") -> dict:
        """The entry for vLLM's ``secondary_tiers`` list. ``run`` tells this run's pools from another's in the same
        process. Called by: SimEngine."""
        shared = {} if self.shared_by == 1 else {"pool": f"{run}/{engine_id // self.shared_by}/{self.name}",
                                                 "pool_gbps": self.pool_gbps}
        return {"type": (SharedMemoryTier if shared else SimMemoryTier).__name__, "module_path": __name__,
                "name": self.name, "capacity_bytes": self.capacity_bytes, "gbps": self.gbps,
                "latency_ns": self.latency_ns, "clock": clock_key, **shared}


@dataclass
class _Job:
    job_id: int
    is_load: bool
    keys: list  # stored (store) or found (load)
    missing: list  # keys a load did not find, or a store could not place
    nbytes: int
    start_ns: int
    end_ns: int
    fixed: tuple[int, int] | None = None  # (start, end) once known without the fabric (nothing moved, or drained)
    applied: bool = True  # False: a store to a shared pool that has not taken effect yet; its end is not known


class _Lane:
    """One direction of the tier's link: transfers run one after another."""

    def __init__(self) -> None:
        self.free_ns = 0


class SimMemoryTier(SecondaryTierManager):
    """A secondary tier of memory, simulated. Called by: vLLM's
    TieringOffloadingManager (lookup, submit_store, submit_load,
    get_finished_jobs, touch, drain_jobs), Coordinator (next_end,
    deliverable). Calls: OffloadLink."""

    medium: ClassVar[Medium] = Medium.CPU

    def __init__(self, *, name: str, capacity_bytes: int, gbps: float, latency_ns: int, clock: str, **of_vllm) -> None:
        super().__init__(**of_vllm)  # vLLM's own arguments, which differ between 0.33 and 0.36
        self.name = name
        self.link = OffloadLink(gbps=gbps, latency_ns=latency_ns)
        self.capacity = capacity_bytes // self.block_size_bytes  # chunks
        self._clock = _clocks[clock]
        self._clock.tiers.append(self)
        self._present: OrderedDict[OffloadKey, None] = OrderedDict()  # readable, least recently used first
        self._writing: set[OffloadKey] = set()  # slots taken by writes in flight
        self._reading: Counter = Counter()  # keys pinned by reads in flight
        self._writes, self._reads = _Lane(), _Lane()
        self._jobs: list[_Job] = []
        # With --contention on, the engine's Net (augur.sim.fabric): a tier's writes and reads are FIFO
        # streams of flows through host memory and the tier's own bandwidth, shared with every other flow.
        self._net = getattr(self._clock, "net", None)
        self._tier_name = name

    def _times(self, j: _Job) -> tuple[int, int]:
        if self._net is None or j.fixed is not None:
            return j.fixed or (j.start_ns, j.end_ns)
        return self._net.fabric.info(("tier", self._net.engine_id, self._tier_name, j.job_id))

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        return LookupResult.HIT if key in self._present else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        now = self._clock.tier_clock_ns
        new = list(dict.fromkeys(k for k in job_metadata.keys if k not in self._present and k not in self._writing))
        self._make_room(len(new))
        room = max(self.capacity - len(self._present) - len(self._writing), 0)
        stored, dropped = new[:room], new[room:]
        self._writing.update(stored)
        self._add_job(self._writes, job_metadata.job_id, False, stored, dropped, now)

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        now = self._clock.tier_clock_ns
        if not getattr(job_metadata, "materialize", lambda: True)():
            # 0.36 takes the CPU tier's slots only now; with none free nothing moves, and the tier reports success.
            self._add_job(self._reads, job_metadata.job_id, True, [], [], now)
            return
        found = [k for k in job_metadata.keys if k in self._present]
        missing = [k for k in job_metadata.keys if k not in self._present]
        for k in found:
            self._reading[k] += 1
            self._present.move_to_end(k)
        self._add_job(self._reads, job_metadata.job_id, True, found, missing, now)

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        now = self._clock.tier_clock_ns
        ends = {id(j): self._times(j)[1] for j in self._jobs}
        done = sorted((j for j in self._jobs if ends[id(j)] <= now), key=lambda j: (ends[id(j)], j.job_id))
        self._jobs = [j for j in self._jobs if ends[id(j)] > now]
        return [self._finish(j) for j in done]

    @override
    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        for k in keys:
            if k in self._present:
                self._present.move_to_end(k)

    @override
    def has_pending_work(self) -> bool:
        return bool(self._jobs)

    @override
    def on_new_request(self, req_context: ReqContext):
        return _RequestContext()

    @override
    def drain_jobs(self) -> None:
        """Every job in flight completes now (there is no real I/O to wait for)."""
        now = self._clock.tier_clock_ns
        for j in self._jobs:
            if self._net is None:
                j.end_ns = min(j.end_ns, now)
            else:
                start, end = self._times(j)
                if end > now:
                    if j.fixed is None:
                        self._net.fabric.cancel(("tier", self._net.engine_id, self._tier_name, j.job_id))
                    j.fixed = (min(start, now), now)

    def next_end(self) -> int | None:
        """When the next job in flight completes: vLLM polls for it at its next step."""
        return min((self._times(j)[1] for j in self._jobs), default=None)

    def deliverable(self, now_ns: int) -> bool:
        end = self.next_end()
        return end is not None and end <= now_ns

    def _make_room(self, needed: int) -> None:
        """Evict least recently used chunks, never ones being read, until
        ``needed`` more fit (or nothing more can go)."""
        excess = len(self._present) + len(self._writing) + needed - self.capacity
        if excess > 0:  # a store with room left must not walk a large tier's keys
            for k in list(islice((k for k in self._present if not self._reading[k]), excess)):
                del self._present[k]

    def _add_job(self, lane: _Lane, job_id: int, is_load: bool, keys: list, missing: list, now: int) -> None:
        nbytes = len(keys) * self.block_size_bytes
        start = end = now
        if keys and self._net is not None:
            net = self._net
            reading = lane is self._reads
            self._net.fabric.submit(("tier", net.engine_id, self._tier_name, job_id),
                                    ("tier", net.engine_id, self._tier_name, "r" if reading else "w"),
                                    net.tier_read_path(self._tier_name) if reading
                                    else net.tier_write_path(self._tier_name), nbytes, now, self.link.latency_ns)
            self._jobs.append(_Job(job_id, is_load, keys, missing, nbytes, start, end))
            return
        if keys:  # nothing to move costs nothing and does not hold the lane
            start = max(now, lane.free_ns)
            end = lane.free_ns = start + self.link.transfer_ns(nbytes)
        self._jobs.append(_Job(job_id, is_load, keys, missing, nbytes, start, end, fixed=(start, end)
                               if self._net is not None else None))

    def _finish(self, j: _Job) -> JobResult:
        if j.is_load:
            for k in j.keys:
                self._reading[k] -= 1
                if not self._reading[k]:
                    del self._reading[k]
        else:
            for k in j.keys:
                self._writing.discard(k)
                self._present[k] = None
        partial = j.is_load and j.missing and j.keys
        return JobResult(job_id=j.job_id, success=not j.missing, successful_keys=list(j.keys) if partial else None,
                         transfer_time=(lambda t: (t[1] - t[0]) / 1e9)(self._times(j)), transfer_bytes=j.nbytes)


# Pools by key, for as long as a tier uses them (the tier config carries the key).
_pools: "weakref.WeakValueDictionary[str, MemoryPool]" = weakref.WeakValueDictionary()


class MemoryPool:
    """Memory that several engines' tiers share: one set of chunks, one capacity, one LRU order, one bandwidth each way.
    A chunk any engine wrote can be read by all once its write has ended, and is written once.

    Engines reach the pool in the order of the event loop, but a step's stores carry the time its outputs land, which
    is ahead of what other engines have done by then. They wait in ``_stores`` and take effect in the order of their
    times, once every engine is that far (``advance``), so no engine sees or evicts anything early.

    Bandwidth: the pool serves one transfer at a time in each direction, for bytes / ``gbps``. A transfer starts once its
    engine's own link is free, in the first gap the pool has from then on: an engine with a queue on its link does not
    keep the pool from the others. Called by: SharedMemoryTier."""

    def __init__(self, capacity: int, chunk_bytes: int, gbps: float | None) -> None:
        self.capacity, self.chunk_bytes, self.gbps = capacity, chunk_bytes, gbps
        self._ready: OrderedDict[OffloadKey, int] = OrderedDict()  # chunk -> when its write ends; least recently used first
        self._read_until: dict[OffloadKey, int] = {}  # chunk -> when the last read of it ends: not evicted before
        self._stores: list = []  # heap of (time, order, tier, job)
        self._order = itertools.count()
        self._busy: dict[str, list[tuple[int, int]]] = {"w": [], "r": []}  # when the pool is moving bytes, in order
        self.written = self.already_there = self.read = self.evicted = self.dropped = 0  # chunks

    def holds(self, key: OffloadKey, now: int) -> bool:
        return self._ready.get(key, now + 1) <= now

    def store(self, tier: "SharedMemoryTier", job: _Job, at: int) -> None:
        heapq.heappush(self._stores, (at, next(self._order), tier, job))

    def advance(self, now: int) -> None:
        """Let the stores submitted up to ``now`` take effect."""
        while self._stores and self._stores[0][0] <= now:
            at, _, tier, job = heapq.heappop(self._stores)
            new = [k for k in dict.fromkeys(job.keys) if k not in self._ready]
            self.already_there += len(job.keys) - len(new)
            room = self._make_room(len(new), at)
            job.keys, job.missing = new[:room], new[room:]
            self.written += len(job.keys)
            self.dropped += len(job.missing)
            self.move(tier, job, "w", at)
            for k in job.keys:
                self._ready[k] = job.end_ns
            job.applied = True
        for busy in self._busy.values():  # nothing can start before now any more
            del busy[:bisect.bisect_right(busy, now, key=lambda b: b[1])]

    def load(self, tier: "SharedMemoryTier", job: _Job, now: int) -> None:
        """Read the job's chunks that are there."""
        found = [k for k in job.keys if self.holds(k, now)]
        job.missing = [k for k in job.keys if not self.holds(k, now)]
        job.keys, job.applied = found, True
        self.read += len(found)
        self.move(tier, job, "r", now)
        for k in found:
            self._read_until[k] = max(self._read_until.get(k, 0), job.end_ns)
            self._ready.move_to_end(k)

    def _slot(self, way: str, at: int, served: int) -> int:
        """Take the first ``served`` ns from ``at`` on in which the pool is idle; when they start. Called by: move."""
        busy = self._busy[way]
        i = bisect.bisect_right(busy, at, key=lambda b: b[1])
        while i < len(busy) and busy[i][0] - at < served:
            at = max(at, busy[i][1])
            i += 1
        busy.insert(i, (at, at + served))
        return at

    def move(self, tier: "SharedMemoryTier", job: _Job, way: str, at: int) -> None:
        """Time the job's transfer: behind its engine's earlier ones, when the pool has room for it."""
        job.nbytes = len(job.keys) * self.chunk_bytes
        job.start_ns = job.end_ns = at
        if not job.keys:
            return
        lane = tier._writes if way == "w" else tier._reads
        start = max(at, lane.free_ns)
        served = 0 if self.gbps is None else int(job.nbytes / self.gbps)
        if served:
            start = self._slot(way, start, served)
        job.start_ns = start
        job.end_ns = lane.free_ns = start + max(tier.link.transfer_ns(job.nbytes), tier.link.latency_ns + served)

    def touch(self, key: OffloadKey) -> None:
        if key in self._ready:
            self._ready.move_to_end(key)

    def _make_room(self, needed: int, now: int) -> int:
        """Evict the least recently used chunks that are neither being written nor read until ``needed`` more fit; how
        many do. Called by: advance."""
        excess = len(self._ready) + needed - self.capacity
        if excess > 0:
            idle = (k for k, t in self._ready.items() if t <= now and self._read_until.get(k, 0) <= now)
            for k in list(islice(idle, excess)):
                del self._ready[k]
                self._read_until.pop(k, None)
                self.evicted += 1
        return max(self.capacity - len(self._ready), 0)


class SharedMemoryTier(SimMemoryTier):
    """One engine's view of a MemoryPool, with SimMemoryTier's interface to vLLM and the coordinator."""

    def __init__(self, *, pool: str, pool_gbps: float | None, **tier) -> None:
        super().__init__(**tier)
        self.pool = _pools.get(pool)
        if self.pool is None:
            _pools[pool] = self.pool = MemoryPool(self.capacity, self.block_size_bytes, pool_gbps)
        if self.pool.chunk_bytes != self.block_size_bytes:
            raise ValueError(f"tier {self.name}: engines sharing a pool need the same KV chunk size")

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        now = self._clock.now_ns
        self.pool.advance(now)
        return LookupResult.HIT if self.pool.holds(key, now) else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        at = self._clock.tier_clock_ns
        job = _Job(job_metadata.job_id, False, list(job_metadata.keys), [], 0, at, at, applied=False)
        self._jobs.append(job)
        self.pool.store(self, job, at)

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        now = self._clock.tier_clock_ns
        self.pool.advance(self._clock.now_ns)
        moves = getattr(job_metadata, "materialize", lambda: True)()  # see SimMemoryTier.submit_load
        job = _Job(job_metadata.job_id, True, list(job_metadata.keys) if moves else [], [], 0, now, now)
        self.pool.load(self, job, now)
        self._jobs.append(job)

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        self.pool.advance(self._clock.now_ns)
        now = self._clock.tier_clock_ns
        done = sorted((j for j in self._jobs if j.applied and j.end_ns <= now), key=lambda j: (j.end_ns, j.job_id))
        self._jobs = [j for j in self._jobs if not (j.applied and j.end_ns <= now)]
        return [self._finish(j) for j in done]

    @override
    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        for k in keys:
            self.pool.touch(k)

    @override
    def drain_jobs(self) -> None:
        now = self._clock.tier_clock_ns
        self.pool.advance(now)
        for j in self._jobs:
            j.end_ns = min(j.end_ns, now)

    def deliverable(self, now_ns: int) -> bool:
        self.pool.advance(now_ns)
        return any(j.applied and j.end_ns <= now_ns for j in self._jobs)

    def _finish(self, j: _Job) -> JobResult:
        partial = j.is_load and j.missing and j.keys
        return JobResult(job_id=j.job_id, success=not j.missing, successful_keys=list(j.keys) if partial else None,
                         transfer_time=(j.end_ns - j.start_ns) / 1e9, transfer_bytes=j.nbytes)


class _AnonymousRegion:
    """Stands in for vLLM's SharedOffloadRegion on the scheduler side: the CPU
    tier's buffer as a private anonymous mapping. Pages are only allocated if
    written, and augur never writes them. Called by: TieringOffloadingSpec.get_manager
    (through SimTieringOffloadingSpec), CPUPrimaryTierOffloadingManager."""

    def __init__(self, engine_id: str, num_chunks: int, rank: int | None, kv_bytes_per_chunk: int,
                 cpu_page_size: int, **_: Any) -> None:
        self.num_chunks = num_chunks
        self._row = kv_bytes_per_chunk
        self._mmap: mmap.mmap | None = mmap.mmap(-1, max(num_chunks * kv_bytes_per_chunk, mmap.PAGESIZE),
                                                 flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | _MAP_NORESERVE,
                                                 prot=mmap.PROT_READ | mmap.PROT_WRITE)
        self._array: np.ndarray | None = np.frombuffer(self._mmap, dtype=np.int8,
                                                       count=num_chunks * kv_bytes_per_chunk)

    def create_kv_memoryview(self) -> memoryview:
        return memoryview(self._array.reshape(self.num_chunks, self._row))

    def cleanup(self) -> None:
        self._array = None
        if self._mmap is not None:
            with contextlib.suppress(BufferError):  # a view someone still holds keeps it mapped until freed
                self._mmap.close()
            self._mmap = None


class SimTieringOffloadingSpec(TieringOffloadingSpec):
    """vLLM's TieringOffloadingSpec with the CPU tier's buffer from
    ``_AnonymousRegion``. Called by: vLLM's OffloadingSpecFactory
    (``spec_name``/``spec_module_path`` in the connector's extra config)."""

    @override
    def get_manager(self):
        original = tiering_spec.SharedOffloadRegion
        tiering_spec.SharedOffloadRegion = _AnonymousRegion
        try:
            return super().get_manager()
        finally:
            tiering_spec.SharedOffloadRegion = original
