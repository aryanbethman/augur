"""KV offload to CPU memory: the GPU-worker half of vLLM's OffloadingConnector.

vLLM's ``--kv-offloading-size`` runs its OffloadingConnector: the scheduler
half (which blocks to store, CPU prefix hits, which loads to issue, LRU
eviction of the CPU tier) runs unmodified inside vLLM's scheduler here too.
Its worker half moves blocks over PCIe on CUDA streams; ``SimOffloadWorker``
stands in for it with the same rules (vLLM 0.33, v2 model runner,
kv_offload/cpu/gpu_worker.py):

* Three lanes, each FIFO: stores (GPU -> CPU), loads, expedited (sync) loads.
  A transfer starts once the GPU work queued before it is done and the lane
  is free.
* Before the forward: last step's stores are submitted; stores the scheduler
  flushes (a preempted request's, or blocks being reallocated) are waited
  for; if any load is sync, all loads are submitted and the sync ones waited
  for. Waits hold the step.
* After the forward: loads not yet submitted are, behind this forward; this
  step's stores wait for the next step. Then the worker polls: every transfer
  finished by then is reported (job ids to the scheduler; requests whose
  async load finished, as finished_recving).
  Since vLLM 0.36 (``POLLS_AT_STEP_END``) it goes on polling while the GPU runs
  the step and the step's output takes what finished meanwhile, so a transfer
  is reported by the step it ends in, not by the next.

A transfer takes latency + bytes / bandwidth (``OffloadLink``), the cost
LLMServingSim gives a kv_load / kv_evict row on its CPU memory. Lanes do not
share bandwidth. With ``replay_done_ns`` (job id -> poll time in a real run's
step log) a job finishes when the real one was reported. vLLM's worker polls
only after its CPU has launched the step's copies, so a large load can be
reported in the step that issued it (the launch outlasts the forward and the
copy); ``replay_same_step(job id)`` says the logged one was, and the replay
then reports it at that step's poll too.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm.v1.kv_offload.base import GPULoadStoreSpec

# vLLM's worker reports the transfers that finished while the GPU ran a step with that step's output (0.36), not only
# those finished when it launched the step (0.33).
POLLS_AT_STEP_END = "supports_transfer_polling" in vars(OffloadingConnector)


@dataclass(frozen=True)
class OffloadLink:
    """GPU <-> CPU memory: bandwidth in GB/s (= bytes per ns) and latency per transfer."""

    gbps: float
    latency_ns: int = 0

    def transfer_ns(self, nbytes: int) -> int:
        return self.latency_ns + int(nbytes / self.gbps)


@dataclass
class _Transfer:
    job_id: int
    req_id: str | None  # an async load's request (finished_recving); None for stores and sync loads
    is_load: bool
    nbytes: int
    start_ns: int
    end_ns: int
    in_fabric: bool = True  # with --contention on: a flow in the fabric (False: a replayed job done at submission)


class _Lane:
    """One CUDA stream of transfers, each starting when the previous ends."""

    def __init__(self) -> None:
        self.queue: deque[_Transfer] = deque()
        self.free_ns = 0

    def finished_by(self, t: int, times=None) -> list[_Transfer]:
        out = []
        while self.queue and (times(self.queue[0])[1] if times else self.queue[0].end_ns) <= t:
            out.append(self.queue.popleft())
        return out


class SimOffloadWorker:
    """Stands in for OffloadingConnectorWorker and its CPU OffloadingWorker.
    Called by: SimWorker.execute_model (pre_forward, post_forward),
    Coordinator (next_end, deliverable). Calls: OffloadLink."""

    metadata_type = OffloadingConnectorMetadata
    polls_at_step_end = POLLS_AT_STEP_END
    finished_sending: frozenset = frozenset()  # vLLM's offloading tracks its stores by job, not by request

    def __init__(self, link: OffloadLink, block_bytes: int, replay_done_ns: dict[int, int] | None = None, net=None,
                 replay_same_step=None):
        self.link = link
        self.block_bytes = block_bytes
        self.replay_done_ns = replay_done_ns or {}
        self.replay_same_step = replay_same_step
        # With --contention on, ``net`` (augur.sim.fabric.Net) carries the transfers: each lane is a FIFO
        # stream of flows through the engine's PCIe links, root complex and host memory, sharing their
        # bandwidth with every other flow there. Without it a transfer takes link.transfer_ns alone.
        self.net = net
        self.stores, self.loads, self.sync_loads = _Lane(), _Lane(), _Lane()
        self._deferred_stores: list[tuple[int, TransferJob]] = []
        self._inflight: dict[int, _Transfer] = {}  # submitted, unreported job -> transfer
        self._loads_submitted = False
        self.job_ns: list[tuple[bool, int]] = []  # (is a load, duration) of every reported transfer (diagnostic)
        self._uncommitted: OffloadingConnectorMetadata | None = None

    def pre_forward(self, meta: OffloadingConnectorMetadata, now_ns: int, gpu_free_ns: int) -> int:
        """Hooks before the forward (handle_preemptions, sync start_load_kv).
        Returns when the forward can be launched."""
        flush = meta.jobs_to_flush or set()
        self._deferred_stores += [(jid, job) for jid, job in meta.store_jobs.items() if jid in flush]
        for jid, job in self._deferred_stores:
            self._submit(self.stores, jid, job, None, max(now_ns, gpu_free_ns))
        self._deferred_stores = []
        ready = max([now_ns] + [self._times(self._inflight[j])[1] for j in flush if j in self._inflight])
        self._loads_submitted = any(job.sync for job in meta.load_jobs.values())
        if self._loads_submitted:
            waits = self._submit_loads(meta, max(ready, gpu_free_ns))
            ready = max([ready] + waits)
        return ready

    def post_forward(self, meta: OffloadingConnectorMetadata, forward_end_ns: int | None, poll_ns: int):
        """Hooks after the forward (async start_load_kv, wait_for_save,
        get_finished). Returns (finished_recving, worker metadata or None).
        With forward_end_ns None (a data-parallel round, whose duration is
        not known until every rank has stepped) the loads still to be
        submitted wait for ``commit_loads``; what the poll reports does not
        depend on them."""
        if not self._loads_submitted:
            if forward_end_ns is None:
                self._uncommitted = meta
            else:
                self._submit_loads(meta, forward_end_ns)
        flush = meta.jobs_to_flush or set()
        self._deferred_stores += [(jid, job) for jid, job in meta.store_jobs.items() if jid not in flush]
        done = (self.stores.finished_by(poll_ns, self._times) + self.loads.finished_by(poll_ns, self._times)
                + self.sync_loads.finished_by(poll_ns, self._times))
        if not done:
            return set(), None
        out = OffloadingWorkerMetadata()
        finished_recving = set()
        for t in done:
            del self._inflight[t.job_id]
            start, end = self._times(t)
            out.mark_completed(t.job_id)
            stats = out.transfer_stats.load if t.is_load else out.transfer_stats.store
            stats.record(t.nbytes, (end - start) / 1e9)
            self.job_ns.append((t.is_load, end - start))
            if t.req_id is not None:
                finished_recving.add(t.req_id)
        return finished_recving, out

    @property
    def stores_left(self) -> bool:
        """Stores wait for the engine's next step. Called by: Coordinator._sleep_after_empty_step."""
        return bool(self._deferred_stores)

    def engine_finished(self, request_ids) -> None:
        return None

    def commit_loads(self, forward_end_ns: int) -> None:
        """Submit the loads post_forward held back, behind a forward ending at forward_end_ns."""
        meta, self._uncommitted = self._uncommitted, None
        if meta is not None:
            self._submit_loads(meta, forward_end_ns)

    def next_end(self) -> int | None:
        """When the next submitted transfer finishes (the engine must poll then)."""
        return min((self._times(t)[1] for t in self._inflight.values()), default=None)

    def deliverable(self, now_ns: int) -> bool:
        """A transfer has finished and is waiting for the engine's next poll."""
        end = self.next_end()
        return end is not None and end <= now_ns

    def _submit_loads(self, meta: OffloadingConnectorMetadata, after_ns: int) -> list[int]:
        """Submit every load; returns the sync ones' end times (the step waits for them)."""
        waits = []
        for jid, job in meta.load_jobs.items():
            if job.sync:
                waits.append(self._submit(self.sync_loads, jid, job, None, after_ns))
            else:
                self._submit(self.loads, jid, job, job.req_id, after_ns)
        return waits

    def _times(self, t: _Transfer) -> tuple[int, int]:
        """(start, end) of a transfer: exact, or in the fabric the end it has now (projected while it runs)."""
        if self.net is None or not t.in_fabric:
            return t.start_ns, t.end_ns
        return self.net.fabric.info(("offload", self.net.engine_id, t.job_id))

    def _submit(self, lane: _Lane, jid: int, job: TransferJob, req_id: str | None, after_ns: int) -> int:
        gpu = job.src_spec if isinstance(job.src_spec, GPULoadStoreSpec) else job.dst_spec
        nbytes = len(gpu.block_ids) * self.block_bytes
        done = self.replay_done_ns.get(jid)
        same_step = done is not None and self.replay_same_step is not None and self.replay_same_step(jid)
        if same_step or (done is not None and done < after_ns):
            # The logged worker reported it in this step (done at its start, so this step's poll reports it), or at a poll
            # that comes, on this clock, before the work it queues behind is over: its CPU polled later than the log's
            # step start says. The log decides.
            lane.queue.append(_Transfer(jid, req_id, lane is not self.stores, nbytes, done, done, in_fabric=False))
            self._inflight[jid] = lane.queue[-1]
            return done
        if self.net is not None:
            is_load = lane is not self.stores
            lane_name = "stores" if lane is self.stores else ("loads" if lane is self.loads else "sync_loads")
            self.net.fabric.submit(("offload", self.net.engine_id, jid), ("offload", self.net.engine_id, lane_name),
                                   self.net.load_path() if is_load else self.net.store_path(), nbytes, after_ns,
                                   self.link.latency_ns, forced_end=self.replay_done_ns.get(jid))
            t = _Transfer(jid, req_id, is_load, nbytes, 0, 0)
            lane.queue.append(t)
            self._inflight[jid] = t
            return self._times(t)[1]
        start = max(after_ns, lane.free_ns)
        end = start + self.link.transfer_ns(nbytes)
        if jid in self.replay_done_ns:
            end = max(start, self.replay_done_ns[jid])  # earlier only behind a transfer of its lane still under way
        lane.free_ns = end
        lane.queue.append(_Transfer(jid, req_id, lane is not self.stores, nbytes, start, end))
        self._inflight[jid] = lane.queue[-1]
        return end
