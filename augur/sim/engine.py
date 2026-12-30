"""SimEngine: one unmodified vLLM ``EngineCore`` whose executor is augur's
``SimExecutor`` (no GPU, no model weights). The coordinator drives it."""

from __future__ import annotations

import os
import time
from array import array
from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

from vllm.config.kv_events import KVEventsConfig
from vllm.engine import arg_utils
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import RequestOutputKind, SamplingParams, StructuredOutputsParams
from vllm.usage.usage_lib import UsageContext
from vllm.v1.engine import EngineCoreRequest

from augur.cost import CostModel
from augur.sim.executor import SimContext, SimHardware, make_sim_executor
from augur.sim.grammar import StructuredOutputsError
from augur.sim.offload import OffloadLink, SimOffloadWorker
from augur.sim.tiers import GIB, TierSpec, register_clock
from augur.sim.vllm_compat import engine_core, received_by_engine, token_ids_as_vllm
from augur.trace.workload import Call, call_id

# The engine inside a synchronous step (for the step log's clock).
_stepping: list = [None]


@dataclass
class EngineSpec:
    model_dir: str
    model_name: str
    kv_cache_bytes: int
    max_model_len: int | None = None
    max_num_batched_tokens: int | None = None
    max_num_seqs: int | None = None
    block_size: int | None = None  # None: vLLM's default
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    tensor_parallel_size: int = 1
    dtype: str = "bfloat16"
    enforce_eager: bool = False  # vLLM's default: CUDA graphs on, so steps are padded
    scheduler_cls: str | type | None = None  # e.g. augur.verify.hooks.LoggingScheduler
    scheduling_policy: str = "fcfs"  # vLLM's SchedulerConfig.policy: fcfs | priority
    kv_cache_dtype: str = "auto"  # vLLM's cache dtype: auto (the model's) | fp8 | fp8_e4m3 | fp8_e5m2
    num_gpu_blocks: int | None = None  # vLLM's num_gpu_blocks_override (match a real run's KV cache)
    kv_role: str | None = None  # "kv_producer" (prefill) / "kv_consumer" (decode) for PD
    data_parallel_size: int = 1  # >1: this engine is one rank of a DP group (lockstep rounds)
    data_parallel_rank: int = 0
    enable_expert_parallel: bool = False
    async_scheduling: bool = False  # vLLM 0.33's default is True
    speculative: dict | None = None  # vLLM speculative_config, e.g. {"method": "ngram", "num_speculative_tokens": 3}
    spec_accept_rate: float = 0.0
    spec_rate_only: bool = False
    kv_offload_gib: float | None = None  # vLLM --kv-offloading-size: CPU tier for the KV cache (native connector)
    kv_offload_link: OffloadLink | None = None  # GPU <-> CPU transfer cost (required with kv_offload_gib)
    kv_offload_extra: dict | None = None  # merged into the OffloadingConnector's kv_connector_extra_config (e.g. eviction_policy)
    kv_offload_tiers: tuple[TierSpec, ...] = ()  # secondary tiers behind the CPU one, in order (vLLM tiering)
    hbm_gb: float | None = None  # simulated GPU memory: unset batch limits are `vllm serve`'s for this GPU
    hardware: str = ""  # simulated GPU's name, which vLLM's batch defaults also look at
    step_log_tag: bool = False  # --step-log-vllm with several engines: this engine's log is <path>.e<id>.<pid>.jsonl
    structured_tokenizer: str | None = None  # a model name or directory: serve structured outputs (vLLM's xgrammar path) with its tokenizer
    lmcache: object | None = None  # augur.sim.lmcache.LMCacheSpec: LMCache's connector and CPU cache; its link is kv_offload_link
    kv_events: bool = False  # publish vLLM's KV cache events (BlockStored / BlockRemoved) to this engine's in-process queue


def _tokenizer_dir(name: str) -> str:
    """The local directory of a tokenizer (and generation config): a directory as given, else a model in the local
    Hugging Face cache (never downloaded). Called by: SimEngine.__init__."""
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(name, local_files_only=True)
    except Exception as e:
        raise StructuredOutputsError(f"structured outputs need the tokenizer of {name!r}, which is not in the local Hugging Face "
                         f"cache: pass --tokenizer DIR with a local copy ({type(e).__name__})") from e


class _GrammarFuture(Future):
    """A compiled grammar that the scheduler sees as done once the virtual clock has reached ``ready_ns``: vLLM's
    compile is asynchronous and requests wait in WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR until it ends."""

    ready_ns = 0
    ctx = None

    def done(self) -> bool:
        return super().done() and self.ctx.now_ns >= self.ready_ns


class _CompilePool:
    """In place of the StructuredOutputManager's thread pool: compiles on the host at once (xgrammar, vLLM's own
    backend) and holds the result back until the cost model's compile time has passed on the virtual clock."""

    def __init__(self, engine: "SimEngine") -> None:
        self.engine = engine

    def submit(self, fn, request, *args) -> Future:
        f = _GrammarFuture()
        f.ctx = self.engine.ctx
        f.ready_ns = self.engine.grammar_ready_ns(request)
        try:
            f.set_result(fn(request, *args))
        except Exception as e:  # vLLM fails only this request, from the future
            f.set_exception(e)
        return f

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        return None


def _simulated_gpu_batch_defaults(hardware: str, hbm_gb: float):
    """vLLM's own batch-limit table, read for the simulated GPU instead of the
    machine augur runs on. Called by: SimEngine.__init__, default_batch_limits."""
    name = hardware.lower()
    gpu = SimpleNamespace(get_device_total_memory=lambda: int(hbm_gb * GIB), get_device_name=lambda: name,
                          is_device_capability=lambda capability: "gb10" in name,
                          is_tpu=lambda: False, is_cpu=lambda: False)

    def defaults(world_size: int):
        with patch.object(arg_utils, "current_platform", gpu):
            return EngineArgs.get_batch_defaults(world_size)
    return defaults


def default_batch_limits(hardware: str, hbm_gb: float) -> tuple[int, int]:
    """(max_num_batched_tokens, max_num_seqs) that `vllm serve` picks for the simulated GPU."""
    tokens, seqs = _simulated_gpu_batch_defaults(hardware, hbm_gb)(1)
    return tokens[UsageContext.OPENAI_API_SERVER], seqs[UsageContext.OPENAI_API_SERVER]


class SimEngine:
    def __init__(self, engine_id: int, spec: EngineSpec, cost: CostModel, net=None, lmcache_server=None):
        self.engine_id = engine_id
        self.spec = spec
        self.ctx = SimContext(cost=cost, hardware=SimHardware(kv_cache_bytes=spec.kv_cache_bytes))
        self.ctx.net = net  # --contention on: this engine's paths through the shared transfer fabric
        # Secondary tiers are built inside vLLM from plain config: they find
        # this engine's clock by key.
        clock_key = f"augur-{engine_id}-{id(self.ctx)}"
        register_clock(clock_key, self.ctx)
        # vLLM's --kv-offloading-size would replace the connector config, so with
        # tiers or PD (a MultiConnector) augur builds the offload connector itself.
        tiered = bool(spec.kv_offload_tiers) or (bool(spec.kv_offload_gib) and spec.kv_role is not None)
        tok_dir = _tokenizer_dir(spec.structured_tokenizer) if spec.structured_tokenizer else None
        args = EngineArgs(
            model=spec.model_dir,
            served_model_name=spec.model_name,
            skip_tokenizer_init=spec.structured_tokenizer is None,
            **({"tokenizer": tok_dir, "generation_config": tok_dir} if tok_dir else {}),
            enforce_eager=spec.enforce_eager,
            dtype=spec.dtype,
            max_model_len=spec.max_model_len,
            max_num_batched_tokens=spec.max_num_batched_tokens,
            max_num_seqs=spec.max_num_seqs,
            block_size=spec.block_size,
            enable_prefix_caching=spec.enable_prefix_caching,
            enable_chunked_prefill=spec.enable_chunked_prefill,
            async_scheduling=spec.async_scheduling,
            scheduler_cls=spec.scheduler_cls,
            scheduling_policy=spec.scheduling_policy,
            kv_cache_dtype=spec.kv_cache_dtype,
            num_gpu_blocks_override=spec.num_gpu_blocks,
            speculative_config=spec.speculative,
            distributed_executor_backend=make_sim_executor(self.ctx),
            tensor_parallel_size=spec.tensor_parallel_size,
            kv_transfer_config=self._kv_transfer_config(engine_id, spec, clock_key),
            kv_events_config=(KVEventsConfig(enable_kv_cache_events=True, publisher="null")
                              if spec.kv_events else None),
            data_parallel_size=spec.data_parallel_size,
            data_parallel_rank=spec.data_parallel_rank if spec.data_parallel_size > 1 else None,
            enable_expert_parallel=spec.enable_expert_parallel,
            # Tiered offload configures the connector itself (above), as vLLM's
            # --kv-offloading-size cannot name secondary tiers.
            kv_offloading_size=None if tiered else spec.kv_offload_gib,
            kv_offloading_backend="native",
            # 0.36 would size the cache from the memory it measures after warming up: augur gives it the size.
            **({"enable_extensible_kv_cache": False} if hasattr(EngineArgs, "enable_extensible_kv_cache") else {}),
        )
        self.ctx.defer_cost = spec.data_parallel_size > 1
        if spec.speculative:
            self.ctx.spec_k = int(spec.speculative["num_speculative_tokens"])
            self.ctx.spec_accept_rate = spec.spec_accept_rate
            self.ctx.spec_rate_only = spec.spec_rate_only
        usage_context = None
        if spec.hbm_gb is not None:
            args.get_batch_defaults = _simulated_gpu_batch_defaults(spec.hardware, spec.hbm_gb)
            usage_context = UsageContext.OPENAI_API_SERVER  # what `vllm serve` passes
        self.vllm_config = args.create_engine_config(usage_context=usage_context)
        from augur.verify import hooks as vllm_hooks
        vllm_hooks.NEXT_ENGINE_TAG = engine_id if spec.step_log_tag else None
        lmcache_client = None
        if lmcache_server is not None:
            from augur.sim.lmcache import ReplayClient
            lmcache_client = ReplayClient(lmcache_server, cost) if hasattr(cost, "lookups") else lmcache_server.client()
        connecting = nullcontext()
        if lmcache_client is not None:
            from augur.sim.lmcache import SimLMCacheWorker, clients_from
            connecting = clients_from(lmcache_client)
        with connecting:
            self.core = engine_core(self.vllm_config)
        self.max_model_len = self.vllm_config.model_config.max_model_len
        sc = self.vllm_config.speculative_config
        if sc is not None and sc.method in ("eagle", "eagle3", "mtp") and not hasattr(cost, "durations"):
            # A replayed run's step durations already hold the drafter's time.
            from augur.sim.draft import DraftCost, draft_layer_count
            pc, mc = self.vllm_config.parallel_config, self.vllm_config.model_config
            self.ctx.drafter = DraftCost(cost, sc.method, int(sc.num_speculative_tokens),
                                         draft_layer_count(self.vllm_config), mc.get_num_layers(pc))
        self.on_grammar_ready = None  # set by the coordinator: called with the virtual time a grammar compile ends
        self._add_ns = 0
        self._compiled: dict = {}  # grammar key -> when its compile ends (xgrammar's compiler caches the result)
        self._generation_config = None
        if spec.structured_tokenizer:
            self.core.structured_output_manager.executor = _CompilePool(self)
            self._generation_config = self.vllm_config.model_config.try_get_generation_config()
        self.kv_event_queue: list = []
        if spec.kv_events:
            # vLLM's scheduler publishes each step's events (its block pool's, and
            # the offload connector's CPU-tier ones) to its publisher: take them
            # in process instead of over ZeroMQ.
            self.core.scheduler.kv_event_publisher = _QueuePublisher(self.kv_event_queue)
        if spec.kv_offload_gib:
            # The connector's scheduler half is vLLM's; this is its worker half.
            # kv_block_bytes was set while EngineCore sized the KV cache.
            self.ctx.offload = SimOffloadWorker(spec.kv_offload_link, self.ctx.kv_block_bytes,
                                                replay_done_ns=getattr(cost, "kv_done", None), net=net,
                                                replay_same_step=getattr(cost, "reported_this_step", None))
        if lmcache_client is not None:
            # As above: the connector's scheduler half is LMCache's, this is its worker half and the server's copies.
            lmcache_client.bytes_per_token = self.ctx.kv_block_bytes * spec.tensor_parallel_size // self.vllm_config.cache_config.block_size
            self.ctx.offload = SimLMCacheWorker(lmcache_client, spec.kv_offload_link, spec.tensor_parallel_size)
        self.lmcache_server = lmcache_server
        self.busy = False
        self.admitting = 0  # calls routed here that are still in the API server (--frontend-latency-ms)
        self.xfer_wake_at: int | None = None  # offload: the poll already queued for a finishing transfer
        self.last_progress_ns = 0  # last step that scheduled tokens, or when work arrived at an idle engine
        self.async_sched = self.core.batch_queue is not None
        self.ctx.async_cpu = self.async_sched
        self.gpu_free_at = 0  # async: when the GPU stream finishes its queued batches
        self.batch_finish: "deque[int]" = deque()  # async: finish time per queued batch, FIFO
        self.batch_reports: "deque[bool]" = deque()  # async: per queued batch, its KV connector worker reported something
        self.stepped_at: tuple[int, int] = (-1, 0)  # sync: the instant of its last step, and how many it took then
        self.batch_ran: deque[bool] = deque()  # and whether it computed anything
        self.sched_cpu_s = 0.0
        self.steps = 0
        # Only for --lss-idle-quantum (diagnostic): when this engine went idle,
        # and the wake-up already queued.
        self.idle_since: int | None = None
        self.wake_at: int | None = None
        self.asleep_until = 0  # its loop sleeps after some empty steps (Coordinator._sleep_after_empty_step)
        self.step_log: list[tuple] | None = None  # (start_ns, dur_ns, total, prefill_tokens, n_decode, n_prefill)

    def block_hasher(self, token_ids, earlier: tuple | None = None) -> tuple[list, tuple | None]:
        """The prompt's block hashes as this engine's KV events name them: vLLM's own request block hasher
        (chained, over full blocks). Empty when prefix caching is off. Also returns what to pass as ``earlier`` with a
        later prompt of the same session: if that one starts with this one's blocks, only the rest is hashed.
        Called by: router.KvAware."""
        hasher = self.core.request_block_hasher
        if hasher is None:
            return [], None
        from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash
        ids, width = token_ids_as_vllm(token_ids), 8 * self.vllm_config.cache_config.block_size
        raw = array("Q", token_ids).tobytes()
        known, chain = [], []
        if earlier is not None:
            names, start, last = earlier
            if len(raw) >= len(names) * width and hash(raw[:len(names) * width]) == start:
                known, chain = list(names), [last] * len(names)  # vLLM reads how many there are, and the last one
        req = SimpleNamespace(all_token_ids=ids, _all_token_ids=ids, num_tokens=len(token_ids), block_hashes=chain,
                              mm_features=None, lora_request=None, cache_salt=None, prompt_embeds=None)
        fresh = hasher(req)
        last = fresh[-1] if fresh else chain[-1] if chain else None
        known += [maybe_convert_block_hash(h) for h in fresh]
        if not known or len(known) != len(raw) // width:
            return known, None
        # vLLM's default names are 64-bit integers: as arrays, those of 51,200 sessions fit in memory
        names = array("Q", known) if isinstance(known[0], int) else known
        return known, (names, hash(raw[:len(known) * width]), last)

    def take_kv_events(self) -> list:
        """The KV events vLLM published since the last call, in order. Called by: Coordinator._on_step_done."""
        out = self.kv_event_queue[:]
        self.kv_event_queue.clear()
        return out

    @staticmethod
    def _kv_transfer_config(engine_id: int, spec: EngineSpec, clock_key: str):
        from vllm.config import KVTransferConfig
        if spec.lmcache is not None:
            from augur.sim.lmcache import connector_config
            return KVTransferConfig(**connector_config(spec.lmcache))
        offload = None
        if spec.kv_offload_tiers:
            # vLLM's OffloadingConnector with its tiering spec (augur's variant:
            # no /dev/shm buffer) and augur's simulated secondary tiers.
            extra = {"cpu_bytes_to_use": int(spec.kv_offload_gib * GIB),
                     "spec_name": "SimTieringOffloadingSpec", "spec_module_path": "augur.sim.tiers",
                     "secondary_tiers": [t.tier_config(clock_key, engine_id, f"pool-{id(spec)}") for t in spec.kv_offload_tiers]}
            offload = {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"}
        elif spec.kv_offload_gib and spec.kv_role is not None:
            extra = {"cpu_bytes_to_use": int(spec.kv_offload_gib * GIB)}
            offload = {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"}
        if offload is not None:
            if spec.kv_events:
                extra["self_describing_kv_events"] = True  # CPU-tier events carry every block hash
            extra.update(spec.kv_offload_extra or {})
            offload["kv_connector_extra_config"] = extra
        # vLLM's real NIXL connector; only its scheduler half is built (our
        # executor stands in for the worker half and never loads NIXL).
        nixl = None
        if spec.kv_role is not None:
            nixl = {"kv_connector": "SimNixlConnector", "kv_connector_module_path": "augur.sim.nixl",
                    "kv_role": spec.kv_role}
        if offload is not None and nixl is not None:
            # PD + offload: vLLM's MultiConnector runs both. It loads a request from the
            # first connector that has its tokens (NIXL's remote KV, else the CPU tier)
            # and saves to all.
            return KVTransferConfig(kv_connector="MultiConnector", kv_role=spec.kv_role,
                                    engine_id=f"augur-{engine_id}",
                                    kv_connector_extra_config={"connectors": [nixl, offload]})
        if offload is not None:
            return KVTransferConfig(**offload)
        if nixl is not None:
            return KVTransferConfig(**nixl, engine_id=f"augur-{engine_id}")
        if spec.kv_offload_gib and spec.kv_offload_extra:
            # vLLM's --kv-offloading-size fills in the connector and its size; this adds to its extra config, as
            # `--kv-transfer-config {"kv_connector_extra_config": ...}` does on a real server.
            return KVTransferConfig(kv_connector_extra_config=dict(spec.kv_offload_extra))
        return None

    @property
    def vllm_engine_id(self) -> str:
        return f"augur-{self.engine_id}"

    def load(self) -> int:
        """Calls routed here and not finished, as a router in front counts them: vLLM's own running and waiting ones
        (those holding or waiting for KV from a connector too) and those still in the API server."""
        return sum(self.core.scheduler.get_request_counts()) + self.admitting

    def grammar_ready_ns(self, request) -> int:
        """When the pool finishes compiling this request's grammar. A replay of a real run takes it from the log (the
        request's first schedule); else the cost model: a grammar's first compile takes ``grammar_compile_ns``, a
        repeat finds it in xgrammar's cache (``grammar_hit_ns``, and not before the first compile ends), and the very
        first grammar also builds the backend's tokenizer tables (``grammar_init_ns``). Called by: _CompilePool."""
        ctx, key = self.ctx, request.structured_output_request.structured_output_key
        logged = getattr(ctx.cost, "first_sched_ns", {}).get(call_id(request.request_id))
        if logged is not None:
            ready = logged
        elif key in self._compiled:
            ready = max(self._add_ns + ctx.grammar_hit_ns, self._compiled[key])
        else:
            ready = self._add_ns + ctx.grammar_compile_ns + (0 if self._compiled else ctx.grammar_init_ns)
        self._compiled.setdefault(key, ready)
        if ready > self._add_ns and self.on_grammar_ready is not None:
            self.on_grammar_ready(ready)
        return ready

    def add(self, call: Call, now_ns: int, request_id: str | None = None, max_tokens: int | None = None,
            kv_transfer_params: dict | None = None) -> None:
        n = call.output_toks if max_tokens is None else max_tokens
        extra = {"extra_args": {"kv_transfer_params": kv_transfer_params} if kv_transfer_params else None}
        if call.structured is None:
            sp = SamplingParams(max_tokens=n, ignore_eos=True, min_tokens=n,
                                output_kind=RequestOutputKind.DELTA, detokenize=False, **extra)
        else:
            # As a real server: the call ends at the grammar's stop token or max_tokens, whichever is first.
            mgr = self.core.structured_output_manager
            if self._generation_config is None:
                raise StructuredOutputsError(f"{call.call_id} asks for structured outputs: run with --structured-outputs")
            sp = SamplingParams(max_tokens=n, output_kind=RequestOutputKind.DELTA, detokenize=False,
                                structured_outputs=StructuredOutputsParams(**call.structured), **extra)
            sp.verify(self.vllm_config.model_config, self.vllm_config.speculative_config,
                      self.vllm_config.structured_outputs_config, mgr.tokenizer)
            sp.update_from_generation_config(self._generation_config, mgr.tokenizer.eos_token_id)
            received_by_engine(sp)
        rid = request_id or call.call_id
        if not self.core.scheduler.get_num_unfinished_requests():
            self.last_progress_ns = now_ns
        req = EngineCoreRequest(
            request_id=rid, prompt_token_ids=call.prompt_ids, mm_features=None,
            sampling_params=sp, pooling_params=None, arrival_time=now_ns / 1e9 if call.arrival_time is None else call.arrival_time,
            lora_request=None, cache_salt=None, data_parallel_rank=None, priority=call.priority,
        )
        self.ctx.output_ids[rid] = call.output_ids
        self._add_ns = now_ns
        if call.recorded:
            self.ctx.recorded.add(rid)
        r, wave = self.core.preprocess_add_request(req)
        self.core.add_request(r, wave)

    def abort(self, request_id: str) -> None:
        """The client of this request is gone: vLLM's own abort (EngineCore.abort_requests, the ABORT message of a real
        server). Called by: Coordinator._on_abort."""
        self.core.abort_requests([request_id])
        self.ctx.output_ids.pop(request_id, None)
        self.ctx.recorded.discard(request_id)

    def step(self):
        _stepping[0] = self
        t0 = time.perf_counter()
        outputs, executed = self.core.step()
        self.core.post_step(executed)  # as vLLM's busy loop: hands draft tokens to the scheduler
        self.ctx.launches.clear()
        self.sched_cpu_s += time.perf_counter() - t0
        self.steps += 1
        return outputs, executed, self.ctx.last_step_ns


class _QueuePublisher:
    """Stands in for vLLM's KV event publisher: each batch's events land in a list."""

    def __init__(self, queue: list) -> None:
        self.queue = queue

    def publish(self, batch) -> None:
        self.queue.extend(batch.events)

    def shutdown(self) -> None:
        return None

    def get_publisher_config(self):
        return None
