"""Where vLLM 0.33 and 0.36 differ in the interfaces augur plugs into. The rest of augur is the same for both.

Nothing here decides anything: each function asks the installed vLLM's own code, by the name it has there. Found by what
the installed vLLM has, not by its version number, so a release candidate or a source build lands on the right side.
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from vllm.config import CUDAGraphMode
from vllm.v1 import kv_cache_interface as _kv
from vllm.v1.outputs import ModelRunnerOutput

# 0.36: a layer answers with a KVCacheLayerConfig (its manager, that manager's policy, and the tensor layout), where 0.33
# had one spec class per kind of attention.
LAYER_CONFIGS = hasattr(_kv, "KVCacheLayerConfig")

# Since 0.34 vLLM keeps a request's token ids in a 32-bit buffer.
INT32_TOKENS = importlib.util.find_spec("vllm.v1.token_buffer") is not None

try:
    from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher
except ImportError:
    CudagraphDispatcher = None  # 0.36 has only the V2 runner's CudaGraphManager


class _GraphManager:
    """vLLM 0.36's CudaGraphManager, which holds the dispatch tables, asked the way CudagraphDispatcher is."""

    def __init__(self, vllm_config, query_len: int) -> None:
        import torch
        from vllm.v1.worker.gpu import cudagraph_utils
        mode = vllm_config.compilation_config.cudagraph_mode or CUDAGraphMode.NONE
        lens = vllm_config.get_decode_cudagraph_query_lens(query_len)
        one_rank = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        no_gpu = SimpleNamespace(get_global_graph_pool=lambda: None)
        with patch.object(cudagraph_utils, "get_pp_group", return_value=one_rank), \
                patch.object(cudagraph_utils, "current_platform", no_gpu):
            self.manager = cudagraph_utils.CudaGraphManager(vllm_config, torch.device("cpu"), mode, lens)
        self.manager._graphs_captured = True  # dispatch only reads the tables
        self.query_len = query_len

    def dispatch(self, num_tokens: int, uniform_decode: bool = False, valid_modes=None):
        q = self.query_len if uniform_decode else None
        # Fewer requests than tokens always fit a graph of num_tokens; uniform decode graphs are sized in requests.
        desc = self.manager.dispatch(num_reqs=-(-num_tokens // q) if q else 1, num_tokens=num_tokens,
                                     uniform_token_count=q, num_active_loras=0)
        if valid_modes is not None and desc.cg_mode not in valid_modes:
            desc = SimpleNamespace(cg_mode=CUDAGraphMode.NONE, num_tokens=num_tokens)
        return desc.cg_mode, desc


def graph_dispatcher(vllm_config, query_len: int):
    """vLLM's own choice of the CUDA graph a batch runs in, and so of how far it is padded: an object with
    ``dispatch(num_tokens, uniform_decode, valid_modes) -> (mode, descriptor)``. Called by: SimWorker, stepcheck."""
    if CudagraphDispatcher is None:
        return _GraphManager(vllm_config, query_len)
    mode = vllm_config.compilation_config.cudagraph_mode or CUDAGraphMode.NONE
    d = CudagraphDispatcher(vllm_config)
    try:
        d.initialize_cudagraph_keys(mode, uniform_decode_query_len=query_len)
    except AssertionError:
        # A query length that does not divide the capture sizes (k = 2, 4, 5 ...): vLLM's v1 runner rounds the
        # sizes up to multiples of it (CompilationConfig.adjust_cudagraph_sizes_for_spec_decode).
        vllm_config.compilation_config.adjust_cudagraph_sizes_for_spec_decode(query_len)
        d = CudagraphDispatcher(vllm_config)
        d.initialize_cudagraph_keys(mode, uniform_decode_query_len=query_len)
    return d


def engine_core(vllm_config):
    """An EngineCore over augur's executor, collecting no statistics. Called by: SimEngine.__init__."""
    from vllm.v1.engine.core import EngineCore
    stats = "collect_stats" if LAYER_CONFIGS else "log_stats"
    return EngineCore(vllm_config, executor_class=vllm_config.parallel_config.distributed_executor_backend, **{stats: False})


def received_by_engine(sampling_params) -> None:
    """What sending a request to a real server's engine process does to its sampling parameters: they are built again from
    their fields. 0.36 collects the stop tokens then, the generation config's among them. Called by: SimEngine.add."""
    if hasattr(sampling_params, "_stop_token_ids_set"):
        sampling_params.__post_init__()


def token_ids_as_vllm(ids):
    """``ids`` in the type vLLM's Request holds them in: a block's hash depends on it. Called by: SimEngine.block_hasher."""
    if not INT32_TOKENS:
        return list(ids)
    from vllm.v1.token_buffer import TokenBuffer
    return TokenBuffer(ids)


_INDEXED_OUTPUT = "req_id_to_index" in ModelRunnerOutput.__dataclass_fields__  # gone since 0.34


def spec_of(layer):
    """The tensor layout (block size, bytes) of a layer's KV cache. Called by: whoever reads layer_kv_specs."""
    return layer.spec if LAYER_CONFIGS else layer


def is_full_attention(layer) -> bool:
    """Whether a layer keeps every token's KV (no window, no state space). Called by: draft.draft_kv_spec."""
    if LAYER_CONFIGS:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        return layer.manager_cls is FullAttentionManager
    return type(layer) is _kv.FullAttentionSpec


def with_heads(layer, num_kv_heads: int, head_size: int):
    """A full-attention layer like ``layer`` with another head layout: a drafter's. Called by: draft.draft_kv_spec."""
    if not LAYER_CONFIGS:
        return _kv.FullAttentionSpec(block_size=layer.block_size, num_kv_heads=num_kv_heads, head_size=head_size,
                                     dtype=layer.dtype)
    spec = replace(layer.spec, num_kv_heads=num_kv_heads, head_size=head_size, head_size_v=head_size)
    return replace(layer, spec=spec, is_draft=True)


def model_output(req_ids: list[str], sampled: list[list[int]], kv_connector_output) -> ModelRunnerOutput:
    """A step's output as the scheduler reads it. Called by: SimWorker.execute_model."""
    index = {"req_id_to_index": {r: i for i, r in enumerate(req_ids)}} if _INDEXED_OUTPUT else {}
    return ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled, kv_connector_output=kv_connector_output, **index)
