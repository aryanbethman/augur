"""vLLM's platform on a machine with no GPU, or none whose driver works.

vLLM looks for a device when it is first used and, finding none, settles on a platform with no device type, on which not
even its configuration can be built. The engines augur runs are GPU engines, so there it gets vLLM's own CUDA platform,
answering for one GPU instead of asking a driver. With a GPU present nothing changes. Must run before any vLLM module
binds ``current_platform``: ``augur.sim`` and ``augur.verify`` call it when they are first imported.
"""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

# What vLLM asks a device while it configures an engine: an RTX 4060 Ti 16 GB, the GPU augur is checked on. The
# simulated GPU's own memory and name are passed where they matter (SimEngine: KV cache size, batch limits).
CAPABILITY = (8, 9)
NAME = "NVIDIA GeForce RTX 4060 Ti"
MEMORY = 16 * 1024**3


def ensure() -> None:
    """Give vLLM a CUDA platform if it has found none. Called by: augur.sim, augur.verify (on import)."""
    import vllm.platforms as platforms
    if not platforms.current_platform.is_unspecified():
        return
    from vllm.platforms.cuda import NonNvmlCudaPlatform
    from vllm.platforms.interface import DeviceCapability

    class SimulatedCudaPlatform(NonNvmlCudaPlatform):
        @classmethod
        def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
            return DeviceCapability(*CAPABILITY)

        @classmethod
        def get_device_name(cls, device_id: int = 0) -> str:
            return NAME

        @classmethod
        def get_device_total_memory(cls, device_id: int = 0) -> int:
            return MEMORY

        @classmethod
        def is_fully_connected(cls, physical_device_ids: list[int]) -> bool:
            return False

    platforms.current_platform = SimulatedCudaPlatform()
    # Without Triton vLLM falls back to its V1 model runner, whose scheduling differs. Triton is installed but finds no
    # driver; vLLM accepts that when no device is visible (its own case for Ray actors starting up).
    with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
        import vllm.triton_utils
    if not vllm.triton_utils.HAS_TRITON:
        print("augur: vLLM found no usable Triton: it picks its V1 model runner, whose decisions differ from a real "
              "server's default", file=sys.stderr)
