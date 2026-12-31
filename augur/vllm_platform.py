"""vLLM's platform on a machine with no GPU, or none whose driver works.

vLLM looks for a device when it is first used and, finding none, settles on a platform with no device type, on which not
even its configuration can be built. The engines augur runs are GPU engines, so there it gets vLLM's own CUDA platform,
answering for one GPU instead of asking a driver. With a GPU present nothing changes. Must run before any vLLM module
binds ``current_platform``: ``augur.sim`` and ``augur.verify`` call it when they are first imported.
"""

from __future__ import annotations

import ctypes
import os
import platform
import struct
import sys
from unittest.mock import patch

# What vLLM asks a device while it configures an engine: an RTX 4060 Ti 16 GB, the GPU augur is checked on. The
# simulated GPU's own memory and name are passed where they matter (SimEngine: KV cache size, batch limits).
CAPABILITY = (8, 9)
NAME = "NVIDIA GeForce RTX 4060 Ti"
MEMORY = 16 * 1024**3
# What vLLM's compiled libraries take from the NVIDIA driver's libcuda (0.33 and 0.36: readelf, nm -D)
LIBCUDA = ("cuGetProcAddress_v2", "cuPointerGetAttribute", "cuTensorMapEncodeTiled")
# return 100 (CUDA_ERROR_NO_DEVICE), and the ELF machine number
NO_DEVICE = {"x86_64": (bytes.fromhex("b864000000c3"), 62), "aarch64": (bytes.fromhex("800c8052c0035fd6"), 183)}


def _stand_in_libcuda() -> bytes:
    """A shared library called libcuda.so.1 whose functions, LIBCUDA, all answer "no device". One segment: ELF header,
    program headers, symbol hash table, symbols, strings, dynamic section, code. Called by: _load_without_driver."""
    code, machine = NO_DEVICE[platform.machine()]
    names = [n.encode() for n in LIBCUDA]
    strings = b"\0" + b"\0".join([b"libcuda.so.1", *names]) + b"\0"
    n = len(names) + 1  # symbol 0 is the empty one
    hash_at = 64 + 3 * 56
    hashes = struct.pack(f"<{3 + n}I", 1, n, 1, *[(i + 1) % n for i in range(n)])  # one bucket, a chain through all
    symbols_at = (hash_at + len(hashes) + 7) & ~7
    strings_at = symbols_at + 24 * n
    dynamic_at = (strings_at + len(strings) + 7) & ~7
    entries = [(14, 1), (4, hash_at), (5, strings_at), (6, symbols_at), (10, len(strings)), (11, 24), (0, 0)]
    code_at = dynamic_at + 16 * len(entries)
    size = code_at + len(code)
    symbols = bytes(24) + b"".join(struct.pack("<IBBHQQ", strings.index(b"\0" + x + b"\0") + 1, 0x12, 0, 1, code_at, len(code))
                                   for x in names)
    header = b"\x7fELF\2\1\1" + bytes(9) + struct.pack("<HHIQQQIHHHHHH", 3, machine, 1, 0, 64, 0, 0, 64, 56, 3, 64, 0, 0)
    load = struct.pack("<IIQQQQQQ", 1, 5, 0, 0, 0, size, size, 4096)
    dynamic = struct.pack("<IIQQQQQQ", 2, 4, dynamic_at, dynamic_at, dynamic_at, 16 * len(entries), 16 * len(entries), 8)
    stack = struct.pack("<IIQQQQQQ", 0x6474E551, 6, 0, 0, 0, 0, 0, 16)  # not executable: newer glibc refuses to load it otherwise
    out = bytearray(size)
    for at, part in ((0, header + load + dynamic + stack), (hash_at, hashes), (symbols_at, symbols), (strings_at, strings),
                     (dynamic_at, b"".join(struct.pack("<QQ", *e) for e in entries)), (code_at, code)):
        out[at:at + len(part)] = part
    return bytes(out)


def _load_without_driver() -> None:
    """vLLM's compiled operations are linked against the driver's libcuda, so where no driver is installed they do not
    load, and importing vLLM's CUDA platform fails. augur computes no step and never calls them: with a stand-in
    loaded first they load, unmodified. Called by: ensure."""
    try:
        import vllm._C_stable_libtorch  # noqa: F401
    except ImportError as e:
        if "libcuda.so.1" not in str(e) or platform.machine() not in NO_DEVICE:
            return  # something else: let the import that needs it say so
        fd = os.memfd_create("libcuda.so.1")
        try:
            os.write(fd, _stand_in_libcuda())
            ctypes.CDLL(f"/proc/self/fd/{fd}")  # stays loaded; the loader matches it by the name inside
        finally:
            os.close(fd)


def ensure() -> None:
    """Give vLLM a CUDA platform if it has found none. Called by: augur.sim, augur.verify (on import)."""
    import vllm.platforms as platforms
    if not platforms.current_platform.is_unspecified():
        return
    _load_without_driver()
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
