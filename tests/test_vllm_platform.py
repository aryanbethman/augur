"""augur on a machine with no NVIDIA driver at all (a CI runner, a laptop): vLLM's compiled operations cannot load there."""

import json
import os
import struct
import subprocess
import sys

from augur.vllm_platform import _stand_in_libcuda

# What such a machine does, on any machine: vLLM finds no device, and the first library that needs libcuda does not load.
# The driver's own libcuda is not loaded yet at that point, so augur's stand-in is what vLLM's libraries then get.
NO_DRIVER = """
import sys
class NoDriver:
    def find_spec(self, name, path=None, target=None):
        if name == "vllm._C_stable_libtorch":
            sys.meta_path.remove(self)
            raise ImportError("libcuda.so.1: cannot open shared object file: No such file or directory")
sys.meta_path.insert(0, NoDriver())
import vllm.platforms
from vllm.platforms.interface import UnspecifiedPlatform
vllm.platforms.current_platform = UnspecifiedPlatform()
from augur.cli import main
code = main(sys.argv[1:])
assert "memfd:libcuda.so.1" in open("/proc/self/maps").read()
sys.exit(code)
"""


def run(prefix, workload, out):
    """The summary and the request file of a short run. Called by: the test below."""
    env = dict(os.environ, PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    p = subprocess.run([sys.executable, *prefix, "--model", "Qwen/Qwen3-1.7B", "--hardware", "RTX4060Ti", "--num-gpu-blocks", "600",
                        "--block-size", "16", "--max-model-len", "8192", "--max-num-seqs", "16", "--max-num-batched-tokens", "512",
                        "--quiet", "--workload", workload, "--output", str(out)], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)["steps"], out.read_bytes()


def test_runs_the_same_without_an_nvidia_driver(workload, tmp_path):
    assert run(["-c", NO_DRIVER], workload, tmp_path / "without.csv") == run(["-m", "augur.cli"], workload, tmp_path / "with.csv")


def test_the_stand_in_does_not_ask_for_an_executable_stack():
    """glibc 2.41 and later refuse a library that does, older ones make the stack executable: look at the headers."""
    lib = _stand_in_libcuda()
    at, size, count = struct.unpack_from("<Q", lib, 32)[0], *struct.unpack_from("<HH", lib, 54)
    flags = dict(struct.unpack_from("<II", lib, at + i * size) for i in range(count))  # segment type -> read, write, execute
    assert flags[0x6474E551] == 6  # GNU_STACK: read and write
