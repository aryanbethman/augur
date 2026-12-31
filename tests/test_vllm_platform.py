"""augur on a machine with no NVIDIA driver at all (a CI runner, a laptop): vLLM's compiled operations cannot load there."""

import json
import os
import subprocess
import sys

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
