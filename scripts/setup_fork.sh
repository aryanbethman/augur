#!/usr/bin/env bash
# The LLMServingSim fork augur compares with, and prices MoE layouts it ships no tables for through (README, Setup):
# clones it, builds ASTRA-Sim, and installs what the fork's Python needs. augur itself runs without any of this.
# usage: scripts/setup_fork.sh [DIR]     (default: $AUGUR_FORK, else ~/llmss-vllm-sim-20261114, where augur looks)
#   PYTHON=...    the environment augur runs in (default: .venv/bin/python here, else python3)
#   FORK_URL, FORK_REF   another repository or branch
# Needs git, cmake, a C++17 compiler, and protobuf (Debian/Ubuntu: apt install cmake g++ protobuf-compiler libprotobuf-dev).
# Without root: conda create -p DIR -c conda-forge protobuf libprotobuf, then PATH=DIR/bin:$PATH CMAKE_PREFIX_PATH=DIR
# LD_LIBRARY_PATH=DIR/lib in front of this script.
# LMCache pins protobuf below 7, which the fork's Chakra package needs: keep the two in separate environments, or install
# protobuf 7 last (pip complains; both test suites pass).
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
dir=${1:-${AUGUR_FORK:-$HOME/llmss-vllm-sim-20261114}}
url=${FORK_URL:-https://github.com/aryanbethman/LLMServingSim.git}
ref=${FORK_REF:-feature/vllm-sim-20261114}
py=${PYTHON:-$([ -x "$repo/.venv/bin/python" ] && echo "$repo/.venv/bin/python" || command -v python3)}

for tool in git cmake c++ protoc; do
  command -v "$tool" > /dev/null || { echo "setup_fork: $tool is missing (see the top of this script)" >&2; exit 1; }
done
if [ -e "$dir" ]; then
  [ -d "$dir/workloads" ] || { echo "setup_fork: $dir exists and is not the fork" >&2; exit 1; }
  echo "setup_fork: using the checkout in $dir as it is"
else
  git clone --branch "$ref" "$url" "$dir"
  git -C "$dir" submodule update --init --recursive
fi

if command -v uv > /dev/null; then pip() { uv pip install --python "$py" "$@"; }
else pip() { "$py" -m pip install "$@"; }; fi
pip -e "$repo[llmservingsim]" "$dir/astra-sim/extern/graph_frontend/chakra"
bash "$dir/astra-sim/build/astra_analytical/build.sh"

"$py" -m augur.cost.profiles --fork "$dir" | grep -q "fork (--cost llmservingsim)" \
  || { echo "setup_fork: augur finds no profile in $dir" >&2; exit 1; }
echo "setup_fork: done. $([ "$dir" = "$HOME/llmss-vllm-sim-20261114" ] || echo "Set AUGUR_FORK=$dir. ")Try: $py -m pytest tests/test_vs_llmservingsim.py"
