#!/usr/bin/env bash
# Real vLLM + a real LMCache server (GPU 0), then augur with --lmcache-gib on the same trace.
# usage: [ASYNC=1] [L1_GIB=16] [KV_GIB=4] [GBPS=12.7] [AUGUR_VENV=DIR with vllm, lmcache and augur] [OUT=DIR] scripts/real_lmcache_check.sh
#   KV_GIB: a small GPU cache, so that turns come back from LMCache. GBPS: this host's measured GPU<->CPU copy rate.
#   Needs ~15 min of GPU and L1_GIB of host memory. Writes out/real/swe50_lmcache<GIB>[_async].
#   Compares the prefix hits each call was scheduled with (GPU + LMCache, from vLLM's own step log) and end-to-end times.
#   For a step-for-step replay: augur ... --lmcache-gib G --replay-durations OUT/steps.<pid>.jsonl, then augur.verify.replay compare.
set -euo pipefail
cd "$(dirname "$0")/.."
async=${ASYNC:-0}; gib=${L1_GIB:-16}; kv=${KV_GIB:-4}
out=out/real/swe50_lmcache$gib; [ "$async" = 1 ] && out=${out}_async || true
out=${OUT:-$out}
mkdir -p "$out"; rm -f "$out"/steps.*.jsonl "$out"/augur.*.jsonl
VENV=${AUGUR_VENV:-$HOME/augur/.venv}; P=$VENV/bin/python
W=${AUGUR_FORK:-$HOME/llmss-vllm-sim-20261114}/workloads/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 AUGUR_STEP_LOG=$out/steps PYTHONPATH=$PWD PYTHONHASHSEED=0 LMCACHE_DISABLE_BANNER=1
if [ "$async" = 1 ]; then mode=--async-scheduling; cls=LoggingAsyncScheduler; else mode=--no-async-scheduling; cls=LoggingScheduler; fi

# 0.36: LMCache maps the KV cache through a feature that would size it from measured memory; KV_GIB sets it here
vmm=; "$P" -c 'import sys; from importlib.metadata import version as v; sys.exit(tuple(map(int, v("vllm").split(".")[:2])) < (0, 34))' && vmm=', "lmcache.mp.use_vmm_api": false' || true
"$VENV/bin/lmcache" server --l1-size-gb "$gib" --eviction-policy LRU --chunk-size 256 --port 5555 > "$out/lmcache.log" 2>&1 & lmc=$!
trap 'kill $lmc 2>/dev/null || true' EXIT
"$VENV/bin/vllm" serve Qwen/Qwen3-1.7B --port 8014 --seed 0 --block-size 16 --max-num-seqs 128 --max-num-batched-tokens 2048 \
  --max-model-len 24576 --kv-cache-memory-bytes $((kv * 1073741824)) $mode --scheduler-cls augur.verify.hooks.$cls \
  --kv-transfer-config '{"kv_connector": "LMCacheMPConnector", "kv_role": "kv_both",
    "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
    "kv_connector_extra_config": {"lmcache.mp.host": "grpc://localhost", "lmcache.mp.port": 5555'"$vmm"'}}' > "$out/server.log" 2>&1 & srv=$!
trap 'kill $srv $lmc 2>/dev/null; wait $srv $lmc 2>/dev/null || true' EXIT
for _ in $(seq 1 300); do
  curl -sf http://localhost:8014/health > /dev/null && break
  kill -0 $srv 2>/dev/null || { echo "server died"; tail -30 "$out/server.log"; exit 1; }
  sleep 2
done
$P -m augur.verify.client --url http://localhost:8014 --model Qwen/Qwen3-1.7B --workload "$W" --filler-vocab 150000 \
  --output "$out/client.csv" --tokens-out "$out/tokens.jsonl" > "$out/client.json"
kill $srv; wait $srv 2>/dev/null || true; kill $lmc; wait $lmc 2>/dev/null || true; trap - EXIT

blocks=$(( $(grep -oE "GPU KV cache size: [0-9,]+" "$out/server.log" | tail -1 | tr -dc 0-9) / 16 ))
$P -m augur.cli --model Qwen/Qwen3-1.7B --hardware RTX4060Ti --block-size 16 --num-gpu-blocks $blocks --max-model-len 24576 \
  --max-num-seqs 128 --max-num-batched-tokens 2048 $mode --filler-vocab 150000 --replay-tokens "$out/tokens.jsonl" \
  --lmcache-gib "$gib" --kv-offload-gbps "${GBPS:-12.7}" --workload "$W" --quiet \
  --step-log-vllm "$out/augur" --output "$out/augur.csv" > "$out/augur.json"
$P - "$(ls "$out"/steps.*.jsonl)" "$(ls "$out"/augur.*.jsonl)" <<'P'
import json, sys
from augur.trace.workload import call_id
hits = []
for path in sys.argv[1:]:
    first = {}
    for line in open(path):
        e = json.loads(line)
        for rid, cached in (e.get("new") or {}).items():
            first.setdefault(call_id(rid), cached)
    hits.append(first)
real, sim = hits
both = real.keys() & sim.keys()
print(f"calls {len(both)}; cached tokens at first schedule: real {sum(real[c] for c in both)}, augur {sum(sim[c] for c in both)}; "
      f"equal for {sum(real[c] == sim[c] for c in both)} calls")
P
$P scripts/compare_real_sim.py "$out/client.csv" "$out/augur.csv"
