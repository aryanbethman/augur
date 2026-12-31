#!/usr/bin/env bash
# Real prefill/decode run: a prefill server on one GPU, a decode server on the other, KV over NIXL.
# usage: [ASYNC=1] [PGPU=0] [DGPU=1] [UTIL=0.85] [MAXLEN=8192] [NIXL=DIR] scripts/real_pd_run.sh NAME WORKLOAD [NUM_ENTRIES]
#   NIXL: a folder with the nixl package if the venv has none (uv pip install --target DIR --no-deps nixl nixl-cu13).
#   Output in out/real/NAME: steps.p.<pid>.jsonl and steps.d.<pid>.jsonl, client.csv/json, tokens.jsonl, server_{p,d}.log
set -euo pipefail
name=$1; workload=$2; n=${3:-}; cd "$(dirname "$0")/.."
VENV=${AUGUR_VENV:-$HOME/augur/.venv}; out=out/real/$name; mkdir -p "$out"; rm -f "$out"/steps.*.jsonl
export HF_HUB_OFFLINE=1 PYTHONPATH=$PWD${NIXL:+:$NIXL} PYTHONHASHSEED=0 UCX_TLS=${UCX_TLS:-cuda_ipc,cuda_copy,sm,tcp}
if [ "${ASYNC:-0}" = 1 ]; then sched="--async-scheduling --scheduler-cls augur.verify.hooks.LoggingAsyncScheduler"
else sched="--no-async-scheduling --scheduler-cls augur.verify.hooks.LoggingScheduler"; fi
serve() { # which GPU PORT SIDE_PORT ROLE
  CUDA_VISIBLE_DEVICES=$2 AUGUR_STEP_LOG=$out/steps.$1 VLLM_NIXL_SIDE_CHANNEL_PORT=$4 "$VENV/bin/vllm" serve Qwen/Qwen3-1.7B --port $3 --seed 0 \
    --max-num-seqs 128 --max-num-batched-tokens 2048 --max-model-len "${MAXLEN:-8192}" --gpu-memory-utilization "${UTIL:-0.85}" $sched \
    --kv-transfer-config "{\"kv_connector\": \"NixlConnector\", \"kv_role\": \"$5\"}" > "$out/server_$1.log" 2>&1 & }
serve p "${PGPU:-0}" 8021 5601 kv_producer; p=$!
trap 'kill $p 2>/dev/null; wait $p 2>/dev/null || true' EXIT
up() { for _ in $(seq 1 200); do curl -sf http://localhost:$1/health > /dev/null && return; kill -0 $2 2>/dev/null || { echo "server died"; tail -25 "$3"; exit 1; }; sleep 2; done; }
up 8021 $p "$out/server_p.log"  # one after the other: two servers on one GPU must not size their KV caches at once
serve d "${DGPU:-1}" 8022 5602 kv_consumer; d=$!
trap 'kill $p $d 2>/dev/null; wait $p $d 2>/dev/null || true' EXIT
up 8022 $d "$out/server_d.log"
"$VENV/bin/python" -m augur.verify.client --prefill-url http://localhost:8021 --url http://localhost:8022 --model Qwen/Qwen3-1.7B \
  --workload "$workload" ${n:+--num-entries $n} --output "$out/client.csv" --tokens-out "$out/tokens.jsonl" > "$out/client.json"
kill -INT $p $d; wait $p $d 2>/dev/null || true; trap - EXIT
grep -hE "GPU KV cache size" "$out"/server_*.log
