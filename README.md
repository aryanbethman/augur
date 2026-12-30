# augur

Serving research without GPUs: augur runs vLLM's real control plane
(scheduler, KV-cache manager, prefix caching, chunked prefill, preemption,
async scheduling, NIXL prefill/decode, DP/EP) unmodified on a virtual clock,
with no GPU and no model weights. Step times come from measured GPU profiles;
multi-GPU collectives and transfers from LLMServingSim's ASTRA-Sim.

## Use it like vLLM

`augur bench` takes `vllm bench serve`'s arguments and prints its report:

```bash
augur bench --model Qwen/Qwen3-1.7B --dataset-name random \
  --random-input-len 1024 --random-output-len 128 --num-prompts 300 \
  --request-rate 6 --ignore-eos --seed 0 \
  --hardware RTX4060Ti --num-gpu-blocks 5300 --max-num-seqs 128
```

Requests and arrival times are sampled with vLLM's own benchmark code (same
seed, same requests), and the report is vLLM's `calculate_metrics`. Any augur
engine flag passes through. Outputs always run to their requested length.
`--max-concurrency` holds requests back in the client as vLLM's benchmark does.

Unset `--max-num-seqs` and `--max-num-batched-tokens` take the values `vllm
serve` picks for the simulated GPU (`--hbm-gb`, `--hardware`), from vLLM's own
table: 256 / 2,048 below 70 GB, 1,024 / 8,192 from 70 GB (A100s stay at 256 /
2,048), 1,024 / 16,384 from 160 GB.

After the report it prints how far each metric moves when step times change by
±1% (`--sensitivity`, 0 to turn off). Near saturation TTFT can move by tens of
percent, on real hardware too; read it as a range there.

Clients can give up: `--request-timeout-s S`, or a `cancel_after_ns` on a call in
the trace, closes the call after that long and vLLM aborts it, wherever it is
(waiting, running, pulling KV). Such calls are reported apart from the others.

For traces (one JSON line per request or agent session; the format is described
in `augur/trace/workload.py` and is LLMServingSim's), run augur directly:

```bash
augur --hardware RTXPRO6000 --model meta-llama/Llama-3.1-8B \
  --workload trace.jsonl --output out/run.csv
```

The KV cache is sized as vLLM sizes it: the GPU's memory for `--hardware`
(`--hbm-gb` overrides it) times `--mem-util`, minus the weights and what vLLM
keeps besides them (non-torch memory and peak activation, which holds the
CUDA-graph estimate). That reserve comes from the profile when
`python -m augur.profile` measured it, else from an estimate off the model
shape (augur warns), plus the draft positions' logits when the run speculates;
`--kv-reserve-gib`, `--kv-cache-gb` and `--num-gpu-blocks` override it. `--kv-cache-dtype fp8` halves a block's bytes (attention is still
priced as bf16).

`--scheduler-cls DOTTED.PATH` runs your own vLLM scheduler class (a `Scheduler`
subclass, or `AsyncScheduler` with `--async-scheduling`) in place of vLLM's;
`--step-log-vllm` still logs it. `examples/shortest_prompt_first.py` is one;
`examples/scheduler_policies.py` holds deadline-first and aging shortest-first, which a real
`vllm serve --scheduler-cls` loads unchanged (docs/accuracy.md section 6).

Each layer's KV-cache spec comes from vLLM's own model definition, built on the
meta device without weights: sliding-window, MLA, Mamba-hybrid and mixed models
get vLLM's KV-cache manager behaviour (their step prices need profiles augur
does not ship yet; `--cost fixed` runs them). `--scheduling-policy priority` orders requests
by the workload's per-request `priority` field (lower first, default 0).

Multi-GPU engines (`--tp`; link and memory settings from `--tp-link-bw`,
`--tp-link-latency-ns`, `--npu-mem-bw` or an LLMServingSim cluster config,
`--lss-cluster-config`), many engines (`--engines`, `--router`: least-loaded,
round-robin, or the vLLM Router's random, power-of-two, cache-aware,
consistent-hash, rendezvous-hash, sticky-least-loaded and kv-aware policies; kv-aware
routes by the KV blocks each engine announces in vLLM's own KV events, GPU and CPU
tier; or augur's own experimental sharing-aware), prefill/decode
(`--prefill-engines/--decode-engines`), DP+EP MoE (`--dp`,
`--enable-expert-parallel`), async scheduling (default, as in vLLM 0.33), speculative decoding
(`--speculative-method ngram|eagle|eagle3|mtp --num-speculative-tokens k
--spec-accept-rate p`, not with `--dp`; EAGLE and MTP run vLLM's drafter path without weights,
the drafter priced from the target's per-layer profile; ngram is token-faithful when a call's output
tokens are known, from the trace or `--replay-tokens`: vLLM's own drafts, verified against the real
next tokens, and the rate only for calls without them), KV
offload to CPU memory (`--kv-offload-gib`, vLLM's `--kv-offloading-size`;
transfer cost from `--kv-offload-gbps` / `--kv-offload-latency-ns`, by default
the CPU memory's, as LLMServingSim prices KV loads), and secondary tiers behind
the CPU one through vLLM's offload tiering (`--kv-offload-tier
NAME:GIB:GBPS[:LATENCY_NS]`, repeatable; `cxl:GIB` takes LLMServingSim's CXL
numbers, 60 GB/s and 250 ns). `--kv-tier-shared-by N` puts the tier of every N engines in one
shared pool (CXL memory behind a switch), `--kv-tier-pool-gbps G` caps its port. KV offload also runs with prefill/decode (vLLM's
MultiConnector of NIXL and the OffloadingConnector) and with DP.
`--kv-offload-extra-config JSON` passes the OffloadingConnector's
`kv_connector_extra_config`, so an out-of-tree CPU-tier eviction policy loads
from the same file a real vLLM server loads (`examples/kv_offload_policies.py`;
docs/accuracy.md section 6). `--replicate-sessions K` repeats a session
workload K times with disjoint prefixes, for larger clusters.
`--workers N` runs the engines in N worker processes. The output is the same bytes as one process.
Workers sync only where engines interact: at arrivals for routers that read engine state, otherwise
in windows no call can finish in. With prefill/decode engines the workers run the decode engines. Not supported:
`--contention on` and replay (docs/accuracy.md section 7); a DP group runs in one worker.
`--structured-outputs` serves calls that carry `structured_outputs` (JSON schema, regex, choice or grammar) through
vLLM's own xgrammar path, also with prefill/decode, DP and ngram speculation; grammar compiles and bitmasks cost
virtual time (docs/accuracy.md section 1).

`--engine-group "COUNT [FLAG ...]"` (repeatable) builds a mixed cluster: each group's
engines take their own GPU, TP, memory, batch limits and offload on top of the run's
flags, e.g. `--engine-group "2 --hardware H100" --engine-group "8 --hardware RTX4060Ti"`.
The summary reports each group. With prefill/decode the groups fill the prefill engines first.

`--lmcache-gib G` runs LMCache: its own vLLM connector and its own CPU cache manager and
eviction policy, unmodified (`pip install 'augur[lmcache]'`; vLLM 0.36 needs LMCache 0.6), with augur in place of the
LMCache server process and the copies. `--lmcache-engines-per-server N` lets N engines share
a server, so one loads what another stored. Within 3.4% of real LMCache runs in mean TTFT and latency
(docs/accuracy.md section 9). A real run's step log replays with it as well.

`--contention on` turns every KV transfer (offload, tiers, prefill/decode
pulls) into a flow through shared resources (PCIe links, the host's PCIe root
and memory, tiers, NICs) with max-min fair sharing, the PCIe duplex loss and
GPU-memory interference with the step beside it; vLLM's scheduler sees the
resulting completion times. `--fabric FILE` describes the hardware; flags set
its bandwidths.

`--step-log-vllm PREFIX` writes vLLM's step log (one file per engine when there
are several), and `--replay-durations PREFIX` replays it: single engines,
round-robin engines, prefill/decode and DP, with and without offload, must make
the same decisions step for step. For a real prefill/decode run give the two
servers' logs, `--replay-durations PREFILL.jsonl,DECODE.jsonl`. When a run goes beyond the range its profile
measured (KV length, tokens per step), augur warns and counts the steps
(`steps_beyond_profile` in the summary): their prices are extrapolated.

augur pins `PYTHONHASHSEED` (0 unless set): with KV offload, vLLM's CPU-tier
eviction order follows Python's hash order. Give a real server the same value
when comparing with it.

## Check it against real vLLM

| Tool | What it does |
| --- | --- |
| `augur.verify.hooks.LoggingScheduler` / `LoggingAsyncScheduler` | vLLM's own schedulers, logging every step (`--scheduler-cls` on `vllm serve`, `AUGUR_STEP_LOG=<path>`) |
| `augur.verify.client` | Replays a trace against `vllm serve` with the same token-id prompts and exact output lengths |
| `augur ... --replay-durations <log>` + `python -m augur.verify.replay compare` | Reruns a logged run with its arrival times and step durations; scheduling decisions must match step for step |
| `scripts/real_trace_run.sh`, `real_pd_run.sh`, `real_lmcache_check.sh` | Make such a run: one server; a prefill and a decode server over NIXL; a server with LMCache |
| `scripts/check_real_runs.py` | Does both for every recorded real run it finds: replays it, simulates it afresh and compares the times |
| `augur.verify.stepcheck` | Prices every step of a real run and compares with its measured time |
| `augur.verify.breakdown` | Splits augur's end-to-end error on a real run into outside the step loop, step time and scheduling decisions |
| `augur.verify.calibrate` | Fits one step-time scale per step class on a real run, for `--step-class-scales` (what-if runs from one real run) |
| `pytest` | Replay self-tests, and the scheduler against LLMServingSim's stored outputs (`tests/test_vs_llmservingsim.py`) |

How close it gets, and how that was measured: [docs/accuracy.md](docs/accuracy.md).

## Layout

```
augur/
  cli.py, bench.py     the `augur` and `augur bench` commands
  sim/                 the simulator
    coordinator.py     virtual clock, event queue, routing, PD proxy, DP rounds
    engine.py          SimEngine: an unmodified vLLM EngineCore
    executor.py        SimExecutor: vLLM's executor seam with no GPU; asks the cost model for step time
    router.py          cluster routers, including the vLLM Router's policies
    nixl.py            vLLM's NIXL connector with its network handshake off
    offload.py         KV offload to CPU: the GPU-worker half of vLLM's OffloadingConnector
    tiers.py           simulated secondary KV tiers (CXL, memory pools) for vLLM's offload tiering
    lmcache.py         LMCache's connector and cache manager, with its server on the virtual clock
    vllm_compat.py     where vLLM 0.33 to 0.36 differ
    models.py          model configs without weights
    kvspec.py          each layer's KV-cache spec, from vLLM's model built on the meta device
  cost/                step pricing (interface in __init__.py)
    tables.py          from profiles shipped with augur: dense models on one node, no fork needed
    convert.py         builds such a profile from an LLMServingSim profile
    llmservingsim.py   through the LLMServingSim fork: MoE, DP/EP
    astra.py           collectives and DP rounds through ASTRA-Sim
    profiles.py        which GPU profiles exist
  profile.py           `python -m augur.profile`: profile a GPU and model, convert, record provenance
  profile_shared.py    measure and fit how decode attention speeds up when requests share KV blocks
  profile_decode.py    decode steps as vLLM runs them: padded batches, requests of unequal context
  profile_grid.py      the fork's profiler with a finer grid where steps bend
  profiles/            shipped profiles: <hardware>/<org>--<model>/<dtype>-tp<N>.json.gz
  trace/               workloads in (fork JSONL), per-call results out (fork CSV)
  verify/              checking against real vLLM (table above)
tests/                 pytest; replay self-tests and LLMServingSim comparison need the fork
  data/llmservingsim/  LLMServingSim reference outputs for the comparison
scripts/               real-run, profiling and test-data scripts
  baselines/           against BLIS, Frontier and Vidur: same step times, setting sweeps, speed (docs/accuracy.md 5, 7)
examples/              research uses: a custom scheduler, KV offload eviction policies as vLLM plugins
docs/accuracy.md       current accuracy against real vLLM and other simulators
augur-todo.md          every feature and how it was checked, then open work in priority order
```

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[test]"
.venv/bin/python -m pytest      # about 550 tests; those comparing with LLMServingSim need its fork
```

No GPU, driver or CUDA install is needed. The `Dockerfile` builds an image with `augur` as its
entry point. vLLM 0.33 to 0.36 work: the real-GPU checks were made on 0.33, and augur follows the
installed version's defaults (KV blocks are 64 tokens since 0.34, not 16; docs/accuracy.md section 8).
`scripts/setup_fork.sh` clones and builds the LLMServingSim fork for the parts that need it.

That is all for the GPUs and models augur ships profiles for
(`python -m augur.cost.profiles` lists them): `augur` and `augur bench` use
them by default (`--cost auto`), and the profile carries the model's config.
Their step prices are identical to the LLMServingSim fork's, to the nanosecond, except for
draft lengths the profile does not hold, which augur interpolates
(method and profile data: LLMServingSim, MIT licence, CASYS Lab at KAIST).
`augur bench` also needs the model's tokenizer, which vLLM fetches from
Hugging Face as usual.

With TP > 1 the shipped profiles price the step's collectives with a closed
form of ASTRA-Sim's ring all-reduce and all-gather on one node, also identical
to the fork; a setting outside the range where that form is exact (CPU-memory
access longer than half a ring step) is refused, not approximated.

Qwen3-30B-A3B (MoE) is shipped for the RTX PRO 6000 at TP1 and TP2, priced
from tables as well, and at TP4 from the fork's projected bundle
(`--tp 4 --profile-variant bf16-tp4proj`: rebuilt from the measured TP1 and
TP2 tables, not measured at TP4). Its DP2 + EP2 rounds (`--dp 2
--enable-expert-parallel`, TP1 ranks: the one DP layout the fork has native
MoE tables for) are priced from the TP1 profile too, byte-identical to the
fork. Other DP/EP layouts, MoE at other TP sizes and other profiles go
through a checkout of the fork
(`--fork` or `AUGUR_FORK`, default `~/llmss-vllm-sim-20261114`; install the
`llmservingsim` extra): its profiles, model configs and ASTRA-Sim.
`python -m augur.cost.convert` turns one of its dense profiles into a shipped
one. `--model-config` takes any Hugging Face `config.json`, and
`--cost fixed` runs any model with a constant step time. `--cost roofline`
prices any model on any GPU in `GPU_FACTS` (A100, L40S, H100, H200, B200 and
others) from FLOPs, bytes and datasheet peaks, with no profile: a coarse
fallback, 25-40% off end to end on a held-out GPU (docs/accuracy.md section 2).
`python -m augur.cost.roofline_fit onepoint` turns one timed decode step and one
timed prefill step on a new GPU into `--step-class-scales` for it.

To add a GPU or model, run `python -m augur.profile --model M --hardware NAME
--tp N` on that GPU: it profiles with the LLMServingSim fork's profiler (KV up
to `--max-kv` tokens, `--max-batch-tokens` per step), records vLLM's memory
accounting, converts the result into `augur/profiles/` and prints what to
commit. `--dry-run` shows the commands first. On the RTX 4060 Ti the shipped
grid takes about 7 hours and reproduces the shipped profile (docs/accuracy.md
section 2); its stages `shared` and `decode` (a minute or two each) add shared KV and uneven
batches, which agent workloads need.
