# How close augur is to real vLLM

augur's error has two independent sources, checked separately:

1. **Decisions.** Which requests run in each step, with how many tokens,
   which prefix hits, which preemptions. augur runs vLLM's own scheduler, so
   these should be vLLM's exactly. Checked by replaying real vLLM runs step
   for step.
2. **Step times.** How long each step takes on the GPU. These come from the
   GPU profile (LLMServingSim's profiler), so this error is the profile's.
   Checked per step and end to end against real runs.

Hardware for the real runs, unless a section says otherwise: one RTX 4060 Ti,
vLLM 0.33.0, Qwen3-1.7B, `max_num_seqs` 128, 2,048-token budget, prefix caching
and chunked prefill on. Sections 9 to 11 have the newest: blind tests,
Qwen3-4B, prefill/decode, vLLM 0.36, agents, Dooly, 16,384 GPUs.

## 1. Decisions: identical to vLLM

Real `vllm serve` runs with augur's logging scheduler
(`--scheduler-cls augur.verify.hooks.LoggingScheduler`, or
`LoggingAsyncScheduler`; `AUGUR_STEP_LOG=<path>`), then the same trace through
augur with the real run's arrival times and step durations
(`--replay-durations <log>`), then `python -m augur.verify.replay compare`:

| Real run | Steps with identical decisions |
| --- | --- |
| ShareGPT, 300 requests at 10 req/s (overloaded; preemptions), sync | 3,402 / 3,402 |
| SWE-bench, 50 agent sessions / 765 calls, 24k context, sync | 11,030 / 11,030 |
| ShareGPT 300, async scheduling (vLLM's default) | 3,250 / 3,250 |
| ShareGPT 300, ngram speculative decoding k=3, sync | 1,880 / 1,880 |
| ShareGPT 300, ngram speculative decoding k=3, async | 1,722 / 1,722 |
| `vllm bench serve`, random 1,024/128 at 6 req/s, async | 778 / 778 |
| SWE-bench 50 sessions, async | 11,214 / 11,214 |
| SWE-bench 50 sessions, KV offload to a 16 GiB CPU tier, sync | 11,396 / 11,396 |
| SWE-bench 50 sessions, KV offload to a 16 GiB CPU tier, async | 11,136 / 11,136 |
| ShareGPT 300, ngram k=3, sync, rerun on GPU 0 | 1,653 / 1,653 |
| ShareGPT 300, ngram k=3, async, rerun on GPU 0 | 1,760 / 1,760 |
| ShareGPT 300, DP2 (two engines, GPU 0 + 1), sync | 1,872 / 1,872 and 2,145 / 2,145 |
| ShareGPT 300, DP2, async | 1,961 / 1,961 and 2,107 / 2,107 |
| ShareGPT 300, TP2 (GPU 0 + 1), sync | 2,262 / 2,262 |
| ShareGPT 300, TP2, async | 2,265 / 2,265 |
| ShareGPT 300, small MoE (8 layers, 16 experts, dummy weights), DP2 + EP, sync | 1,919 / 1,919 and 2,151 / 2,151 |
| ShareGPT 300, small MoE, DP2 + EP, async | 1,985 / 1,985 and 2,187 / 2,187 |
| ShareGPT 300, KV cut to 520 blocks (228 preemptions), sync | 31,931 / 31,931 |
| ShareGPT 300, KV cut to 520 blocks (225 preemptions), async | 31,985 / 31,985 |
| SWE-bench 50 sessions, KV cut to 1,550 blocks, sync | 39,044 / 39,044 |
| ShareGPT 300, priority scheduling (seeded priorities 0-3), sync | 3,164 / 3,164 |
| ShareGPT 300, prefix caching off, 512-token budget, sync | 3,635 / 3,635 |

The two-GPU runs use GPU 1, whose clock is locked at 510 MHz: that slows its steps, not its decisions. In vLLM 0.33
only MoE models run DP ranks in lockstep (dense DP ranks are independent engines), so the lockstep rounds, with 241
and 9 dummy forwards on the two ranks, come from a small MoE with random weights; Qwen3-30B-A3B does not fit two
16 GB GPUs. The logging scheduler records those rounds (vLLM runs a dummy forward outside the scheduler), and replay
places each call in the round the log says. Multi-GPU replays take the real run's output tokens
(`--replay-tokens`): identical prompts decoded greedily generate identical tokens, whose blocks then share prefix-cache
hits after a preemption.

Async DP has replayed exactly since 2026-11-25. Before that it differed from the first step (370 and 462 identical
steps). vLLM 0.33's DP loop (DPEngineCoreProc, batch queue of 2) does not hide scheduling behind the GPU:
- A rank schedules batch k and launches it, then waits for batch k-1. That batch's output resolves only when the
  forward after it ends.
- A rank with nothing to run runs a dummy forward.
- All ranks sync at the first iteration and every 16 iterations.

augur used to schedule the next batch at once, as single-engine async does. Now each rank iterates as that loop
does, and replay plays each rank's logged iterations. Normal async DP runs now pay the step's CPU time as sync runs
do. On a DP2 + EP2 Qwen3-30B-A3B ShareGPT run, mean TTFT is +11% (1,475 → 1,639 ms) and mean latency +3.4% against
the earlier model. Two gaps remain, neither affecting replay:
- An idle DP group sleeps in augur, where vLLM keeps running dummy rounds until the next sync.
- An empty batch's output lands about 0.35 ms later in the real logs (2 cases).

Replay takes the KV block count from the server log (it varies run to run)
and uses `--no-recorded-outputs`; runs from `augur.verify.client` add
`--filler-vocab 150000` so unrecorded prompt tokens get in-vocabulary ids.
With timing fixed from the log, any mismatch is a bug in what augur wraps
around vLLM (executor, coordinator), not in the timing model. Every
mismatch found so far was such a bug, now fixed (a resumed preempted
request's prefill length; async log ordering; ngram drafts near
`max_tokens`; with KV offload, request ids: vLLM iterates sets of request
ids, the CPU tier's eviction order follows that order, and the real engine's
ids carry a random per-run suffix, so replay now reuses the logged ids).
`tests/test_replay_selftest.py` replays augur's own logs for sync, async and
speculative runs; `tests/test_multi_replay.py` for several engines,
prefill/decode and DP, with and without offload.

**KV cache size.** Decisions also depend on how many KV blocks the engine
has. Without `--num-gpu-blocks`, augur sizes the cache as vLLM 0.33 does
(GPU memory × utilization − weights − non-torch − peak activation), with the
reserve vLLM measured at start-up (median of the seven real non-speculative
runs, shipped with the 4060 Ti profile). Against vLLM's "GPU KV cache size" in
those seven runs (85,552 tokens for all of them in augur): −2.4% to +1.0%. vLLM's
own reserve moved 0.65-0.97 GiB from run to run, worth about 3.5% of the cache.
With no measured reserve, augur's estimate from the model shape gives −0.2% to
+3.3%. Weights: 3.20 GiB estimated, 3.22 GiB loaded. Speculative runs keep
more: in the four real ngram runs (k=3) peak activation is 0.13 GiB above that
of the plain runs in the same memory mode (0.63 against 0.50 GiB, 0.95 against
0.82), the sampler's logits for the draft positions. augur adds 2.4 bytes per
draft logit (max_num_seqs x k x vocabulary; 0.13 GiB here) to the measured or
estimated reserve (since 2026-11-24), which puts its ngram cache at 84,320
tokens against the real runs' 81,104-86,400. One model and one k.

**Structured outputs** (`--structured-outputs`, 2026-11-30). A call may carry `structured_outputs` (JSON schema,
regex, choice or grammar, as vLLM's StructuredOutputsParams takes it). augur runs vLLM's own path unchanged: the
xgrammar backend compiles the grammar, the scheduler holds the request until it is ready, and each step builds the
grammar bitmasks. Only the compile pool is replaced: it compiles on the host at once and reports the grammar ready
when the virtual clock reaches the modelled compile time. The simulated model picks a token the bitmask allows (the
recorded one when given), so a call ends at its grammar's stop token or max_tokens, as in vLLM. A real run on the
4060 Ti (Qwen3-1.7B, 200 requests at 2 req/s, 156 of them structured with 26 distinct grammars) replays with every
step identical: 1,393 / 1,393 async and 1,291 / 1,291 sync. Costs measured on the i7-12700 host, on one core: a first
compile 4.8 ms mean (choice 1.3, JSON 4.5, regex 16.7), a cached grammar 0.09 ms, the backend's start-up at the first
grammar 580 ms, and 23 us per structured request a step (bitmask 17.4, grammar advance 3.6). The first structured
request's TTFT is 585 ms real against 647 ms in augur. Later structured calls waited 78 ms longer than plain ones in
the real run, against 3 ms in augur; the cause is not found. That real run was on GPU 1, whose clock is locked, so
only its decisions and the compile delay are compared, not its step times. Since
2026-12-26 they also run with workers, DP, prefill/decode engines and ngram speculation (vLLM checks each draft against
the grammar; EAGLE and MTP are refused, as their drafts are not real tokens). A test holds all of these, and a cache
small enough to preempt, to the same output tokens for every call. BLIS has no structured outputs.

## 2. Step times: the profile

Profile: Qwen3-1.7B TP1, RTX 4060 Ti, with the attention skew sweep (fork
2a2321d). `python -m augur.verify.stepcheck` rebuilds every real step's batch
from the step log, pads it with vLLM's CUDA-graph dispatcher, prices it and
compares with the measured step:

| Real run | Predicted / measured, all steps | Median step error: decode / mixed / prefill |
| --- | --- | --- |
| ShareGPT 300, sync | 0.965 | −2.8% / −3.7% / −11.8% |
| SWE-bench sessions, sync | 0.973 | −5.3% / +0.2% / −11.1% |
| random 1,024/128 at 6 req/s, async | 0.990 | −0.5% / −0.9% / — |

The profile prices GPU work only, and for GPU work it is about as accurate as
the hardware is repeatable. On the two async runs with step logs (where the
measured step is close to pure GPU time) predicted / measured is 1.012 and
0.986 for decode steps and 0.992 for mixed steps on both: within ~1%, with no
stable sign to calibrate out. Identical steps within one real run vary by
about 2.5% (std / median).

Fitting step times directly on logged steps instead (linear models on batch
size, padded tokens, KV lengths; fitted on one run, scored on another) was
worse than the profile: held-out totals between 0.56 and 1.15, because a
workload's steps cover too little of the shape space to identify the terms.
The layer profile stays.

**Profiling a GPU end to end** (`python -m augur.profile`, 2026-11-30). Run on the RTX 4060 Ti with the shipped
profile's grid (`--max-kv 24574 --max-batch-tokens 2048 --max-num-seqs 128 --decode-q-lens 1,2,4`), every stage
works with no manual step: memory about 1 min, layers 57 min, skew 6 h 3 min, convert 1 min. The only bug was that
convert ignored `--variant` (fixed). The memory probe gives 9.05 GiB of KV against 9.12 GiB in the real runs. Against
the shipped profile, cell for cell (new / shipped): attention median 1.000 (p5 0.976, p95 1.046), dense GEMMs median
0.999, skew alpha median difference -0.003. Every GEMM at 512-2,048 tokens came out 5.5% faster, the same across
ops, while 256 tokens and below match; a clock or power state between the two runs is the likely cause, not checked.
On the six real runs without speculation, decode error is unchanged to within 0.1 points and step totals are 0.6-1.7
points lower (sharegpt300 0.959 against 0.965, swe50 0.956 against 0.973), all from those large GEMMs. The shipped
profile stays. The `shared_kv` entry below comes from `augur.profile_shared`, a separate step.

**Decodes that share KV blocks.** The profile times decode attention with every request on its own blocks. With
prefix caching, requests in one batch read the same physical blocks, which then come from L2 rather than DRAM: on
the partly-overlapping-prompt runs of section 5 the profile overpriced decode steps by 60% at the median (tenants;
predicted / measured 1.44 overall), rising with the number of decodes and the shared fraction. Timing vLLM's paged
decode kernel on GPU 0 with private and aliased blocks (`python -m augur.profile_shared measure`; 308 shots, cold
L2 between layers, repeated within 0.2% on average) reproduces the profile with nothing shared and gives 0.44 of the
private time for 64 decodes sharing 90% of 4,096 tokens. The decode part of attention is now scaled by
min(1, (u³ + c(n)³)^(1/3)), u the distinct over total KV tokens of the step's decodes, c(n) 0.54 at 2 decodes to
0.40 at 128 (fit rmse 0.025), from the block ids vLLM's KV manager assigns; it ships as a `shared_kv` entry with the
shots in the profile, and unshared prices are unchanged. Fitted on the microbenchmark alone, it brings stepcheck's
predicted / measured to 1.007 / 0.985 / 0.998 / 0.968 on the tenants, few-shot, RAG and agent runs (from 1.435 /
1.145 / 1.136 / 1.057); ShareGPT moves by at most 0.002, SWE-bench and the benchmark run not at all. Measured on the
RTX 4060 Ti (32 MB L2) with query length 1 only; prefill chunks are not discounted. Only a simulator that knows
which blocks each request holds can price this.

**vLLM's CPU time.** A synchronous step also holds vLLM's own work (schedule,
process outputs): 1–3 ms longer than the profile's price at every batch size.
`--step-cpu-us` adds it, default 1,300 (since 2026-11-24; 2,000 before, and the
tables in this file made before that date used 2,000). Fitted on 15 sync runs
of 4 workload families: the constant left out one run at a time stays within
1,209-1,307 us, and no batch term (per request, per new or finished request,
per token, per context token) generalizes from run to run, where an offset of
0.7-2.2 ms between runs is larger than any batch dependence. Against 2,000, the
mean step-time error over the 15 runs falls from 2.1 to 1.3% (worst 5.8 →
3.4%) and the mean end-to-end error from 4.6 / 2.2 / 2.5% to 3.1 / 1.5 / 1.7%
(mean TTFT / TPOT / latency); ShareGPT 300 and SWE-bench sync, where 2,000 was
tuned, move from about −0.2 to −1.3% latency, and the 16 GiB offload run from
−3.0 to −5.4%. Measured with vLLM 0.33 on an i7-12700; other host CPUs will
differ. Under async scheduling vLLM hides this work behind the previous batch
(the next batch is scheduled at least 13 ms before the previous one ends), and
results do not move with it.

**GPUs with no profile: `--cost roofline`.** Each operation takes max(FLOPs / (peak × efficiency), bytes /
(bandwidth × efficiency)) plus a per-kernel overhead, from the model's config and the GPU's datasheet peaks
(`GPU_FACTS`); ten parameters shared by all GPUs, fitted to the shipped profiles (`python -m
augur.cost.roofline_fit fit`). It is a coarse fallback. With every profile of one GPU held out of the fit, median
step error (GPU work only) is 3-13% for decode on the RTX PRO 6000 and H100 (GEMMs only: the H100 profile's
attention and elementwise tables are not usable) but 13 / 47 / 26% for decode / prefill / mixed on the RTX 4060
Ti, whose GEMMs reach 97% of datasheet peak against 77-80% elsewhere, which no shared efficiency captures. End to
end on the real 4060 Ti runs with it held out: mean TTFT / TPOT / latency +27 / +22 / +25% (ShareGPT sync), +42 /
+29 / +37% (SWE-bench), and +268% mean TTFT at the 6 req/s knee, where slow steps grow the queue. The breakdown
puts that error in step time (decisions within 2.3%), so comparisons that turn on scheduling hold under it.

One-point calibration for a new GPU (`python -m augur.cost.roofline_fit onepoint`, since 2026-11-24): time one decode
step (32 requests at 1,024 tokens of context) and one 1,024-token prefill chunk on it; their ratios to the roofline
are the decode and prefill scales of `--step-class-scales`, mixed steps taking the geometric mean. Checked on the
shipped profiles with each GPU held out of the fit (`roofline_fit onepoint-check`), median step error over the 8
profiles goes from 7.8 / 8.5 / 11.9% to 2.7 / 5.8 / 9.6% (decode / prefill / mixed); on the RTX 4060 Ti from
13.1 / 46.8 / 26.4% to 5.1 / 2.5 / 10.0%. It does not help everywhere: mixed steps of the RTX PRO 6000's
Qwen3-30B-A3B at TP2 go from 4.3% to 16.6%, as the decode and prefill scales differ there (0.71, 0.98).
Sliding-window layers (Mistral, Qwen2 past `max_window_layers`, `sliding_attention` in `layer_types`) are priced
over the window only; a config with a window but no layer layout is refused.

## 3. End to end

`augur bench` against real `vllm bench serve` with the same arguments
(random dataset, 1,024-token prompts, 128-token outputs, 300 requests, seed 0,
`--ignore-eos`, async scheduling). Error of augur, KV size from each real
server:

| Rate | Throughput | Mean TTFT | Median TTFT | Mean TPOT |
| --- | --- | --- | --- | --- |
| 2 req/s (light) | +0.5% | −5.6% | −5.6% | −1.9% |
| 6 req/s (knee) | +0.8% | −11.6% | −28.6% | −1.4% |
| 12 req/s (overloaded) | +2.0% | −3.5% | −2.7% | −2.1% |

(2026-12-26; with the 8 ms of delivery before that date, mean TTFT was −1.3 / −11.3 / −3.4%: section 8.)

The same traces replayed against the real server, augur run normally (not
replayed), mean TTFT / TPOT / latency:

| Run | Error | Median per-call error (absolute) |
| --- | --- | --- |
| ShareGPT 300, sync | +0.2 / −0.2 / 0.0% | 0.7 / 0.9 / 0.4% |
| SWE-bench sessions (765 calls), sync | +0.4 / 0.0 / +0.2% | 7.3 / 5.9 / 4.9% |
| ShareGPT 300, async | +1.7 / +1.1 / +1.5% | 2.6 / 1.2 / 1.5% |

Without the CPU term (`--step-cpu-us 0`) the sync rows are −3.3 / −3.4 / −3.3%
and −4.4 / −2.9 / −3.8%. SWE-bench's per-call errors stay larger because
sessions compound small timing differences.

The two ShareGPT runs were made with a trace client that capped itself at 100
open connections (fixed since), so most of their calls queued in the client
first; both systems were throughput-bound, and the per-call times still agree.

**The API server and the client.** augur simulates the engine, and adds two
constants around it, measured on the 6 req/s run by lining up the client's
send times with the engine's step log (same clock):

- `--frontend-latency-ms`, default 1.5, plus `--frontend-us-per-token`, default 0.23: client send to the engine process (HTTP, parsing, hand-off) for
  token-id prompts, which the trace client sends. Measured 2026-12-29 with single made-up requests on an idle engine (`scripts/frontend_tokens.py`, 165
  requests, median): 1.5 / 1.7 / 2.4 / 3.6 / 6.1 ms at 256 / 1,024 / 4,096 / 8,192 / 20,000 tokens. Until then augur used 3.4 ms + 3.0 us, from text
  prompts, and so sent a 20,000-token prompt 57 ms late.
- `augur bench` stands for text prompts, which the server also tokenizes: 2.8 ms + 1.8 us a token (intake 3.0 / 5.1 / 11.3 ms at 256 / 1,024 / 4,096 tokens
  on an idle engine; the November run gave 3.5 / 5.9 / 14 ms with a slower CPU setting).
- `--delivery-latency-ms`, default 2 (8 until 2026-12-26): engine emits a token to the client
  having it (output processing, detokenization, streaming, client parse). It
  does not accumulate: mean client inter-token latency equals the engine's. It grows with the step's batch: median
  1.0 ms with one request in the step, 1.0-1.3 with 2 to 7, 2.2 with 8 to 23, 3.5 with 24 to 47 and 6.1 from 48 (first
  tokens 1.2, 1.9 and 4.2 ms at light load for 256, 1,024 and 4,096-token prompts, 8.1 at 6 req/s). The old default was
  the 6 req/s value, applied at every load. A constant of 2 is right at light load, where TTFT is short enough to show it.

The rest of the delay before a request is scheduled, 63 ms on average in that
run and growing with load, is not the API server: the engine takes new
requests only between steps. augur's engine loop reproduces that wait.
Replaying the real run with each request arriving at its client send time
plus a constant 6 ms, instead of at its logged engine arrival, still gives
775 of 778 steps with identical decisions (726 with no delay, 549 with 15 ms).
Without the two constants light-load TTFT reads 12% low (−11.7% mean at 2
req/s). (These figures are from November, with the constants of then.) Both were
measured with vLLM 0.33 on an i7-12700; other hosts will differ.

**KV offload against real vLLM.** SWE-bench 50 sessions with a 16 GiB CPU
tier, Qwen3-1.7B, RTX 4060 Ti; augur at the measured PCIe rate (12.7 GB/s
CPU to GPU, 12.1-13.0 GB/s GPU to CPU). Error of augur:

| Run | Mean TTFT / TPOT / latency | Median per-call TTFT / TPOT / latency (absolute) | Prefix-hit rate, real vs augur |
| --- | --- | --- | --- |
| sync | −3.2 / −1.6 / −2.9% | 12.6 / 6.5 / 7.4% | 47.8% vs 48.5% |
| async | −4.0 / −1.3 / −3.2% | 12.9 / 5.7 / 6.9% | 51.5% vs 53.0% |

**Contention on one GPU** (`scripts/contention_bench.py`, RTX 4060 Ti):
copies run at 12.7 GB/s to the GPU and 13.1 GB/s from it, flat from one KV
block (1.84 MB) to 64 MB. With both directions at once, GPU-to-CPU copies lose
14-15% and CPU-to-GPU copies about 1%; two CPU-to-GPU streams split the link
evenly. A memory-bound decode-like forward is 7% slower while a 512 MB copy to
the GPU runs, 5% with a copy from it, 11-12% with both. The real offload logs
agree: stores that finished in the same step as a load ran 15% slower (10.4 vs
12.1-12.3 GB/s); loads were unaffected. On this trace transfers overlap about
5% of the run, so contention costs under 0.5% of step time here; it matters
when transfers are active most of the time, or when GPUs share a host.

**Two GPUs offloading at once** (`scripts/contention_bench.py --two-gpu`).
The test host has two RTX 4060 Ti on one PCIe host bridge with no switch: GPU0
on the CPU's root port, GPU1 behind the chipset, at about half GPU0's copy
rate (6.6 GB/s each way; its clock lock does not affect copies). With the host
otherwise idle, the two GPUs do not slow each other in any combination of
directions: each keeps its single-GPU rate within 1%, 35.8 GB/s in total with
all four directions active. The only slowdown is the single-GPU one (a
GPU-to-host copy beside a host-to-GPU copy on the same GPU loses 15-17%). With
four processes streaming host memory, they contend: both GPUs copying the same
way fall to 14 GB/s in total (GPU1 −56%, GPU0 −11 to −13%), and all four
directions to 24 GB/s (−33%). Offload on a host busy with memory-bound CPU
work, or through a chipset slot, should not be priced at the single-GPU rate.
Measured with other users' jobs on the host (load 9-15); this host only.

**Speculative decoding timing** (ngram k=3, ShareGPT 300, RTX 4060 Ti,
GPU 0; acceptance from the real log: 1.25 drafts accepted per step, augur's
per-position `--spec-accept-rate` 0.62). With the shipped profile, which holds
attention only at query length 1, a verification step is priced as a
one-token decode, and augur comes out 24-29% too fast (mean TTFT / TPOT /
latency async −24 / −26 / −25%, sync −28 / −29 / −28%). The gap grows with
context and with the number of requests, not per step: FlashAttention with
1 + k queries per request costs 1.4-1.9x a one-token decode at the same
context (0.35-0.5 us per context token), while vLLM's ngram proposer takes only
0.1-0.25 ms per step on the CPU, and async does not hide the gap. Pricing
attention from a profile made with `--decode-q-lens 1,4` (a 19-minute
`augur.profile` run) brings step totals to 0.92 (async) and 0.87 (sync) of the
measured, and the runs to +1.9 / −5.8 / −1.3% (async) and −3.7 / −9.6 / −6.1%
(sync). A further 160-210 us per request per step remains (rejection sampling,
bookkeeping); `--spec-us-per-request` (default 100) adds it: +10.4 / +0.7 /
+6.3% async, +3.6 / −3.8 / +0.6% sync. Decisions replay exactly (1,760 / 1,760
and 1,653 / 1,653 steps).

The shipped profile now has attention at query lengths 1, 2 and 4 (since
2026-11-23; fork e8625e0): the shipped q=1 tables and skew fit unchanged,
plus the q=2 and q=4 attention and skew tables of the 2026-11-21 re-profile
(query lengths in between use the nearer, ties going down). Prices of steps
without speculation are identical to before. On the same two runs, with the
defaults (`--spec-us-per-request` 100), mean TTFT / TPOT / latency:

| Run | Shipped profile before (q=1) | Now (q=1,2,4) |
| --- | --- | --- |
| ngram k=3, async | −16.3 / −20.4 / −17.8% | +8.9 / −1.0 / +4.7% |
| ngram k=3, sync | −21.0 / −23.3 / −21.6% | +2.2 / −5.4 / −0.9% |

A wholly new profile from that run is no better: its other tables moved up
to 5% from the shipped ones (run-to-run drift of the GPU) and step checks on
the non-speculative runs got worse (predicted / measured 0.965 → 0.961
ShareGPT, 0.973 → 0.955 SWE-bench), so only the q=2,4 tables were taken.

**Knee TTFT** is the hardest metric. With the real engine arrivals held fixed
(`--replay-arrivals`), median TTFT is 1,111 ms with the real step times and
855 ms with the profile's, although every step class is priced within ~1%. At
the knee a request's TTFT is set by a backlog built over tens of seconds, so
a 1% step difference becomes a ~23% median TTFT difference. Two identical
real runs differed by 8% in median TTFT, and augur's own result moves by a few
points with changes that should not matter (−26.7% to −30.6% in an earlier sweep across CPU-term
values that leave every other metric alone). A point estimate here is not
meaningful, from augur or from one real run; step pricing is already at the
hardware's repeatability (section 2).

So `augur bench` reports a range: it reruns the trace with step times at −1%
and +1% (`--sensitivity`, default 1; the profile's accuracy) and prints how
far each metric moves. On this benchmark:

| Rate | Median TTFT at −1% / 0 / +1% | Spread | Real runs |
| --- | --- | --- | --- |
| 2 req/s | 123 / 124 / 125 ms | 1.8% | 125 ms |
| 6 req/s (knee) | 750 / 927 / 1,308 ms | 60% | 1,289 and 1,186 ms |
| 12 req/s | 9,547 / 9,778 / 9,902 ms | 3.6% | 10,043 ms |

A large spread marks an operating point where no single number, simulated or
measured, is reliable.

**Held-out workloads.** Four real runs on workloads none of augur's terms were fitted on (generators in
`scripts/baselines/overlap_workloads.py`, seeded), each replayed step for step (12,952, 6,316, 10,068 and 4,354
steps), with augur's normal run against the real client, mean TTFT / TPOT / latency, and stepcheck's
predicted / measured:

| Workload | augur error | Steps priced |
| --- | --- | --- |
| ShareGPT with bursty arrivals (gamma, CV 4, ~1 req/s), async | +1.5 / +3.1 / +3.0% | 1.019 |
| 100 prompts of 12k-24k tokens, sync | +4.1 / +0.2 / +2.1% | 0.984 |
| SWE-bench 50 sessions arriving 5x faster, sync | +1.1 / +0.4 / +0.9% | 0.989 |
| Short per-user prompts (60 users, partly shared prefixes, 5 req/s), sync | +23.0 / +7.9 / +8.1% | 0.959 |

On the per-user run the GPU price is close but the fixed 2 ms CPU term overprices its short (~19 ms) decode steps;
the same workload at 10 req/s, where the engine never idles, is +6.4 / +1.9 / +2.0%. With the 1.3 ms term (since
2026-11-24) the per-user run is +20.4 / +3.2 / +3.4%. Why (2026-11-24, from its logs): vLLM's CPU time per step there
is 0.69 ms (median, steps less the profile's price; 1.4-1.9 ms on ShareGPT, SWE-bench and the long prompts), and the
engine is busy 99.7% of the time, so the term's 0.6 ms on 19 ms steps is a 3% throughput loss. At the run's own 0.69
ms TPOT and latency come to −1.0 / −0.8%, but TTFT stays +16%. No per-step form fits every run better than the
constant: with each run held out, a term per ms of GPU time gives mean / worst step-time error 1.8 / 4.5% across the
15 sync runs, and a term proportional to GPU time alone 2.5 / 6.1%, against 1.3 / 3.4% for the constant. The rest of
the TTFT gap is outside the engine. The engine takes a request only between steps (its log's add is 0.01 ms before
the next schedule), so the real time from send to add holds the wait for the step in flight: 14.9 ms mean, spread
over a step (p10 6.2, p90 22.4 ms), while delivery from the logged first token to the client is about 0 ms. augur
simulates that wait in its engine and also adds its front end (3.4 ms + 3 us per token) and 8 ms of delivery, which
was measured on an async run, where tokens leave the engine only after the next launch. Half a step (~7-10 ms of a
44 ms TTFT) is counted twice. **Corrected 2026-12-26:** the cause is not the scheduling mode. Async runs show the same
small constant; the 8 ms was a large batch's delivery. With 2 ms the run is +6.8% TTFT. Long-TTFT runs do not show it (it
is under 1% of their TTFT). Making the bursty run replay
exactly needed a fix: after a launch that stalled the real engine's loop, replay now waits for the next logged
schedule.

**What if one setting changed?** Pairs of real runs of the same workload that differ in one setting test this held
out: augur is calibrated on run A (`python -m augur.verify.calibrate`: one GPU-time scale per step class, so each
class's total matches A; `--step-class-scales` applies it) and predicts run B. Mean absolute error over ten metrics
(mean / p50 / p99 TTFT, TPOT, latency, and throughput), for B itself and for the effect B / A, augur uncalibrated /
calibrated / BLIS given the same calibrated price:

| Change from A | Error of B | Error of the effect B / A |
| --- | --- | --- |
| ShareGPT 300: fcfs → priority | 2.2 / 1.8 / 1.8% | 2.2 / 1.7 / 1.6% |
| ShareGPT 300: KV cut to 520 blocks | 4.9 / 4.4 / 4.4% | 5.0 / 4.3 / 4.1% |
| ShareGPT 300: prefix caching off, 512-token budget | 0.8 / 0.9 / 0.9% | 0.5 / 0.6 / 0.6% |
| SWE-bench 50: KV cut to 1,550 blocks | 2.6 / 3.0 / 3.8% | 4.1 / 3.2 / 3.2% |

Large effects come out at their size: at 520 blocks mean TTFT grows 5.1x (real 4.9x) and throughput falls to 0.32x
(real 0.33x); priority scheduling's p99 TPOT grows 2.25x (real 2.23x). Calibration moves the error by about half a
point here because the profile is already within 1-3% on the base runs; what is left is the per-step CPU time at
batch sizes the base run never had. With the same price BLIS predicts the same effects, as its scheduler is exact
on these runs (section 5). The ShareGPT base was recorded with the client's old 100-connection cap; simulating it
as recorded or unthrottled differs by under 1%.

Calibration needs `--workload` when the profile prices shared KV blocks (the RTX 4060 Ti one does). Until
2026-11-24 it fitted the scales without that discount while augur's runs applied it, so the discount counted twice:
on the overlapping-prompt tenants run the decode scale came out 0.62 instead of 0.96 and step time 29% short. On the
ShareGPT and SWE-bench runs above sharing moves prices by at most 0.2%, so the table stands.

**Where the error comes from** (`python -m augur.verify.breakdown`). For each
real run, augur's error (its normal run minus the real one) splits exactly into
three parts, from three more runs of the same requests: the real log replayed
with its step durations (decisions identical); the logged schedule re-timed
with augur's step prices and CPU terms (no decisions taken); and augur's own
run with the first calls reaching the engine when they did in the real run.

- **Outside the step loop:** front end, delivery, the client, the arrival process.
- **Step time:** the re-timed schedule minus the replay.
- **Decisions:** augur's own batches, preemptions and prefix hits minus the re-timed schedule.

Every simulated run is measured on the client's side, and a session's later
calls follow augur's own loop. Mean TTFT / TPOT / latency, % of the real value:

| Run | Total | Outside | Step time | Decisions |
| --- | --- | --- | --- | --- |
| ShareGPT 300, sync | +0.4 / −0.4 / +0.1 | +0.2 / −0.2 / 0.0 | +0.3 / −0.2 / +0.1 | −0.1 / 0.0 / 0.0 |
| ShareGPT 300, async | +1.7 / +1.1 / +1.5 | −0.1 / 0.0 / 0.0 | +1.7 / +0.9 / +1.3 | +0.1 / +0.2 / +0.2 |
| ngram k=3, sync (GPU 0) | −10.2 / −14.7 / −11.9 | 0.0 / 0.0 / 0.0 | −7.3 / −7.5 / −7.4 | −2.9 / −7.1 / −4.5 |
| ngram k=3, async (GPU 0) | −4.2 / −11.1 / −7.1 | −0.2 / −0.2 / −0.2 | −4.2 / −4.3 / −4.2 | +0.1 / −6.6 / −2.7 |
| SWE-bench 50, sync | +0.1 / −0.3 / −0.2 | −0.8 / +0.4 / −0.4 | +0.2 / −0.3 / 0.0 | +0.7 / −0.4 / +0.2 |
| SWE-bench 50, async | −0.8 / +0.1 / −0.6 | −0.7 / +0.4 / −0.3 | +0.2 / −0.3 / 0.0 | −0.3 / 0.0 / −0.4 |
| SWE-bench 50, offload, sync | −3.4 / −2.3 / −3.0 | +1.2 / +0.2 / +0.9 | −2.2 / −2.0 / −2.2 | −2.3 / −0.5 / −1.7 |
| SWE-bench 50, offload, async | −2.8 / −0.2 / −2.1 | −0.5 / +0.6 / −0.1 | −1.5 / −1.5 / −1.5 | −0.8 / +0.7 / −0.4 |
| bench 1,024/128 at 6 req/s | −10.0 / −1.4 / −2.6 | −0.5 / 0.0 / −0.1 | −7.0 / −0.7 / −1.6 | −2.5 / −0.6 / −0.9 |

Without speculation, step time and decisions each stay within about 2% of the
mean. The ngram runs are the exception. Their step-time error (−4 to −7.5%)
is the price of the verification steps. With acceptance drawn from a rate
(the table above), decisions dominate their tails (median TTFT −24 / −22%, p99
TPOT −16 / −14%).

**A cost per draft token (2026-12-26).** vLLM computes logits for every request plus every draft token of a step
(`total_num_logits` in its model runner), and samples them. augur charged a flat 180 us per request, fitted at k=3, so
over the 32 ngram runs at k=1 to 5 it was up to 9% slow at k=1 and 6% fast at k=5. It is now `--spec-us-per-draft-token`,
56 us (54-58 with any one workload left out). Attention at a draft length the profile lacks (it has 1, 2 and 4 tokens per
decode) is on the line through the two profiled ones, not the nearest one's. Together, on the workload left out of the
fit, the mean error of a run's step time falls to 1.10% (1.67% with the nearest table). Mean TTFT / TPOT / latency /
throughput error over the 32 runs: 4.8 / 3.1 / 3.7 / 3.0% before, 2.6 / 1.5 / 1.8 / 1.4% after. The figures below predate this.

**Token-faithful speculation.** When a call's output tokens are known (recorded
in the trace, or `--replay-tokens` from a real run), the simulated model emits
them, and the drafts are those vLLM 0.33's V2 runner makes (a numpy mirror of
its two Triton n-gram kernels, checked against the kernels run in Triton's CPU
interpreter), verified greedily against the real next tokens. Over every logged
decode step of the two real ngram runs, it reproduces each request's accepted
count exactly: 88,640 / 88,640 request-steps (sync) and 88,562 / 88,562 (async);
vLLM's CPU NgramProposer, which takes the earliest of equal matches where the
kernel takes the latest, matches 89%. With it, the decisions part of the two
runs falls to +0.1 / +0.2 / +0.1% (sync) and +0.6 / +0.3 / +0.4% (async) of
mean TTFT / TPOT / latency (from +9.2 / +2.3 / +6.4% and +12.9 / +3.4 / +8.8%
with the rate), every p50/p90/p99 within ±1.5%, and the error left is step
time: mean latency −7.6% (sync) and −3.7% (async). The rate-based totals were
closer only because the two errors cancelled. Since 2026-11-24 `--spec-us-per-request` is 180 us, not 100 (the two
runs' verification steps fit 213 sync, 144 async; each fit applied to the other run leaves −5.2 / +3.1% of step
time): step time is −3.1% (sync) and +1.2% (async) of mean latency, and the totals are −2.7 / −3.5 / −3.1% and
+2.2 / +1.1 / +1.7% mean TTFT / TPOT / latency. What is left grows with context, which points at the q=4 attention
table. In the offload
runs, transfer stalls are not re-timed, so they count under decisions.
On the five runs at the end of the section 1 table (KV cut down, priority, prefix caching off), decisions stay
within ±1.3% of every mean and step time carries the error: mean latency +5.1 / +1.2% with 520 KV blocks (sync /
async), +3.4% on SWE-bench with 1,550 blocks, +2.0% with priority, 0.0% with prefix caching off and a 512-token
budget. The re-timed schedule had to wait for a request the real engine already had
in one step of three runs (14-447 ms), and in no other run. p50/p90/p99 rows
are in the tool's CSV.

## 4. Against LLMServingSim

**Same real runs, same profile and KV size** (error vs real vLLM):

| Run | Metric | LLMServingSim | augur |
| --- | --- | --- | --- |
| ShareGPT 300, sync | mean TTFT / TPOT / latency | −3.3 / −3.4 / −3.4% | +0.2 / −0.2 / 0.0% (−3.3 / −3.4 / −3.3% without the CPU term) |
| ShareGPT 300, async | mean TTFT / TPOT / latency | +1.4 / +0.9 / +1.2% | +1.7 / +1.1 / +1.5% |
| SWE-bench sessions (765 calls), sync | mean TTFT / TPOT / latency | −4.5 / −2.1 / −3.6% | +0.4 / 0.0 / +0.2% |
| SWE-bench sessions, sync | session duration, median per-session error | 3.7% | 0.9% |
| SWE-bench sessions, async | mean TTFT / TPOT / latency | −0.4 / −0.6 / −0.4% | −0.8 / +0.1 / −0.6% |
| SWE-bench sessions, async | median per-call TTFT / TPOT / latency (absolute) | 8.7 / 8.2 / 6.1% | 9.1 / 7.0 / 6.1% |
| ShareGPT 300, ngram k=3, async (q=1 profile) | mean TPOT | −25.5% | −26.3% |
| random 2 req/s | mean TTFT / TPOT | −11.9 / −1.9% | −1.2 / −1.9% |
| random 6 req/s | mean / median TTFT, TPOT | −1.1 / −20.8%, +1.2% | −11.2 / −28.1%, −1.4% |
| random 12 req/s | mean TTFT, TPOT, throughput | −1.2%, +0.4%, +0.6% | −3.4%, −2.1%, +2.0% |

At 0.2 sessions/s the async SWE-bench engine is rarely saturated and the two
schedulers agree. Higher session rates do not separate them either. These are SWE-bench 50 runs at 0.5, 1.0 and
2.0 sessions/s, sync and async: six real runs (2026-11-25), each replayed exactly (9,995-10,591 steps). augur is
within −0.3 to +2.2% of real mean TTFT, TPOT and latency, and LLMServingSim within −1.6 to +3.4%:

| Rate | augur, sync | LLMServingSim, sync | augur, async | LLMServingSim, async |
| --- | --- | --- | --- | --- |
| 0.5 sessions/s | +0.8 / +0.2 / +0.8% | −1.2 / −0.9 / −1.0% | +1.0 / +2.2 / +1.2% | +1.7 / +3.4 / +1.8% |
| 1.0 sessions/s | +0.9 / −0.3 / +0.7% | −0.6 / −1.6 / −0.8% | +1.3 / +1.6 / +1.2% | +0.2 / +1.6 / +0.6% |
| 2.0 sessions/s | 0.0 / +0.3 / −0.1% | −0.9 / −1.3 / −1.3% | +0.8 / +1.0 / +0.8% | +0.7 / +2.1 / +1.0% |

Cells are mean TTFT / TPOT / latency, off real.
- Real vLLM is saturated from 0.5 sessions/s: mean TTFT is 24-26 s and the run lasts 870-900 s at every rate.
  With 24k-token contexts only a few requests fit in the KV cache, so the batch is set by KV, not by the rate. A
  smaller KV cache, not a higher rate, is what would stress the two schedulers.
- Preemptions (real / augur / LLMServingSim) are 12-20 / 13-20 / 15-24.
- The exception is augur at 2.0 async, with 7 against 20 real. Replay is exact there, so step time is the cause; not
  yet traced.
- Percentiles are within about ±5%, except p99 TPOT: +6 to +10% for augur, up to +10% for LLMServingSim.
- LLMServingSim takes 21-35 s a run (304 MB), augur 7-11 s. With speculation and a q=1 profile both price verification
steps as one-token decodes (section 3); the fork reads the shipped q=2,4
tables as augur does.
On sync runs and at light load augur is closer: LLMServingSim has no term for
vLLM's CPU time, the API server or the client. On loaded async runs the two
are equally close. LLMServingSim's async runs come out
~1% slower than augur's (cause not yet known); the real 6 and 12 req/s runs
were also ~1% slower than the profile, so it lands closer there, and further
on async ShareGPT, where the real run was faster than the profile. Its
scheduler is its own reimplementation; augur's decisions are vLLM's
(section 1).

**Same simulated hardware, scheduler only** (`tests/test_vs_llmservingsim.py`,
RTX PRO 6000 profiles; `--lss-loop-compat` reproduces LLMServingSim's loop
timing, which is not vLLM behaviour; CPU, front-end and delivery terms at 0). Calls with identical TTFT, TPOT, latency and end
time, to the ns:

| Case | Identical calls |
| --- | --- |
| ShareGPT, Llama-3.1-8B, TP1 and TP2 | 300 / 300 |
| SWE-bench, Qwen3-30B-A3B MoE, TP1, TP2 and TP4 (projected bundle) | 765 / 765 |
| ShareGPT, Qwen3-30B-A3B, DP2 + EP2 (fork or shipped tables) | 300 / 300 |
| ShareGPT, 2 engines, round-robin | TPOT 300 / 300; others 150 / 300 |
| ShareGPT, async scheduling | 128 / 300 TTFT |

Where they differ, LLMServingSim departs from vLLM:

- **Idle loop.** An idle LLMServingSim cluster advances in 1 ms quanta, and a
  second idle instance sees a new arrival only at ASTRA-Sim's next event (the
  2-engine offset above). vLLM admits at once.
- **Async scheduling.** When a request finishes in step k, vLLM (building k+1
  during k) cannot free its slot until k's output is processed, so a waiting
  request starts at k+2. LLMServingSim admits it at k+1.
- **PD disaggregation.** LLMServingSim's TTFT is the prefill finishing. In vLLM
  the first token comes from the decode engine after the KV pull and a
  one-token recompute: mean TTFT 152 ms sync and 207 ms async against
  LLMServingSim's 56 ms (2.7x and 3.7x; 1 prefill + 1 decode engine,
  Llama-3.1-8B, max_num_seqs 1024). augur's prefill finishes at 56.2 ms, as
  LLMServingSim's does. The async-loop fix of 2026-11-18 moved async PD by 0.5%
  mean TTFT and left sync PD identical. LLMServingSim's decode instance also
  ignores `max_num_seqs`.
- **Profile range.** LLMServingSim's session-scale branch (a4053bc) prices
  Llama-3.1-70B H100 attention from the bundle's v0 surfaces; the fork and
  augur read attention.csv from the same bundle. Inside the profiled range
  (KV up to 2,048 tokens) the two agree to 0.2% median TPOT; beyond it they
  extrapolate differently, by tens of percent per lookup. On sessions with
  contexts up to 33k, call-for-call TPOT is 18% apart (median) with identical
  scheduling. Neither extrapolation has been measured; augur now warns and
  reports `steps_beyond_profile` when a run leaves the profile's range.

## 5. Against BLIS, Frontier and Vidur, with the same step times

`scripts/baselines/` gives each simulator augur's step price (the same function, checked equal to
`augur.verify.stepcheck` on all 3,402 and 11,030 steps of two runs), the same KV block count, batch limits and CPU
term, and zeroes their own CPU, front-end and host-overhead terms, so what differs is how each decides. Simulators:
BLIS (inference-sim fe42284, a Go port of vLLM 0.33's scheduler with a per-step oracle against vLLM's classes;
patched to take the price and block count from outside), Frontier (db5a85b, a discrete-event simulator mirroring
vLLM v1's scheduler) and Vidur (abae7f6, its sarathi scheduler; its vllm scheduler cannot run prompts longer than
the token budget). Frontier and Vidur have no async scheduling, speculative decoding or KV offload. BLIS refuses ngram
speculation with async scheduling, takes a mean acceptance length, and takes prefix sharing as prefix groups.

**With the real arrivals and the real step durations**, only the scheduler and memory manager differ. E2E mean
against the real engine (TTFT in brackets), first step that differs from the real log, steps identical:

| Run | augur | BLIS | Frontier | Vidur |
| --- | --- | --- | --- | --- |
| ShareGPT 300, sync | 0.0, none, 100% | +0.3 [+1], 836, 57% | 0.0 [+4], 100, 14% | +3.8 [+26], 51, 8% |
| ShareGPT 300, async | 0.0, none, 100% | +0.5 [+3], 10, 43% | n/a | n/a |
| SWE-bench 50, sync | 0.0, none, 100% | +6.3 [+9], 134, 33% | −7.5 [−15], 312, 31% | +180 [+284], 134, 14% |
| bench 1,024/128 at 6 req/s | 0.0, none, 100% | +0.9 [+8], 12, 45% | n/a | n/a |
| ngram k=3, sync | 0.0, none, 100% | +8.3 [+13], 70, 5% | n/a | n/a |

BLIS's first difference on ShareGPT comes from its input, not its scheduler. A request first scheduled at step 836
shares 1,072 prompt tokens with an earlier one, so vLLM schedules 830 tokens. BLIS takes prefix sharing as groups
with one shared length each; this request's group gets the group minimum of 416 tokens, so BLIS schedules 1,486. On
SWE-bench, step 134 is a round its session format cannot express (a prompt shorter than the previous prompt plus
output; 64 of 715 later calls). Frontier preempts early (two requests at step 100 that vLLM keeps running).

**Each simulator's own run** (normal arrivals, augur's price), E2E mean against the real client, % (TTFT in
brackets); preemptions counted from the step logs:

| Run | augur | BLIS | Frontier | Vidur | Preemptions real / augur / BLIS / Frontier / Vidur |
| --- | --- | --- | --- | --- | --- |
| ShareGPT 300, sync | +0.1 [0] | +0.1 [0] | +3.9 [+5] | +4.1 [+7] | 177 / 178 / 177 / 247 / 202 |
| ShareGPT 300, async | +1.5 [+2] | +1.2 [+2] | n/a | n/a | 191 / 184 / 171 / – / – |
| SWE-bench 50, sync | −0.2 [0] | +0.8 [+2] | +3.7 [+5] | +205 [+319] | 18 / 12 / 14 / 403 / 48 |
| SWE-bench 50, async | −0.6 [−1] | +0.3 [+1] | n/a | n/a | 18 / 23 / 16 / – / – |
| bench 1,024/128 at 6 req/s | −2.6 [−10] | −2.1 [−9] | +5.1 [+16] | +9.0 [+31] | 17 / 18 / 21 / 14 / 17 |
| ngram k=3, sync (GPU 0) | −1.0 [+2] | −0.6 [+2] | n/a | n/a | 159 / 148 / 157 / – / – |
| ngram k=3, async (GPU 0) | +4.4 [+9] | refused | n/a | n/a | 159 / 150 / – / – / – |
| SWE-bench 50, offload 16 GiB, sync | −3.3 [−4] | +10.3 [+13] | n/a | n/a | 19 / 20 / 16 / – / – |
| SWE-bench 50, offload 16 GiB, async | −3.2 [−4] | +12.2 [+15] | n/a | n/a | 14 / 16 / 16 / – / – |

Frontier and Vidur ran bench 1,024/128 (an async real run) with sync semantics. BLIS's offload rows differ by its
own transfer queueing model (the link rate is the same 12.7 GB/s). Of the real run's preempted requests, BLIS
preempts 84% on ShareGPT sync (augur 97%) and 6% on SWE-bench sync. So on these runs, which have mild memory
pressure (14-191 preemptions), a faithful port such as BLIS lands within about 1% end to end on plain runs, while
Frontier and Vidur miss by 4-205%. `scripts/baselines/run.sh RUN` reruns a row (`AUGUR_RUN_DIR` and
`AUGUR_WORKLOAD` take any other real run); the simulators' checkouts live outside the repo (`~/baselines`).

**Under memory pressure, priority and prefix caching off** (the last five runs of the section 1 table). Replay with
the real step durations: E2E mean against the real engine (TTFT in brackets), first differing step, steps
identical; then preemptions real / BLIS / Frontier / Vidur in the simulators' own runs:

| Run | BLIS | Frontier | Vidur | Preemptions |
| --- | --- | --- | --- | --- |
| ShareGPT, 520 KV blocks, sync (31,931 steps) | 0.0 [0.0], none, 100% | −0.7 [−0.8], 98, 18% | +7.7 [+8.0], 98, 6% | 228 / 218 / 319 / 696 |
| ShareGPT, 520 KV blocks, async | 0.0 [0.0], 9, 92% | n/a | n/a | 225 / 221 / – / – |
| SWE-bench 50, 1,550 KV blocks, sync | +5.1 [+4.7], 134, 31% | −9.9 [−12.0], 325, 16% | +1,011 [+1,104], 134, 3% | 25 / 29 / 580 / 128 |
| ShareGPT, priority, sync | 0.0 [0.0], none, 100% | 0.0 [−2.3], 93, 11% | n/a | 169 / 172 / 220 / – |
| ShareGPT, prefix caching off, 512-token budget | 0.0 [0.0], none, 100% | −0.1 [+0.3], 179, 19% | +4.3 [+1.7], 203, 11% | 158 / 162 / 520 / 240 |

BLIS reproduces every step of the sync, priority and prefix-off runs, all 228, 169 and 158 preemptions included:
it is a faithful copy of vLLM 0.33's scheduler. Priority needed a patch to its host (`blis_priority.patch`; as
checked out it sends every request at priority 0 and refuses a priority policy). With the cache this small,
prefix sharing nearly vanishes (0.7% hits), and with it the input that BLIS's prefix groups cannot express. Its
remaining differences are all outside the scheduler: what its inputs cannot say (prefix sharing beyond one length
per group, session prompts that are not the previous prompt plus output) and timing (async step 9: a request that
arrived 10 us before vLLM's next schedule, in the 69 us of host time between steps that BLIS does not model).
Frontier preempts 1.3-23x as often as vLLM and Vidur 1.5-5x, and neither follows vLLM's steps past 98-325.

**Prompts that overlap in part** (`scripts/baselines/overlap_workloads.py`, seeded; prompts assembled from disjoint
ShareGPT and SWE-bench token ids so that they share tokens only where the pattern says): multi-tenant system prompts
under a common preamble (400 requests), few-shot prompts drawing different example subsets (350), RAG prompts with
shared documents (350), and agent sessions that share a system prompt and trim their context in ~20% of rounds (28
sessions, 330 calls). Real runs on GPU 0 (sync, normal KV size), prefix-hit rate 0.65 / 0.38 / 0.37 / 0.68; augur
replays them exactly (1,578, 1,636, 1,887 and 5,560 steps). BLIS gets the best prefix-group encoding we could build
(`BLIS_ENCODING=best`: groups chosen by local search to minimise mis-stated tokens; it states 42-67% of prompt tokens
as shared against a true 43-69%; the simple encoding states 9-35%). With the real step durations, E2E mean against
the real engine (TTFT in brackets), steps identical:

| Workload | augur | BLIS (best encoding) | BLIS (simple) | Frontier | Vidur |
| --- | --- | --- | --- | --- | --- |
| Tenants | 0.0, 100% | +21.6 [+48.2], 4% | +45.9, 3% | −0.1 [−0.6], 67% | +93.0, 2% |
| Few-shot | 0.0, 100% | +11.0 [+22.1], 7% | +34.1, 5% | −0.1 [−0.3], 77% | +44.0, 4% |
| RAG | 0.0, 100% | +12.1 [+20.6], 3% | +23.8, 3% | −0.1 [−0.5], 65% | +48.3, 2% |
| Agent sessions | 0.0, 100% | +26.8 [+1,101], 59% | +53.8 [+2,255], 52% | +0.5 [+20.4], 85% | +104.5, 27% |

BLIS diverges at step 1-12 of every run, each time at the first request of a prefix group that shares a preamble,
task header or system prompt with another group, which one length per group cannot say. On the agent sessions it
also re-shares previous outputs the trimmed rounds dropped, and schedules 784k tokens against vLLM's 489k. Frontier,
which takes block hashes, gets the sharing right and lands within 1% end to end, but still leaves vLLM's steps at
step 156-351 (one admission or decode a step apart). Only the real scheduler on the real tokens reproduces every
step. In each simulator's own run (augur's prices, augur's arrivals) BLIS is within 0-3% of augur's E2E mean on the
three flat workloads (TTFT +5-9%) and +49% on the agent sessions. These comparisons used augur's price before the
shared-KV term of section 2, so against the real client every simulator was 15-85% slow here; with that term augur's
own runs are within 1.2-5% of real mean latency (tenants +5.0%, few-shot +1.5%, RAG +3.5%, agent sessions +1.2%).

**Picking a setting** (`scripts/baselines/sweep.py`, 2026-11-25). The sweep varies max-num-batched-tokens over
six values on the tenants workload (400 requests at 6/s). Each value has one real run on GPU 0 and a run of every
simulator. The metric, fixed before the results, is mean end-to-end latency, in seconds:

| Budget | Real | augur | augur, shared price | BLIS (best encoding) | Frontier | Vidur |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 58.9 | 66.3 | 113.7 | 115.7 | 113.8 | 112.7 |
| 512 | 52.5 | 57.1 | 102.0 | 97.1 | 103.6 | 123.8 |
| 1,024 | 44.5 | 47.1 | 83.2 | 81.6 | 84.5 | 122.8 |
| 2,048 | 40.8 | 42.9 | 75.7 | 75.7 | 76.0 | 129.5 |
| 4,096 | 40.3 | 42.2 | 72.7 | 73.2 | 73.3 | 115.0 |
| 8,192 | 39.8 | 42.1 | 72.6 | 72.7 | 73.7 | 111.0 |

"augur" is augur as a user runs it, with the shared-KV term of section 2. "Shared price" is the price every other
simulator gets, without that term.
- **Picking the best:** the real curve falls monotonically and flattens. augur, BLIS and Vidur pick the real best,
  8,192. Kendall tau is 1.0 for augur and BLIS, but 0.2 for Vidur, whose pick is luck. Frontier swaps the near-tie
  at the top (tau 0.87, regret 1.3%).
- **Absolute error:** only augur with the shared-KV term is close, at 3-13% above real. The rest are 70-90% above,
  because a simulator without vLLM's block ids cannot price decodes that share KV.
- **Limits:** a monotone setting cannot separate the schedulers, and there is one real run per value, so run-to-run
  noise is not measured.
- **Throughput:** a 100-configuration sweep (10 budgets × 10 arrival-rate scales), 4 runs at a time on 4 cores, does
  414 configurations an hour on augur and 431 on BLIS. Both used the same Python pricer, so this compares the
  schedulers, not BLIS's native latency model.

**Settings whose answer depends on token content** (`sweep.py spec-*`, `kv-*`, `router-*`, 2026-11-26).

*ngram speculation depth* k = 0-5. Each (workload, k) has one real run on GPU 0 (Qwen3-1.7B, sync, all overloaded):
code (20 SWE-bench sessions, 316 calls), RAG (250 requests) and chat (ShareGPT 300). Acceptance is what the
content allows, so it differs by workload: at k = 5 a decode emits 2.64 tokens a step on code, 2.03 on RAG and 2.53
on chat. Each simulator's pick of k by mean end-to-end latency, with its regret in real latency:

| Workload | Real best | augur | BLIS, one fixed acceptance (2.05) | BLIS, each run's measured acceptance |
| --- | --- | --- | --- | --- |
| code | k=5 | k=5 (0%) | k=2 (27%) | k=5 (0%) |
| RAG | k=4 | k=5 (0.9%) | k=3 (5.3%) | k=5 (0.9%) |
| chat | k=4 | k=5 (4.3%) | k=2 (14.5%) | k=4 (0%) |

- **How augur ran:** token-faithful, with the outputs recorded in the real k = 0 run. Greedy decoding gives the same
  outputs at every k, so its drafts and acceptance come from the text, as on the GPU. By mean TPOT instead, regret is
  3.7-8.2% for fixed-rate BLIS and 0-1.8% for augur.
- **BLIS with one fixed acceptance rate**, the mean over all real runs (what a user would supply), picks the wrong k
  on every workload. Its ranking barely correlates with the real one: Kendall tau −0.07 to +0.33.
- **BLIS given each run's own measured acceptance**, which the user cannot know before running, picks as well as
  augur. So the error comes from the missing content, not from BLIS's scheduler.
- **Noise:** a second real run at every k (2026-11-26) gives a run-to-run spread in mean TPOT of 1.0-1.8% median and
  4.8-6.1% at most, per workload.
  - augur's picks hold within that noise on all three workloads. On chat by latency, its k = 5 is 0.8% from the real
    best k = 4, against a 7% spread.
  - BLIS with the fixed rate stays wrong outside noise by latency: k = 2 on chat (13.9% regret), k = 3 on RAG (4.7%)
    and k = 2 on code (30.8%).
  - BLIS given each run's measured acceptance holds within noise.
- **Encoding:** BLIS got its greedy prefix-group encoding on code, since "best" broke on sessions there.

*KV size* (tenants workload, 400 requests, 1,000-5,334 blocks, one real run each). This setting is monotone too: every
simulator picks the largest cache. augur is within −0.7 to +6.1% of real mean latency at every size; BLIS is 36-86%
high.

*Router choice* (simulated only). Round-robin, cache-aware and kv-aware ran on overlapping-prompt cells at 64, 256 and
1,024 engines. BLIS ran its nearest configurations (round-robin, its default scorers, precise prefix-cache
routing), which are not the same algorithms as augur's. The two rank the routers the same at 256 engines and
differently at 64 and 1,024; at 1,024 augur puts cache-aware first and BLIS puts kv-aware first. There is no real run
at this scale to say which is right.

*Router choice on 2 real engines* (2026-11-26, `sweep.py router-real`).
- **Setup:** GPU 0 and GPU 1, one `vllm serve` each, 400 tenants requests at 12 req/s. No vLLM Router binary is
  available, so each policy runs as augur's port of it in the client, over the real servers (kv-aware reads the
  servers' real KV events).
- **Replays:** augur replays every real run exactly, engine by engine.
- **Which engine each request went to, against the real run:**

| Router | augur | BLIS |
| --- | --- | --- |
| round-robin | 100% | 50% |
| cache-aware | 95% | 54% |
| kv-aware | 51% | 52% |

- **Prefix hits:** augur's rate is within 0.1-2 points of real (cache-aware 67.9 against 68.0%), and like real it
  ranks cache-aware highest. BLIS's is 1-6 points low.
- **Timing:** GPU 1 is clock-locked and about 6x slower than GPU 0. The real timings, and kv-aware's real placement
  (it shifted load to the fast GPU), therefore reflect hardware a symmetric simulation does not model. This anchors
  decisions, not which router is fastest.
- **Limits:** one run per router.

**Keeping up with vLLM** (2026-12-06, from BLIS's GitHub history through the API; nothing cloned). BLIS pins the vLLM
version it ports (`stack.json`) and names it in release notes, commits and pull requests from October 2026 on; before
that its parity commits cite no release. Four ports are stamped:

| vLLM | Released | BLIS port landed | Lag | Non-test Go lines changed | Test lines added |
| --- | --- | --- | --- | --- | --- |
| 0.31.0 | 2026-10-05 | 2026-10-13 | 8 d | 4,002 | 4,494 |
| 0.32.0 | 2026-10-18 | 2026-10-28 | 10 d | 6,348 | 5,503 |
| 0.33.0 | 2026-11-01 | 2026-11-17 | 16 d | 9,008 | 7,638 |
| 0.34.0 | 2026-11-16 | 2026-11-23 | 7 d | 735 | 878 |

- **Lag:** median 9 days from release to landing (first visible work after 4-15 days), while these releases came 13-15
  days apart: for most of each cycle BLIS models the previous vLLM.
- **Lines:** 20,093 non-test Go lines and 18,513 test lines over the four. 0.31.0 is a rules pack and config keys, not
  a scheduler rewrite (the mixed refactor beside it, +6,693/-7,245 Go, is not counted). The first three also carry
  features that landed with the port (offload tiers, LoRA, DeepSeek-V4.1), so they are upper bounds; the scheduler
  and KV files alone took 702 lines for 0.33.0, and 0.34.0 took 735 in all.
- **Caveats:** 0.34.0 was ported from a main-branch commit dated after the release, not the tag; 0.33.0 has no GitHub
  release, so its tag date is used; the work spans three BLIS repositories (inference-sim, blis-vllm, blis-schemas)
  and Go in other repositories is not counted. BLIS pinned 0.34.0 on 2026-12-06.
- **augur's own move** (2026-12-26, section 8): one code base runs 0.33.0 to 0.36.0, 0.36.0 the day after its release.
  Outside tests it took a 125-line module for the differences and 78 added lines in five other files. No scheduling
  code was written: it is vLLM's.

## 6. Research code written once for vLLM and augur

vLLM 0.33's CPU offloading manager takes its eviction policy by name from the connector's extra config
(`eviction_policy`, `cache_policy_module_path`), so a policy can live outside vLLM. `examples/kv_offload_policies.py`
holds two, written once and loaded unchanged by a real `vllm serve` (`--kv-transfer-config`) and by augur
(`--kv-offload-extra-config`): ToolWaitPolicy evicts the blocks of sessions with a request in flight first (their KV
is also on the GPU) and those of sessions waiting on a tool last; ReuseFrequencyPolicy evicts the blocks that served
the fewest requests first. Against vLLM's own LRU and ARC: SWE-bench 50 sessions, Qwen3-1.7B, one RTX 4060 Ti, sync,
GPU KV pinned to 9 GiB (5,266 blocks), an 8 GiB CPU tier (`scripts/real_offload_check.sh` with `KV_GIB`,
`OFFLOAD_GIB`, `POLICY`). One real run per policy; augur replays each step for step with the plugin loaded (11,384,
11,269, 11,390 and 11,337 steps). augur's own run, mean TTFT / latency in s and prefix-hit rate, real vs augur:

| Policy | Mean TTFT | Mean latency | Prefix hits | CPU-tier hits |
| --- | --- | --- | --- | --- |
| ToolWaitPolicy (plugin) | 17.89 / 17.75 | 29.94 / 29.61 | 33.8 / 36.4% | 21.8 / 23.1% |
| ReuseFrequencyPolicy (plugin) | 18.50 / 18.83 | 30.87 / 31.23 | 27.3 / 26.8% | 14.6 / 13.8% |
| LRU (vLLM's default) | 19.71 / 19.84 | 32.52 / 32.68 | 21.6 / 20.8% | 9.3 / 8.2% |
| ARC | 19.99 / 19.92 | 32.93 / 32.75 | 19.5 / 20.2% | 7.8 / 7.7% |

augur's mean TTFT is within 2% for every policy and it ranks them as the real runs do on mean and p99 TTFT, mean
latency and both hit rates (ToolWait 9.3% ahead of LRU on real mean TTFT, ReuseFrequency 6%); on p99 latency it swaps
LRU and ARC, which the real runs separate by 0.1%. With 16, 64 and 256 engines (session-affine routing, 50 sessions
per engine, `--replicate-sessions`) augur keeps the same order and gaps (ToolWait ~9%, ReuseFrequency ~5% ahead of
LRU); at that load per engine each engine behaves like the validated one, so this shows consistency at scale, not a
check of it. Limits: one workload, model and GPU, one run per policy, and margins only a few times augur's 1-2%
error. The ranking belongs to this configuration (a CPU tier small for the working set, long tool waits). A port such
as BLIS would need each policy rewritten first.

**Scheduler policies** (2026-11-26, `examples/scheduler_policies.py`, `scripts/sched_compare.py`). Each policy is a
vLLM Scheduler subclass in one file, loaded unchanged by a real `vllm serve --scheduler-cls` and by augur:
- FCFS, vLLM's default;
- shortest prompt first (SPF);
- earliest deadline first (EDF): deadline = arrival + 5 s + 10 ms per prompt token;
- aging shortest-first: each admission takes 4 tokens off every waiting prompt's length.

The workload is ShareGPT 300 at 2.5 req/s, Qwen3-1.7B on the 4060 Ti, async. The metric, fixed before the runs, is
mean TTFT, with p90 TTFT and SLO attainment (TTFT within the deadline) as secondary. Real / augur:

| Policy | Mean TTFT (s) | p90 TTFT (s) | SLO met | Replay, identical steps |
| --- | --- | --- | --- | --- |
| Aging shortest-first | 11.72 / 13.45 | 41.5 / 46.6 | 75.0 / 70.0% | 3,723 / 3,723 |
| SPF | 13.18 / 14.42 | 59.4 / 65.3 | 78.7 / 78.3% | 3,701 / 3,701 |
| EDF | 17.84 / 19.15 | 39.4 / 42.5 | 43.0 / 43.0% | 3,718 / 3,718 (rerecorded) |
| FCFS | 19.53 / 20.83 | 39.9 / 43.0 | 40.7 / 39.3% | 3,706 / 3,706 |

- **Rankings:** augur ranks the policies as the real runs do on all three metrics. Its mean TTFT is 7-15% high for every
  policy.
- **Replays:** every policy replays exactly.
  - EDF reads each request's arrival time, which real vLLM stamps from the wall clock and augur from the virtual
    clock.
  - Until 2026-11-26, replay used the virtual clock, so near-tied deadlines ordered differently and a different
    request was preempted at step 1,169.
  - The logging scheduler now records each request's `arrival_time`, and replay uses it. The rerecorded EDF run and
    its repeat replay exactly (3,718 and 3,717 steps).
  - With the logged times stripped, the same log diverges again (step 1,067), which confirms the cause.
- **Noise:** a second real run of each policy differs by 0.1-3.9% on mean TTFT, 0.2-3.2% on p90 and at most 0.8
  points of SLO attainment. Both real runs and augur rank the policies the same on all three metrics.
- **At 1,024 GPUs:** 100 requests per GPU at 10 req/s, 8 workers. The order on mean TTFT holds (Aging 1.86 s, SPF
  2.55, EDF 2.56, FCFS 2.96), but the run is a 10 s burst, not the validated load.
- **Porting to BLIS:** reading its Go engine, SPF already exists as `sjf`. EDF is about 20-25 lines and aging about 30
  (an `OrderQueue` each); its blis-vllm path needs about 40 more lines. Simple ordering policies are cheap to port,
  so the gain here is checking the same code against the real server, not avoiding a large rewrite.
- **Limits:** one workload, model and GPU.

## 7. Speed

Wall time simulating Llama-3.1-70B TP4 on H100s (ShareGPT 750
requests at 10 req/s, 89 s simulated):

| GPUs | augur (shipped tables) | augur (ASTRA-Sim pricing) | LLMServingSim |
| --- | --- | --- | --- |
| 16 (4 × TP4) | 10.6 s, 1.2 GB | 27 s | 8 min 06 s |
| 256 (64 × TP4) | 20 s, 1.5 GB | 44 s | 2 h 11 min |

Both simulators agree on this run (TPOT 750/750 identical at 256; rechecked 2026-11-24 with the per-hardware
memory and estimated reserve defaults, 21 s; it needs the run's cluster config, without which TPOT is 2x).
LLMServingSim runs every step through ASTRA-Sim. augur prices the collectives
of a dense model on one node itself (a closed form of ASTRA-Sim's ring
all-reduce and all-gather, identical to the binary to the ns on every tested
configuration), so these runs need no ASTRA-Sim and give byte-identical output
to the ASTRA-priced ones. At 256 GPUs about 80% of the time is vLLM's own
scheduler, KV-cache manager and output processing, 10% pricing and 13%
augur's event loop; about 6 s of the 20 s is start-up (building 64 engines).
Wall times are on a shared host (load 5-12).

ASTRA-priced runs are byte-identical to the table pricer and to each other,
including when several run at once: each augur process runs ASTRA-Sim in its
own directory. Before 2026-11-21 they shared the fork's serving/ folder through
ASTRA-Sim's tmp__mem file, which could shift concurrent runs by a few ns or
crash them. MoE (Qwen3-30B-A3B, TP1, TP2 and the projected TP4) is priced
from tables too: byte-identical to the fork on the SWE-bench runs, 8.7 s
against 14.1 s (TP1), 8.6 s against 19.4 s (TP2) and 9.0 s against 21.2 s
(TP4) per whole run. DP2 + EP2 rounds of TP1 ranks are priced from tables as
well (a closed form of ASTRA-Sim's two-rank all-gathers and reduce-scatters,
tables.py): exact on 480 random rounds over six cluster settings and on 1,000
rounds taken from fork runs. Whole runs on DP2 + EP2 write the same bytes as
through the fork: ShareGPT 300 sync and async (8.4 s against 34.8 s),
SWE-bench sessions sync (11.1 s against 159 s), and ShareGPT with KV offload
to a 16 GiB CPU tier from a 2 GiB GPU cache, sync and async (12 s against
103 s). Other DP layouts still cost about 25 ms a round through the fork
(chakra graph conversion 13 ms, ASTRA-Sim 6 ms, trace generation 4 ms); for
them the fork has no native MoE tables and falls back to its legacy EP table,
which it flags as unverified.

Multi-GPU timing has not been compared with real hardware: the collective
model is ASTRA-Sim's (ring over point-to-point links), not a measurement. On the 4060 Ti
benchmarks above augur takes 1–4 s per run against 55–152 s for the real one.

**Against BLIS** (`scripts/baselines/speed.py`; constant load per GPU, one GPU per engine, round-robin, prefix
caching off, each run pinned to two P-core threads of the i7-12700 host, 3 runs (2 at 1,024 GPUs), CPU seconds
median, startup included). augur prices Qwen3-1.7B on the 4060 Ti tables; BLIS uses its own latency model with the
nearest model in its catalog (qwen3-14b on H100), so its step counts differ by up to ~15%:

| Workload | GPUs | augur CPU s / RSS | BLIS CPU s / RSS | augur steps per CPU s | BLIS steps per CPU s |
| --- | --- | --- | --- | --- | --- |
| ShareGPT (12 requests per GPU) | 16 | 14.5 / 1.4 GB | 1.1 / 0.2 GB | 1,441 | 19,371 |
| | 256 | 77.7 / 1.9 GB | 18.4 / 3.0 GB | 4,363 | 18,772 |
| | 1,024 | 341 / 3.5 GB | 152 / 29.6 GB | 3,934 | 9,016 |
| SWE-bench (1 session per GPU) | 16 | 14.8 / 1.4 GB | 1.7 / 0.2 GB | 2,780 | 19,981 |
| | 256 | 80.0 / 1.7 GB | 25.5 / 1.5 GB | 7,200 | 18,620 |
| | 1,024 | 618 / 2.6 GB | 192 / 7.4 GB | 3,719 | 9,805 |

BLIS is 3-13x faster at 16-256 GPUs and 2.2-3.2x at 1,024, where it needs up to 8x augur's memory. augur's time goes
to vLLM's own scheduler and KV manager (~60% of the event loop at 256 GPUs on ShareGPT; the table pricer 5-15%;
on SWE-bench also building the filler prompt ids of long prompts). 1,024 GPUs take 5.7 min (ShareGPT) and 10 min
(SWE-bench) of wall time. Given augur's price through a pipe, BLIS's scheduler costs 1.2-2.2x less CPU than augur.
The pipe rows used a BLIS build with one shared pricer process whose source is not in the repo, and no longer on
the test host either (only its binary): those rows cannot be rebuilt from the repo until that patch is recovered.
The engines in those runs were lightly loaded, and start-up was half of augur's CPU at 16 GPUs. speed.py's defaults
are now the production load below. The table above rebuilds with `gen --per-gpu 12 --rate 1.0` (ShareGPT) and
`--per-gpu 1 --rate 0.1` (SWE-bench).

**At production load** (2026-11-25, one run per point on a shared host, so the ratios are rough). Each GPU runs at
the real single-GPU run's rate: ShareGPT has 100 calls per GPU at 10 req/s, SWE-bench 12 sessions per GPU at
0.2/s. Engines are busy 80-91% of simulated time in augur. At the real run's length augur's batch matches the real
one (57.0 against 58.7 requests a step); at 100 calls per GPU it is 42, because ramp-up and drain weigh more.

| Workload | GPUs | augur CPU s (start-up + run) / RSS | BLIS CPU s / RSS |
| --- | --- | --- | --- |
| ShareGPT | 16 | 6.9 + 18.3 / 1.6 GB | 3.8 / 0.6 GB |
| | 64 | 7.3 + 82 / 2.1 GB | 16 / 2.7 GB |
| | 256 | 8.6 + 380 / 4.3 GB | 100 / 20.6 GB |
| | 1,024 | 14.6 + 1,808 / 13.7 GB | did not finish: stopped at 81.7 GB after 309 s |
| SWE-bench | 16 | 7.4 + 26.8 / 1.5 GB | 6.9 / 0.5 GB |
| | 64 | 7.7 + 118.5 / 1.8 GB | 31.9 / 2.3 GB |
| | 256 | 9.0 + 537 / 3.0 GB | 178 / 10.6 GB |
| | 1,024 | 14.0 + 2,765 / 8.2 GB | 1,575 / 66.7 GB |

- **CPU:** BLIS spends 4-7x less CPU at 16-64 GPUs and 1.8x less at 1,024 on SWE-bench.
- **Memory:** BLIS's grows with the run. At 1,024 GPUs it needs 8x augur's on SWE-bench, and on ShareGPT more than
  this 125 GB host allows.

**Scale study** (2026-11-29, `speed.py` at production load as above, on a quiet host: load 1-2 before each run).
One augur process and BLIS run on 2 threads (cores 2-3); 16 workers (Parallel workers, below) run on cores 0-18.
Median of 3 runs (one at 4,096 and 16,384 GPUs); runs spread 1-3%. Wall s / CPU s / peak memory GB. Memory is peak
RSS for one process and BLIS, and summed PSS sampled every 2 s for workers; a run is stopped past 100 GB.
With 16 workers the request CSV is byte-identical to one process at 256 GPUs on both workloads. This supersedes the
one-run table above.

| Workload | GPUs | augur, 1 process | augur, 16 workers | BLIS |
| --- | --- | --- | --- | --- |
| ShareGPT | 16 | 24 / 26 / 1.4 | 9 / 43 / 1.7 | 4 / 4 / 0.6 |
| | 64 | 72 / 74 / 1.6 | 15 / 110 / 2.0 | 16 / 16 / 2.7 |
| | 256 | 297 / 300 / 2.4 | 40 / 417 / 3.7 | 97 / 95 / 22.0 |
| | 1,024 | 1,365 / 1,361 / 5.7 | 147 / 1,772 / 10.2 | stopped at 100 GB after 319 s |
| | 4,096 | not run | 634 / 7,986 / 34.7 | not run |
| | 16,384 | not run | stopped at 101 GB after 481 s | not run |
| SWE-bench | 16 | 27 / 27 / 1.4 | 17 / 74 / 1.7 | 6 / 6 / 0.5 |
| | 64 | 82 / 84 / 1.6 | 48 / 317 / 2.0 | 27 / 27 / 2.0 |
| | 256 | 336 / 336 / 2.0 | 137 / 1,168 / 3.4 | 150 / 150 / 10.6 |
| | 1,024 | 1,757 / 1,759 / 3.7 | 386 / 3,337 / 7.1 | 1,387 / 1,354 / 62.0 |
| | 4,096 | not run | 1,313 / 10,541 / 21.2 | stopped at 101 GB after 770 s |
| | 16,384 | not run | 6,896 / 52,005 / 76.0 | not run |

- **Wall time:** 16 workers finish before BLIS from 64 GPUs on ShareGPT and from 256 on SWE-bench; at 1,024 GPUs on
  SWE-bench, 386 s against 1,387 s. BLIS wins at 16 GPUs, where augur's start-up weighs most, and at 64 on SWE-bench.
- **CPU:** BLIS spends 1.3-7x less CPU than one augur process (1.3x on SWE-bench at 1,024 GPUs). Workers cut wall
  time 2.5-9.3x over one process at 256-1,024 GPUs for 1.3-3.5x its CPU; at 1,024 GPUs a step costs 1.3x
  (ShareGPT) and 1.9x (SWE-bench) the CPU of one process.
- **Memory:** BLIS's grows faster than the cluster (SWE-bench: 0.5, 2.0, 10.6, 62 GB from 16 to 1,024 GPUs), and it
  passes 100 GB on ShareGPT at 1,024 GPUs and on SWE-bench at 4,096. augur on one process needs 3.7-5.7 GB at
  1,024. 16 workers needed about twice that, so ShareGPT at 16,384 GPUs (about 140 GB from the 4,096 run) did not fit
  this 125 GB host; SWE-bench at 16,384 did, in 76 GB and 1 h 55 min. Fixed on 2026-11-30 (below): ShareGPT at
  16,384 GPUs now runs in 75.7 GB.
- **Start-up** (one call; wall / CPU s): 16 GPUs 8.9 / 9.9 on one process, 7.0 / 13.9 with 16 workers; 1,024 GPUs
  16 / 18.5 and 7.7 / 24.5; 16,384 GPUs 127 / 127 and 18.8 / 184.
- **Caveats:** at 16-64 GPUs summed PSS of a one-process run read up to 0.5 GB above its RSS, so small one-process
  figures may be low (they agree within 10% from 256 GPUs). BLIS uses its own latency model, so its step counts
  differ from augur's.

Where augur's time goes at 1,024 GPUs (pyinstrument, % of the run after start-up, ShareGPT / SWE-bench):

| Part | ShareGPT | SWE-bench |
| --- | --- | --- |
| vLLM KV manager | 18% | 12% |
| vLLM scheduler | 12% | 10% |
| vLLM output processing | 12% | 6% |
| Other vLLM request and engine-core code | 10% | 8% |
| augur executor | 17% | 11% |
| Counting shared KV blocks | 12% | 15% |
| Pricer | 6% | 19% |
| Event loop | 10% | 16% |

This profile predates 2026-11-26. Counting shared KV blocks then ran even with prefix caching off, where nothing can
be shared; it no longer does (CPU per step, below). vLLM's stats and logging are already off.

**Parallel workers** (`--workers N`, 2026-11-25):
- **How it works:**
  - Workers are forked processes, each holding every N-th engine.
  - The main process keeps the workload, router and recorder.
  - A completion can reach the router or a session no earlier than the delivery latency after it. So workers advance
    in windows bounded by that latency, or by 1 s of arrivals when the router reads neither completions nor engine
    state and no session call is in flight.
  - Routers that read engine state (kv-aware) stop the workers at every arrival (since 2026-12-30: every 1.5 ms at most, below). Least-loaded reads only each
    engine's number of unfinished requests, which can drop no earlier than the start of the step that ends a call
    (since 2026-12-06), so main routes every arrival up to that instant from the loads the workers last reported.
- **Byte-identical to one process:**
  - ShareGPT and SWE-bench at 64 and 256 GPUs at production load (5,878-25,600 calls).
  - ShareGPT at 1,024 GPUs (61,440 calls) with 4, 8 and 16 workers.
  - Power-of-two and least-loaded at 64 GPUs.
  - A test of every router kind, sync and async, with sessions.
- **Since 2026-11-26:**
  - Each worker builds its own engines.
  - Windows run past the routing horizon by the front-end delay.
  - With a router that reads no feedback and no sessions, the main process routes the next window while the workers
    run.
  - Byte-identical to one worker:
    - ShareGPT at 256 GPUs with 4, 6, 8 and 16 workers;
    - ShareGPT at 1,024 GPUs with 4, 8 and 16 workers;
    - SWE-bench at 256 GPUs with 8 workers;
    - least-loaded at 8 workers.
- **Timing:** speed.py's production load, ShareGPT, measured on a busy host (load 10-25) and before the per-step
  savings below. Wall time (CPU):

| GPUs | 1 worker | 4 workers | 8 workers | 16 workers | 8 workers, power-of-two | 8 workers, least-loaded |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 421 s (425) | 113 s (405) | 87 s (598) | 74 s (582) | 123 s | 111 s |
| 1,024 | 2,031 s (2,035) | 463 s (1,733) | 351 s (2,519) | 294 s (2,492) | 431 s | 508 s |

- **Against BLIS:** at 256 GPUs on ShareGPT, augur with 8 workers finishes in 87 s of wall time against BLIS's
  100 s of CPU on one core. On SWE-bench at 256 GPUs it was a draw, 175 s against 178 s: a next turn was known only
  the delivery latency (8 ms) plus front end after a completion, so the run needed about 29k barriers.
- **Since 2026-11-26 (later):**
  - Each worker reports a lower bound on when any call it holds can finish: its next step landing, plus one step per
    further output token (each at least the step's CPU time when scheduling is sync; no floor when async), plus a
    successor's tool wait.
  - The main process runs ahead to that bound plus delivery. A call always emits exactly its output length (EOS is
    ignored and over-long calls are refused), so the bound holds.
  - For least-loaded, admits travel with their routing time, which saves one stop per arrival.
  - Byte-identical to one worker on SWE-bench and ShareGPT at 256 GPUs (round-robin, least-loaded, power-of-two).

| 256 GPUs, 8 workers | Barriers before | after | Wall before | after | BLIS CPU |
| --- | --- | --- | --- | --- | --- |
| SWE-bench, round-robin | 29,196 | 12,027 | 125 s | 118 s | 178 s |
| ShareGPT, least-loaded | 51,201 | 25,601 | 97 s | 85 s | 100 s |
| ShareGPT, power-of-two | 7,318 | 3,889 | 91 s | 87 s | 100 s |

  These were measured under host load 5-10, so the wall times are rough; the barrier counts are exact. Every 8-worker
  run now finishes inside BLIS's CPU time at 256 GPUs.
- **What limits scaling:**
  - 4 workers on 4 physical cores cost 405 CPU s, and 8 workers on those cores' 8 hyperthreads 598 CPU s.
  - On SWE-bench the main process's own work was about 40 s of a 112 s run, on the critical path: drawing filler
    token ids (~17 s) and pickling long prompts (~9 s). Fixed on 2026-11-30 (below).
  - Least-loaded stopped every worker at each arrival. Fixed on 2026-12-06 (below).
- **Start-up:** the 33 s measured on 2026-11-25 did not reproduce. A one-call run at 1,024 GPUs takes 9 s, 5.4 s of it
  imports.
- **Not supported with workers:** `--contention on`, replay and the LLMServingSim pricer. KV offload, structured outputs and
  DP work (tested against one process); a run has one DP group, and it runs in one worker, so DP gains nothing.
- **Prefill/decode engines with workers (2026-12-30).** Only the decode engines go to the workers: they take 92% of the CPU
  time. The main process runs the prefill engines, both routers and the sessions, and meets the workers at each handover,
  at the earliest step that can start a pull, and before a finished call can release another. Refused:
  `--pd-contention`, `--request-timeout-s`, a trace with cancelled calls, `--kv-tier-shared-by`, a link without latency.
- **A longer safe window (2026-12-30).** An asynchronous step used to have no lower bound on its length, so every call was taken to be
  able to end at its engine's next landing. Workers now rely on half the cost model's price of its smallest step, and a
  shorter step stops the run with an error. On prefill/decode this took the meetings of a 64-GPU run from
  55,248 to 4,219.

| 70B on 4 H100s per engine, SWE-bench, wall time | 1 process | 4 workers | 8 workers | 16 workers |
| --- | --- | --- | --- | --- |
| 8 prefill + 24 decode engines (128 GPUs) | 82 s | 43 s | 37 s | 34 s |
| 32 prefill + 96 decode engines (512 GPUs) | 404 s | - | 171 s | 148 s |
| 128 engines (512 GPUs), cache-aware, before / after the longer window | - | - | - | 96 / 57 s |
| 128 engines (512 GPUs), least-loaded, before / after | - | - | - | 136 / 60 s |
| 256 engines (1,024 GPUs), cache-aware, 64 shared prompts, before / after | - | - | - | 218 / 158 s |
| 4,096 engines (16,384 GPUs), cache-aware, 1,024 shared prompts, before / after | - | - | - | 2,350 / 2,511 s |

  The gain shrinks with size and is gone at 16,384 GPUs. The default router with 1,024 shared prompts on the code of 2026-12-30, evening (below): 2,536 s, no faster either. In another run of that size neither side was busy (main process about 40% of a core, workers 14 to 25% each),
  so they wait for each other; the likely reason is that among 51,200 sessions some call can always finish soon.

  One run each on a quiet host, the two one-process runs side by side. The request CSVs of each row are the same bytes, except the last row's: its
  "before" ran with older API-server times (section 11, router tables). Also compared, one process against 2 to 6
  workers: 240 random small configurations (160 prefill/decode, 80 ordinary; vLLM 0.33 and 0.36; offload, speculation,
  client caps, seven routers), 25,464 calls and 566,057 computed steps, all identical apart from the count of empty steps.
- **Two slow lookups in the routers (2026-12-30).** With shared system prompts the main process was the limit: one core busy, 16 workers at about 4% each. The
  cache-aware policy compared a prompt with every engine that had seen its system prompt; prompts are now marked every 256 tokens, so that
  mostly only the engines holding the session are compared. The kv-aware policy scored every engine for every call in a Python loop and hashed the whole prompt
  again; now one index over all engines is walked once per call, costs are arrays, and hashing continues from the session's previous prompt (98% of the later prompts in this trace extend it).
  Same choices as the old code: random comparisons in `tests/test_router.py` and `tests/test_kv_offload_multi.py`, the same summary (everything but the
  timings) in the four runs below, and the same calls and steps in 160 random small configurations (vLLM 0.33 and 0.36, with and without prefill/decode; 16,575 calls, 416,895 steps).

| 70B on 4 H100s per engine, SWE-bench, 16 workers, one run each | Before | After |
| --- | --- | --- |
| 256 engines (1,024 GPUs), cache-aware, 4 shared prompts | 410 s | 197 s |
| 1,024 engines (4,096 GPUs), cache-aware, 64 shared prompts | 2,558 s | 765 s |
| 256 engines, kv-aware, 64 shared prompts | 295 s | 299 s |
| 1,024 engines, kv-aware, 64 shared prompts | 1,803 s | 1,451 s |

  Another simulation, using about one core, ran beside most of these. kv-aware gains little because in these runs the workers still stopped at every arrival.
- **Workers run ahead for routers that read engine state (2026-12-30).** A call routed at t reaches its engine no earlier than t + `--frontend-latency-ms` (1.5 ms), so with kv-aware,
  sharing-aware and least-loaded the workers now run that far past the next arrival, report each load change with its time, and the main process replays
  landings, load changes and arrivals in time order. One stop then serves every arrival in 1.5 ms. One process against 2 to 6 workers: 440 random small configurations identical
  (80 of them prefill/decode; vLLM 0.33 and 0.36; front end delays of 0 to 60 ms; 46,630 calls, 1,077,222 steps). They first found an error in this change, before it was committed: a call
  sent by a session within the window saw loads from the window's end (`tests/test_parallel.py` has the case).
  The same summaries as the old code wherever there is a "before"; the third row has no old run with the same API-server times. "Router lookups" is the change above, and ran beside another simulation.

| kv-aware, 64 shared prompts unless noted, 16 workers, one run each | Before | Router lookups | And running ahead |
| --- | --- | --- | --- |
| 256 engines (1,024 GPUs) | 295 s | 299 s | 274 s |
| 1,024 engines (4,096 GPUs) | 1,803 s | 1,451 s | 1,148 s |
| 4,096 engines (16,384 GPUs) | - | - | 4,987 s |
| 4,096 engines, 1,024 shared prompts | 16,338 s | - | 4,970 s |

  The gain grows with the number of engines: 1.1x, 1.6x and 3.3x at 1,024, 4,096 and 16,384 GPUs.
- **The check for steps shorter than the workers rely on was too strict:** it stopped a prefill/decode run with KV offload at a step of 96 ns that only waited for KV. Such steps give no token and are now left out.
- **Two errors of the one-process loop found that way (2026-12-30).** After a step that computed nothing but preempted a request,
  left KV stores to submit or reported a transfer, vLLM's loop sleeps 1 ms and steps again. augur took that step at the next event of any engine. It now
  sleeps too. And the draws for `--spec-accept-rate` were seeded with a step count that included empty steps. The eight recorded offload runs keep the same errors
  (latency 3.00%), and every recorded run that replayed exactly still does.
- **Since 2026-11-30:**
  - The main process no longer draws a prompt's filler ids: it ships a recipe (head, seed key, count), and the
    worker that receives it draws the same ids. It still draws them when the router reads the prompt
    (cache-aware).
  - Workers pack a finished call's token times before sending them back. The main process used to unpickle every
    call's raw times in the last window and pack them itself, a peak of about 9 GB at 4,096 GPUs.
  - Byte-identical to one worker and to before, on ShareGPT and SWE-bench at 256 GPUs and ShareGPT at 1,024, and
    for every router kind in the tests.
  - Old and new code alternated on cores 2-18 (host load about 5; the GPU profiler held cores 0-1):

| Run | Before: wall / summed PSS | After |
| --- | --- | --- |
| SWE-bench, 256 GPUs, 8 workers | 125 s / 2.8 GB | 96 s / 2.2 GB |
| ShareGPT, 256 GPUs, 8 workers | 60 s / 3.3 GB | 54-58 s / 2.4 GB |
| SWE-bench, 1,024 GPUs, 16 workers | 386 s / 7.1 GB (scale study) | 246 s / 4.5 GB |
| ShareGPT, 1,024 GPUs, 16 workers | 147 s / 10.2 GB (scale study) | 147 s / 6.6 GB |
| ShareGPT, 4,096 GPUs, 16 workers | 634 s / 34.7 GB (scale study) | 20.7 GB (agent's run, host shared) |
| ShareGPT, 16,384 GPUs, 16 workers | stopped at 101 GB (scale study) | 3,068 s / 75.7 GB |

  The 16,384-GPU ShareGPT run finished all 1,638,400 calls, 25.9 million engine steps and 92 s simulated. ShareGPT
  at 256 GPUs was never held up by the main process, so its wall time barely moves. The 1,024-GPU before figures
  are the scale study's, on cores 0-18 of a quiet host.
- **Since 2026-12-06:**
  - Least-loaded no longer stops the workers at each arrival (above). At 256 GPUs with 8 workers, cores 2-18 (host
    load 4-7), output byte-identical: ShareGPT 91.7 s before, 59.0-60.7 s after (three runs; main's own CPU 19.3 to
    15.8 s); SWE-bench 134 s before, 127-131 s after, as session waits already bound how far workers run. Async
    scheduling gains nothing, as an async step has no minimum duration.
  - Structured outputs with workers: a structured call can end at its grammar's stop token, so the workers' bound on
    the earliest finish counts one token for it, not its output_toks (a sessions test fails without this).

**Current figures** (2026-12-26, `speed.py` at production load, one run each, no other jobs on the host, no GPU driver;
vLLM 0.33). Wall s / CPU s / peak memory GB. The one-process runs had 2 cores each and ran three at a time, which costs a few
percent (two at a time, earlier that day, 256 GPUs took 303 and 346 s); the 16-worker runs had cores 0-18 to themselves.

| Workload | GPUs | Engine steps | 1 process | 16 workers |
| --- | --- | --- | --- | --- |
| ShareGPT | 16 | 25,030 | 24 / 29 / 1.3 | |
| | 64 | 100,879 | 78 / 83 / 1.6 | |
| | 256 | 405,700 | 320 / 324 / 2.3 | 38 / 422 / 2.7 |
| | 1,024 | 1,615,186 | 1,393 / 1,394 / 5.7 | 138 / 1,772 / 6.6 |
| SWE-bench | 16 | 100,657 | 27 / 31 / 1.4 | |
| | 64 | 415,208 | 87 / 92 / 1.5 | |
| | 256 | 1,679,319 | 368 / 372 / 1.9 | 92 / 842 / 2.8 |
| | 1,024 | 6,731,135 | 1,739 / 1,743 / 3.7 | 287 / 2,936 / 4.6 |

Shorter delivery makes workers meet more often where sessions wait on completions: SWE-bench with 16 workers took 80 and
248 s with the old 8 ms. ShareGPT did not change. With 6 to 8 workers the versions before and after December's features gave the
same request CSV, byte for byte, at 256 and 1,024 GPUs on both workloads.

**Disk:** the environment is 9.4 GB (vLLM, torch and the CUDA libraries), augur itself 27 MB. The request CSV takes about
6.8 KB per call on ShareGPT and 1.7 on SWE-bench (174 and 82 MB at 256 GPUs, 695 and 327 at 1,024); `--step-log-vllm`
5 MB for a 300-request run. A run writes no other large file.

**CPU per step** (2026-11-26, 256 GPUs, production load, cores 2-3, after start-up; output byte-identical):

| Workload | CPU before | CPU after | Steps per CPU s before | after |
| --- | --- | --- | --- | --- |
| ShareGPT | 418.7 s | 327.9 s | 1,019 | 1,322 |
| SWE-bench | 563.6 s | 380.0 s | 3,074 | 4,644 |

- **What changed:**
  - Shared KV blocks are counted only when prefix caching can share them; that counting was 13-16% of the run.
  - Attention table lookups are memoized.
  - The batch key is built in one pass.
  - Pricer caches are cleared when full, since they grew with the cluster.
- **Speed-up:** 1.30x on ShareGPT and 1.51x on SWE-bench. vLLM's own output processing (`update_from_output`, 6-12%)
  is untouched.

**Memory** (2026-11-26):
- **Fixed per engine:** about 0.75 MB, 0.69 MB of it vLLM's block pool (about 129 B per KV block).
- **Per request:** what grew with requests was token ids and times held as Python ints.
  - Each call's token times are now an int64 array (8 B a token, not 40 B).
  - Filler token ids share one int object per id.
  - That cuts about 70 KB of resident memory per request to about 20 KB.
- **Result:** peak RSS at 1,024 GPUs on ShareGPT went from 13.6 to 9.1 GB, with the same steps and calls.
- **Later the same day:**
  - The peak came from `Recorder.summary()` building a Python list of every inter-token gap (40 B each, 2.7 GB at
    1,024 GPUs). It is now one array.
  - Filler output ids are drawn a window at a time instead of a list per call (the same ids).
  - A finished call keeps its token times as 32-bit gaps; a gap past 32 bits, such as a preemption stall, is kept
    apart.
  - Peak RSS at 1,024 GPUs fell from 8.7 to 5.9 GB.
- **Per request in flight:** about 26 KB. vLLM's own copy of each prompt is about a quarter of that and is left
  alone.
- **Projection:** about 78 GB at 16,384 GPUs, inside this 125 GB host. The scale study (above) ran SWE-bench at
  16,384 GPUs with 16 workers in 76 GB. ShareGPT with 16 workers did not fit until 2026-11-30, and now takes 75.7 GB.

**Compiling vLLM's scheduler with Cython** (2026-11-26, tried and not adopted).
- **What was compiled:** copies of eight unchanged vLLM modules (scheduler, async scheduler, KV cache manager and
  coordinator, single-type manager, block pool, KV cache utils, request), with `annotation_typing=False`, loaded
  ahead of the .py files.
- **Exactness:** decisions and outputs stay identical (six replays, 64-GPU CSVs).
- **Gain:** 5-7% CPU per step: 705 → 660 µs (ShareGPT) and 209 → 199 µs (SWE-bench) at 256 GPUs.
- **Why not adopted:** too small for a build tied to the vLLM and Python versions, an import hook, and compiled
  frames that profilers cannot see. The branch `perf/cython-vllm-20261126` keeps it.

## 8. vLLM 0.33 to 0.36, no GPU, and LMCache (2026-12-26)

**No GPU at all.** With no working NVIDIA driver vLLM settles on a platform with no device and cannot build its
configuration, so augur used to stop there. It now gives vLLM its own CUDA platform, answering for an RTX 4060 Ti
(`augur/vllm_platform.py`). One trap: without a device vLLM also leaves out Triton and falls back to its V1 model runner,
which schedules differently; augur takes vLLM's own path for a process that sees no device yet, which keeps Triton. On a
host whose driver was down, the eight recorded real runs below replay exactly, as they did with the GPU.

**No driver installed (2026-12-31).** That host still had the driver's files. The first CI run had not, and every job failed: vLLM's compiled operations are linked against the driver's `libcuda.so.1`, and without it vLLM's CUDA platform
cannot be imported. augur now loads a stand-in first, a library of the same name built in memory whose three functions answer "no device"; vLLM's own libraries then load unmodified. A run gives the same bytes with and without it
(`tests/test_vllm_platform.py`), on 0.33 and 0.36.

**The recorded real runs on vLLM 0.33 and 0.36.** All were recorded on vLLM 0.33 (section 1). Replayed on 0.36 they show
what the scheduler of 0.36 would have decided at the same arrivals and step times (`--block-size 16`, 0.33's default):

| Real run | 0.33: identical steps | 0.36: identical steps |
| --- | --- | --- |
| ShareGPT 300, sync / async | 3,402 / 3,402 and 3,250 / 3,250 | the same |
| ShareGPT 300, ngram k=3, sync / async | 1,653 / 1,653 and 1,760 / 1,760 | the same |
| SWE-bench 50 sessions, sync / async | 11,030 / 11,030 and 11,214 / 11,214 | the same |
| SWE-bench, 16 GiB KV offload, sync | 11,396 / 11,396 | the same |
| SWE-bench, 16 GiB KV offload, async | 11,136 / 11,136 | 7,216 / 11,136 |

In the last one the first difference is step 4,172: 0.33 computes a 1,650-token prompt of which 32 tokens are cached,
while 0.36 still finds 1,376 more in the CPU tier and waits 0.5 s for them. Which change in vLLM keeps them there was not
traced. Real runs on 0.36 are in section 9.

**Every recorded real run on disk, on 0.33** (`scripts/check_real_runs.py`; 107 distinct runs on RTX 4060 Tis, nearly all
Qwen3-1.7B). 105 replay exactly, 535,124 steps in all. One of the other two was logged before the step log held arrival
times, which its earliest-deadline-first policy sorts by (3,103 of 3,717 steps); the other is a latency probe with no
trace to run. Simulated afresh, against the client's times:

| Runs | | TTFT | TPOT | Latency | Throughput |
| --- | --- | --- | --- | --- | --- |
| No speculation or offload | 50 | 4.0% | 2.0% | 2.7% | 1.4% |
| Ngram speculation | 32 | 2.6% | 1.5% | 1.8% | 1.4% |
| KV offload | 6 | 2.9% | 2.1% | 2.6% | 2.3% |
| All | 88 | 3.4% | 1.8% | 2.4% | 1.4% |
| All, before the two changes below | 88 | 4.4% | 2.3% | 3.0% | 2.0% |

Each figure is the mean over runs of the absolute error of the run's mean. The medians over all runs are 1.9 / 1.6 / 1.7 /
1.2%. The worst are +19.3% TTFT, +7.4% TPOT, +11.1% latency and -6.8% throughput; five runs are more than 10% off in TTFT.
The CPU term, the front-end, delivery and speculation constants and the shared-KV curve come from this GPU, some from
these very runs, so this is not a held-out test. Left out of the times: runs on the clock-locked GPU 1, the early ones
whose client held requests back, and a partial run.

- **The changes:** a cost per draft token and interpolated attention (section 3, Token-faithful speculation), and 2 ms of
  delivery, not 8 (section 3, The API server and the client). At the old delivery value the runs without speculation are
  byte-identical to before.
- **How close a simulator can get.** 22 of these runs were made twice. The two differ by 4.6% in mean TTFT on average
  (median 2.1, worst 24.5), 1.7% in TPOT and 1.9% in latency, so a perfect simulator would show about 3.2 / 1.2 / 1.3%.
- **Why TTFT is worst.** In most of the runs it is tens of seconds of queueing, which multiplies a small difference in
  step time. With the GPU 2% faster, the three async policy runs tried go from +14.7 / +6.6 / +9.4% to -3.0 / +0.3 / +2.2%.
- **Tried and not adopted:** 13 corrections of the profile's parts (attention, matrix multiplies, the CPU term, mixed
  steps), each fitted with one workload family left out and scored on it. All were worse than no correction averaged over
  the families (0.98-1.20% step-time error against 0.95%).
- **The price:** `augur bench` at 2 req/s is now -5.6% in mean TTFT, not -1.3%. The 8 ms hid a price about 5 ms too low for
  a prefill chunk beside a few decodes, which needs a microbenchmark on a GPU. At 6 and 12 req/s it moves by 0.3 points or less.

What else changed, found by running augur's test suite on the newer versions:
- **The default KV block is 64 tokens since 0.34, not 16.** `--block-size` now defaults to the installed vLLM's own value. A
  `--num-gpu-blocks` taken from a 0.33 run needs `--block-size 16`.
- **A slow second KV tier no longer holds calls up.** 0.36 gives each request a budget for bringing chunks back from
  a secondary tier and recomputes the rest. Ten sessions behind a 0.05 GB/s tier: mean TTFT 492 ms on 0.33, 76 ms on
  0.36; at 100 GB/s both give 66.9 ms. The endless promote-and-evict loop augur stops after 60 s is gone with it.

The suite passes on 0.33 and 0.36. On 0.34 and 0.35 eleven configurations were run (sync, async, preemption,
prefill/decode, offload, tiers, speculation, kv-aware routing, MoE DP, workers, cancellation), not the suite.

**Calls the client gives up** (`--request-timeout-s`, `cancel_after_ns`). vLLM's own abort runs when the disconnect
reaches the engine: the client's time plus `--frontend-latency-ms` (measured since: about 0.3 ms, section 9). A real engine core handles an abort that comes in during a step just after it, before the
step's outputs; augur, which applied those at the step's start, reaches the same scheduler state, as nothing is scheduled
in between. A call whose last token was still on its way when the client left counts as given up. Checked by tests: no
request or KV block is left behind (ten configurations, offload, contention, prefill/decode and DP included), workers
give the same bytes, and a run replays its own log exactly. The step log now holds aborts, so a real run with
`CLIENT_ARGS="--request-timeout-s S" scripts/real_trace_run.sh` can be replayed (section 9).

**Mixed clusters** (`--engine-group`). Each group is priced and sized as a run of its own; groups equal to the run's flags
give the same bytes as no groups. The routers are vLLM's and know nothing of the GPUs behind them. No real mixed cluster was
compared.

**LMCache** (`--lmcache-gib`; 0.5.9 on vLLM 0.33 and 0.6.0rc2 on vLLM 0.36, where 0.5.9 does not run). LMCache now runs as a server beside vLLM. augur runs its connector inside vLLM's
scheduler and its `BaseL1Manager`, eviction policy and eviction controller unmodified, and replaces the server
process, the copies and the memory. Assumed: one copy stream per GPU at the offload bandwidth (LMCache uses one CUDA stream
for loads and stores), and 200 us per request to the server, the mean of 2,000 calls to an idle LMCache 0.5.9 server on the
i7-12700 (median 174, p99 442). Checked by tests: every full prompt chunk is stored once, a load takes the link's time
plus the lookup's to within 10 ns, and no lock, half-written chunk or KV block is left after a run, aborted calls included.
Not modelled: storage behind the CPU cache, unfull chunks, lazy offload, KV events, pool fragmentation, and the 300 s
after which LMCache lets go of an aborted lookup's locks (here at once). Not supported with prefill/decode, DP,
contention, kv-aware routing or replay. Compared with real runs in section 9.

**Least-loaded routing counts every call in flight.** Until 2026-12-26 augur's count for an engine left out calls whose KV
was still on its way from a connector, so with prefill/decode a decode engine busy pulling looked idle. It is now vLLM's own
count. Of eight configurations compared with the version before (sync, async with cache-aware routing, workers, offload
with contention, speculation, roofline at TP2, MoE DP, prefill/decode) only prefill/decode changed, and only by this.

**An engine could sleep through its own preemption.** When a step only preempted (KV full, one request running) and nothing
else was queued, augur waited for the next event of any engine; with `--workers` there could be none, and the run ended with
"calls never finished". vLLM's loop sleeps 1 ms and schedules again, and so does augur now. Found when the shorter delivery
default made a test hit it; the bug is older.

**Two replay bugs fixed.** Calls that reached the engine in the same nanosecond were replayed in the order of their
names, not the log's (only augur's own logs have such ties). And a synchronous step was taken to last until the next step
that computed something, so an engine waiting for KV over a slow link seemed to be in one long step; it now lasts until the
next schedule. The real runs' replays are unchanged.

## 9. Real runs of 2026-12-26 and 27: blind tests, a second model, prefill/decode, LMCache, vLLM 0.36

Same host (two RTX 4060 Ti, i7-12700, CPU governor `performance`), Qwen3-1.7B unless said otherwise. Errors are augur minus real,
on the mean of TTFT / TPOT / latency over all calls.

**Every real run so far.** 207 runs replay step for step, 1,063,919 steps: 195 on 0.33 (968,410, of them 21 of Qwen3-4B), the six on
0.36 (51,676) and the six prefill/decode runs (43,833). Three do not: two recorded before their log held what the replay needs
(arrival times for a deadline policy; the order in which aborted calls are freed) and a latency probe without a trace.

**Blind tests.** The predictions were written and their checksums locked before any real run of these workloads. Each workload ran
twice for real; the two runs differ from their mean by at most 1%.

| Workload | TTFT | TPOT | Latency |
| --- | --- | --- | --- |
| light chat | +4.2% | +1.6% | +1.6% |
| heavy chat | +2.0% | +2.8% | +2.9% |
| long documents | +11.7% | +3.7% | +4.7% |
| multi-turn chat | +3.8% | 0.0% | 0.0% |
| medium chat | +5.2% | +3.9% | +4.0% |
| long documents, faster arrivals | +4.4% | +0.8% | +2.8% |
| multi-turn chat, busy | +6.8% | +2.8% | +3.4% |
| bursts | -9.6% | -1.6% | -2.5% |

- These are the errors of the profile of that time. Section 10 has what was wrong with it and five more blind tests.
- **A new measurement of the layers was not adopted by itself** (it is part of the profile of section 10). Matrix multiplies step up every 128 tokens on this GPU, which the shipped
  profile's points (512, 1,024, 2,048) do not show, and a measurement every 8 tokens came out about 5% faster above 512. It would have
  helped the long documents of the first test (+11.7% to -2.2% TTFT) but made the 88 older runs slightly worse. The second test (last
  four rows) was to decide, by a rule written first: mean absolute error over its 12 numbers. 3.98% as shipped, 4.02% with the new
  table, so the profile stayed.
- **CPU speed matters.** With the governor on `powersave` an idle host's decode steps take 6-11% longer.

**A second model, Qwen3-4B**, profiled with `augur.profile` and predicted before any real run (one real run each; every other constant
as fitted on Qwen3-1.7B). It leaves about 5 GiB of KV cache on this GPU, so calls are often preempted.

| Workload | Locked prediction | With the two fixes below |
| --- | --- | --- |
| ShareGPT, sync | +0.6 / +2.2 / +0.9% | +1.3 / +1.1 / +1.3% |
| ShareGPT, async | +7.3 / -2.9 / +5.3% | +1.2 / +1.3 / +1.2% |
| light chat, async | +3.4 / +1.9 / +2.2% | +18.3 / +2.2 / +2.7% |
| long documents, async | +6.3 / -7.0 / +4.7% | -0.5 / -0.4 / -0.5% |
| multi-turn chat, async | +24.4 / +4.0 / +15.0% | -1.5 / -0.7 / -1.4% |

The first column is the blind result; the second was made after seeing it. Neither fix is fitted to a run:
- **KV cache size.** The first start of a model compiles it, which raises vLLM's peak activation (1.03 GiB, then 0.56) and shrinks the KV
  cache it allots, that once. The profiler read that start: 2,107 blocks predicted, 2,288 on the real server from its second start on
  (2,072 on its first). It now reads the second start. The last column uses each real server's own size.
- **Shared KV.** Decodes that read the same cached blocks run faster. Only the shipped Qwen3-1.7B profile held that curve; `augur.profile`
  now measures it (stage `shared`, 26 s here). The other shipped profiles (H100, RTX PRO 6000) still lack it, so they price
  prefix-cached workloads too slow: by 10-12% on this multi-turn workload.
- Light chat keeps a TTFT error of +18%: the median call is 7% off and a few preempted calls carry the mean.

All five runs replay exactly (28,817 steps).

**Prefill/decode against real servers** (`scripts/real_pd_run.sh`: a prefill server on one GPU, a decode server on the other, KV over
NIXL). The first real comparison. Every engine's log replays step for step:

| Real run | Prefill steps | Decode steps |
| --- | --- | --- |
| light chat, async, 0.33 | 313 / 313 | 9,836 / 9,836 |
| long documents, async, 0.33 | 435 / 435 | 7,216 / 7,216 |
| multi-turn, async, 0.33 | 395 / 395 | 5,787 / 5,787 |
| ShareGPT 300, sync, 0.33 | 211 / 211 | 3,316 / 3,316 |
| light chat, async, 0.36 | 313 / 313 | 9,855 / 9,855 |
| multi-turn, async, 0.36 | 391 / 391 | 5,765 / 5,765 |

The replay takes from the logs when each call reached the decode engine and which step reported each KV pull. The ShareGPT run was
recorded again after the hooks learnt to log when the prefill engine hears that a pull is over: without it a prefill engine whose KV
cache is full frees blocks too early (161 of 216 steps the same in the first recording).

Simulated afresh, with the link taken from a plain copy between the two GPUs (6.5 GB/s) and from the pulls the servers logged
(13.7 ms + 2.34 GB/s, fitted to the size and time of the pulls of the first three runs, not to any latency of a call):

| Real run | 6.5 GB/s | 13.7 ms + 2.34 GB/s |
| --- | --- | --- |
| light chat, 0.33 | -13.8 / +0.8 / +0.3% | +2.0 / +0.8 / +0.8% |
| long documents, 0.33 | -13.0 / -1.8 / -4.0% | +3.4 / -1.8 / -0.9% |
| multi-turn, 0.33 | -4.1 / -0.2 / -0.4% | -4.0 / -0.2 / -0.4% |
| ShareGPT 300, sync, 0.33 | +1.7 / +1.1 / +1.4% | +1.9 / +1.4 / +1.7% |
| light chat, 0.36 | -13.8 / +1.0 / +0.6% | +7.2 / +1.0 / +1.2% |
| multi-turn, 0.36 | -3.7 / +0.1 / 0.0% | -3.0 / +0.1 / 0.0% |

A pull's bytes over its bandwidth is not what a call waits for. In the multi-turn run a pull of under 40 MB takes 20-30 ms, but the first
token came 183 ms after the prefill's answer, and 174-176 ms in augur: vLLM starts a pull, hears of its end and schedules the call only
between the steps of a busy decode engine.

**A two-GPU engine** (TP 2, ShareGPT 300), with its own profile and the link as `scripts/tp_link_bench.py` measured it (3.62 GB/s,
12.7 us): sync -0.2 / -0.7 / -0.5%, async +1.8 / +0.9 / +1.2%. Before the link was measured, speeds of 2, 4, 8 and 16 GB/s had been
tried against the same runs; 4 GB/s was the closest.

**LMCache against a real server** (SWE-bench, 50 sessions, 16 GiB; TTFT / latency): 0.33 sync -1.5 / -1.5% and on a repeat
-3.4 / -3.3%, async -2.0 / -2.0%; 0.36 sync -1.6 / -1.6%. Its runs cannot be replayed yet.

**A real LMCache run replays step for step (2026-12-29).** vLLM 0.33 with LMCache 0.5.9, asynchronous, SWE-bench, 50 sessions, 16 GiB of CPU cache and a 4 GiB KV cache: 24,811 of 24,811 steps identical, with 831 lookups, 445 loads and 32 preemptions. The step log now holds the answer
of every lookup and the schedule that first saw it (`look`); a replay gives LMCache's own connector these answers and ends loads and stores when the log says, so the simulated cache plays no part. augur's own LMCache runs replay too, on 0.33 and 0.36 (tests). Older logs lack the
answers and are refused.

**vLLM 0.36.** Six real runs (ShareGPT and SWE-bench, the latter also with 16 GiB of KV offload; sync and async) replay exactly, 51,676
steps. 0.36 reports a KV copy or pull with the step it ends in, 0.33 with the next one; augur follows whichever is installed. TTFT /
latency: ShareGPT +2.5 / +2.4% sync, +2.8 / +2.5% async; SWE-bench +1.7 / +1.6%, +0.4 / +0.5%; with offload -1.0 / -1.2%, -1.2 / -0.8%.

**Clients that give up.** A disconnect reaches a real engine in about 0.3 ms (augur assumes `--frontend-latency-ms`, 3.4). Runs with 40 s
and 20 s timeouts replay exactly, but for one recorded before the log kept the order in which aborted calls are freed (587 of 592).

**Routers on two real engines** (mean TTFT, ms): cache-aware 6,705, round-robin 9,191, kv-aware 9,432; augur 6,667 / 9,666 / 8,542. Both
put cache-aware first; the order of the other two differs. Dense DP 2: +0.6 / +1.6% (TTFT / latency) sync, +5.1 / +4.0% async.

**BLIS on the blind workloads** (inference-sim f2774ce6 of 2026-12-24, whose engine follows vLLM 0.35; its best encoding of the prompts;
augur's step price for both, without the shared-KV term, which BLIS's batches cannot state). Latency error:

| Workload | BLIS | augur, same price | augur |
| --- | --- | --- | --- |
| light, medium, heavy chat | +1.6, +4.0, +3.4% | +1.6, +4.0, +3.2% | +1.6, +4.0, +2.9% |
| long documents, and faster | +4.7, +2.7% | +4.7, +2.7% | +4.7, +2.8% |
| bursts | -2.4% | -2.6% | -2.5% |
| multi-turn chat | +27.3% | +35.1% | 0.0% |
| multi-turn chat, busy | +42.6% | +46.3% | +3.4% |

With the same price the two are equally good, and on multi-turn BLIS is closer. What augur has over it here is that it knows which
requests read the same blocks, and prices that. LLMServingSim's latency errors on the first four workloads were +2, +3, +7 and +35%.

**Shared CXL memory** (`--kv-tier-shared-by N`, `--kv-tier-pool-gbps G`: N engines' caches in one pool, behind one port). Simulated only, one run
each; the device numbers are LLMServingSim's example values (60 GB/s, 250 ns). Qwen3-1.7B on the RTX 4060 Ti, SWE-bench sessions, 25 per
engine, 4 GiB of CPU cache and 64 GiB of CXL per engine. Run again on 2026-12-28 with the pool fix of 2026-12-27, which only touches pools with
`--kv-tier-pool-gbps`. Mean TTFT / p99 TTFT in s / mean latency in s:

| Router, engines | No CXL | Private | Shared by 16 | Shared by 64 |
| --- | --- | --- | --- | --- |
| cache-aware, 64 | 0.37 / 4.4 / 7.7 | 0.29 / 2.6 / 7.3 | 0.28 / 2.1 / 7.2 | 0.27 / 2.0 / 7.2 |
| cache-aware, 256 | 0.35 / 3.8 / 7.6 | 0.27 / 2.2 / 7.2 | 0.28 / 2.3 / 7.3 | 0.28 / 2.2 / 7.2 |
| cache-aware, 1,024 | 0.35 / 3.9 / 7.6 | 0.28 / 2.2 / 7.2 | 0.28 / 2.2 / 7.2 | 0.29 / 2.3 / 7.2 |
| round-robin, 64 | 4.2 / 28 / 15.1 | 3.8 / 28 / 14.5 | 3.1 / 39 / 10.7 | 3.4 / 58 / 9.7 |
| round-robin, 256 | 4.4 / 33 / 15.1 | 4.3 / 31 / 15.0 | 3.4 / 24 / 13.1 | 3.3 / 45 / 10.8 |

- **Private CXL helps agents at every size:** with cache-aware routing the mean TTFT falls by 21-23%, the p99 by 41-42%, latency by about 5%.
- **Sharing the pool adds nothing when the router brings a session back to its engine.** The 3-6% better mean TTFT at 64 engines does not repeat at
  256 or 1,024 (0-4% worse).
- **It helps when calls land anywhere.** Round-robin's latency falls by 26-33% at 64 engines and 13-28% at 256 against private CXL, as any engine
  of the pool finds the session's KV (hit rate 7.5 to 81% at 64 engines, 2 to 62% at 256, shared by 64). The price is the tail: with 64
  engines on one port the p99 TTFT goes from 28 to 58 s and from 31 to 45 s.
- **A better router is worth more than the pool:** cache-aware without any CXL (7.6 s) beats round-robin with the best pool (9.7 and 10.8 s).
- At 12.5 sessions per engine (16 engines, 16 GiB of CXL each) a shared pool cuts round-robin's mean TTFT from 554-653 ms to 211 (hit rate 16-23
  to 88%); cache-aware needs no CXL there (140 ms).
- At 50 per engine (16 engines, cache-aware) the CPU cache in front decides: with 4 / 16 / 32 GiB of it, CXL takes the mean TTFT from 19.2 / 15.1 /
  10.3 s to 14.8 / 10.2 / 10.2, private or shared. The size of the CXL (32 to 128 GiB per engine) makes no difference.

## 10. Long documents, agents, and the comparison on agentic traces (2026-12-27)

Long documents came out 11.7% too slow on TTFT in the first blind test. Looking for the cause turned up six errors. None of the fixes is
fitted to a serving run:

- **Lookup of steps with a prefill.** The table holds more decode counts for steps without a prefill than beside one. For a count missing
  beside a prefill, the lookup inherited from LLMServingSim takes the nearest measured one instead of a value in between (72 decodes
  priced as 64, 80 as 91). augur now interpolates; `--lss-loop-compat` keeps the old rule for comparisons.
- **A coarse grid.** A full 2,048-token step was 3-5% too slow. The layers are now measured every 8 tokens, and attention beside a prefill at
  more decode counts and KV lengths (`augur.profile_grid`).
- **KV cache size.** The profile's memory number was a median over starts that included first ones, which compile the model. 85,552 tokens
  against 87,680 on the real server; now 87,888.
- **Order at the front end.** augur added a delay per prompt token and so let a short prompt overtake a long one sent with it. A real
  server hands calls over in the order they were sent (rank correlation 1.00 in bursts; 0.05 with prompt length).
- **Decode steps of agents.** Batches of few requests with long, unequal contexts were up to 15% off, and shared prompts had only been
  measured to 4,096 tokens of context. Both are now timed on the kernel with made-up batches (`augur.profile_decode`,
  `augur.profile_shared`, grid `long`): 2.4% mean error on the attention of 360 batches of real runs, from 6.1%.

- **Whole decode steps.** The layers are profiled one at a time; a server runs a decode step as one CUDA graph, 0.2 to 1.1 ms faster than
  their sum with two requests or more. `augur.profile_step` measures that on made-up batches of equal requests (two runs agree within
  0.12 ms, mostly 0.02). Added after test 7.

**Blind tests 3 to 8.** Predictions locked by checksum first, then two real runs of each workload. Mean absolute error over TTFT, TPOT
and latency of the test's workloads:

| Test | Workloads | Published before | Candidate at the time |
| --- | --- | --- | --- |
| 3 | agents, documents + chat, surge, bursts | 12.5% | 6.1% |
| 4 | Mooncake tool-agent, AgentX | 3.6% | 5.3% |
| 5 | GAIA, OpenHands x 3, AgentX with 16 GiB offload | 6.8% | 5.5% |
| 6 | agents, documents + chat, surge, long documents | 16.5% | 3.3% |
| 7 | OpenHands and GAIA (sessions not used before), busy chat, long documents | 5.9% | 3.3% |
| 8 | chat, multi-turn, bursts, OpenHands (sessions not used before) | 4.8% (version of test 7) | 2.6% |

Tests 3 to 5 led to the fixes of order and of agents' decode steps, test 7 to the whole decode steps. The version of test 7 had to pass a
rule written before it was scored: no worse than 0.1 points on the older real runs (86 runs; TTFT 3.39 to 3.45%, TPOT 1.82 to 1.71%, latency 2.40 to 2.27%), better
over the 21 earlier blind workloads (4.14 to 3.75%), and not worse on test 7 (5.00 to 3.28%). Its numbers, TTFT / TPOT / latency:
OpenHands -4.6 / -3.3 / -3.9%, GAIA -0.5 / +2.6 / +2.2%, busy chat +5.6 / +5.8 / +5.7%, long documents -3.4 / -0.2 / -1.3%.

**Blind test 9: Qwen3-4B.** Profiled again with everything `augur.profile` measures now, then four new workloads, predictions of three
versions locked first, two real runs each. Mean absolute error over the 12 numbers: the morning's profile 2.5%, with the finer grid and
the decode measurements 2.2%, with the whole-step measurement too 3.2%.

| Workload | Shipped (without the whole-step measurement) | With it |
| --- | --- | --- |
| chat | +3.1 / +3.3 / +3.4% | +1.3 / +0.7 / +0.7% |
| documents + chat | -1.2 / +1.5 / +0.6% | -4.8 / -0.5 / -1.9% |
| multi-turn | -1.3 / -0.2 / -0.6% | -6.4 / -1.2 / -2.8% |
| agents | -6.1 / -1.0 / -3.7% | -8.4 / -3.8 / -5.3% |

The version named before the test was the last one, so 3.2% is the blind result; the profile ships without that measurement because the test
came out better without it, which is a choice made after the scores. Why it helps one model and not the other is open. augur also gives this
model 1.4% more KV cache than the real server has (2,321 blocks against 2,288).

- **Overload magnifies step errors.** Steps 1% slower or faster move the TTFT error of the surge workload from +18% to +34% or +2%.
- **Busy chat was the weakest**, its decode steps priced about 2% too slow. The whole-step measurement passed the same kind of rule: older
  real runs 3.45 to 2.88% (TTFT), 1.71 to 1.62% (TPOT), 2.27 to 2.10% (latency); the 25 workloads of tests 1 to 7 3.68 to 2.42%; test 8
  4.77 to 2.59%. Busy chat's latency error went from +5.7 to +1.6%. Test 8, TTFT / TPOT / latency: chat +5.6 / +3.2 / +3.1%, multi-turn
  +2.1 / 0.0 / 0.0%, bursts -0.5 / -0.1 / -0.2%, OpenHands -6.0 / -5.2 / -5.0% (from -4.1 / -5.6 / -4.0%: agents lose a little).
- **Order can matter more than price.** Mooncake's trace has 28 arrival times for 400 calls. With the order the real client happened to send
  them in, cache hits match (35.4 against 35.6%, 35.8 against 36.4%) and TTFT is +7 to +13%; with random orders it is +9 to +21%.

**Agentic traces against the other simulators.** Latency error on the mean of two real runs. BLIS (f2774ce6) has augur's step price without
the shared-KV term, and of its two ways to state prompts the better one per workload; LLMServingSim has its own profile of this GPU
(November). Both get the real server's KV size.

| Workload | augur | LLMServingSim | BLIS | augur without shared-KV price |
| --- | --- | --- | --- | --- |
| OpenHands, test 8 | -5.0% | +7.5% | +6.8% | +9.4% |
| OpenHands, test 7 | -4.7% | +7.6% | +7.2% | +7.6% |
| GAIA, test 7 | +1.4% | -0.9% | +6.6% | +2.9% |
| AgentX (Claude Code, lengths / 8) | +1.7% | +1.8% | +0.4% | +2.4% |
| GAIA, test 5 | -0.7% | +2.5% | -5.4% | -2.7% |
| OpenHands x 3, test 5 | -2.6% | +6.3% | +11.6% | +8.9% |
| Mooncake tool-agent | +7.7% | +26.4% | +19.0% | +20.7% |
| synthetic agents, test 3 | -4.6% | +21.7% | -29.3% | +21.2% |
| synthetic agents, test 6 | -1.7% | +20.1% | -20.7% | +19.9% |
| mean absolute, latency | 3.3% | 10.5% | 11.9% | 10.6% |
| mean absolute, TTFT | 6.0% | 13.9% | 28.8% | 15.7% |

What augur has over the others here is the price of shared KV; without it, it does as well as LLMServingSim. Only the test 8 row is blind for this
version of augur; the test 7 rows were blind for the version before. Over those three rows alone the lead is smaller: latency 3.7% against 5.3%
(LLMServingSim) and 6.8% (BLIS), and on TTFT LLMServingSim is ahead (4.5% against 5.5%; BLIS 19.3%). On SWE-bench sessions with Qwen (section 3) BLIS and augur are both within about 1%; with a 16 GiB CPU tier BLIS is 10-12% off,
augur 2-3%.

Traces: Mooncake (FAST'25, Apache-2.0), SemiAnalysis's cc-traces-weka-062126 (Apache-2.0), LMCache's agentic traces (CC-BY-4.0);
`scripts/agent_traces.py` turns them into workloads.

## 11. Sharers in one batch, Dooly, and agents at scale (2026-12-28)

**Requests that share a prompt decode faster together, on a real GPU.** RTX 4060 Ti, Qwen3-1.7B, vLLM 0.33, synchronous. The same requests in
two orders, every shared prompt cached beforehand: *grouped*, where the running batch reads one shared prompt, and *mixed*, where it reads
as many different ones as possible. Three alternating pairs, a fresh server per run; augur's predictions and the decision rule were locked first.

| Case | Mixed, ms per token | Grouped | Real gain, each pair | augur's prediction |
| --- | --- | --- | --- | --- |
| 8 running, 8 prompts of 8,192 tokens | 42.87 | 27.87 | 35.0 / 35.0 / 35.0% | 43.46 to 28.13, 35.3% |
| 32 running, 4 prompts of 2,048 tokens | 30.10 | 30.01 | 0.4 / 0.3 / 0.2% | 30.34 to 29.93, 1.4% |

Hit rates are the same within each pair (98.46 and 94.12%), nothing was preempted, and every full batch held 8 (or 4) prompts when mixed and one
when grouped. The batches are arranged by hand and all requests are equally long, so this shows the effect, not what a router would gain (next paragraph). The
kernel effect itself is known (ChunkAttention, 2024).

**A router that uses sharing gains little.** `--router sharing-aware` (`augur/sim/share_router.py`) sends a call where it adds the least waiting,
with a step's time as a straight line in calls, distinct KV tokens and KV tokens read again. The line is fitted to the GPU's profile (mean error
1.7% for Qwen3-1.7B, 1.9% for the 4B). Simulated: 16 engines, SWE-bench sessions, 6 to 25 per engine, 4 to 64 shared prompts of 2,048 to 16,384
tokens, 27 cells, one run each; settings and rule fixed first. Mean latency against the best of round-robin, least-loaded, kv-aware and
cache-aware at six load thresholds, the best picked per cell:

- **4.3% lower on average at 8,192 tokens and above, 10% or more in 1 of 18 cells.** The rule asked for 10% in most cells, so this is no result to
  build on. Three cells are worse by 3.9, 4.6 and 16.8%, all at the highest load.
- Pricing shared KV is worth 4.1% of latency there, against the same router that counts every KV token as distinct. A router that
  finds the engine holding the prompt already puts most sharers together.
- **vLLM Router's default does badly with few system prompts.** At 4 prompts on 16 engines, cache-aware as shipped is 1.9 to 9.0 times slower than
  kv-aware, the best baseline in 19 of the 27 cells: all calls with one prompt go to one engine until it has 64 more in flight than the
  emptiest. A lower threshold repairs most of it, but the best one ranges from 2 to 64 between cells.

**The same on real engines (2026-12-29).** The real vLLM Router 0.1.18.1 before two real `vllm serve` 0.33 engines, one RTX 4060 Ti each, Qwen3-1.7B,
asynchronous. SWE-bench, 50 sessions, 765 calls, with an 8,192-token system prompt in front: the same one for all, or four. augur's predictions and the rule were
locked first; two repetitions, fresh servers per run, no failed call. Mean latency in s:

| System prompts, router | Real, both runs | augur | Error |
| --- | --- | --- | --- |
| One, default (cache-aware) | 54.7 / 54.2 | 51.7 | -5.5 / -4.6% |
| One, cache-aware with thresholds 4 and 1.0 | 19.4 / 20.5 | 19.2 | -1.2 / -6.1% |
| One, kv-aware | 19.8 / 20.6 | 19.0 | -4.3 / -7.7% |
| One, round-robin | 22.3 / 23.5 | 21.9 | -1.8 / -6.9% |
| Four, default | 23.6 / 23.6 | 21.3 | -9.7 / -9.9% |
| Four, kv-aware | 24.0 / 24.4 | 21.7 | -9.9 / -11.3% |
| Four, round-robin | 29.0 / 29.3 | 26.9 | -7.1 / -8.1% |

- **With one system prompt the default leaves a GPU idle:** all 765 calls went to one engine in both runs, 2.8 and 2.6 times slower than kv-aware (augur:
  2.7). With four prompts it is as good as kv-aware. This is two engines and one trace; the size of the loss at 16 engines is simulated.
- **augur is too fast in all 14 runs,** by 6.7% on average for latency and 11.7% for TTFT. The cause is known, the fix is not (next paragraph).
- **kv-aware turns itself off without a warning.** Our first kv-aware runs routed by load alone (21.4 s with one prompt, 28.9 s with four, no better than
  round-robin there), and we found it only because augur disagreed by 25%. The router needs all of: engines with
  `--prefix-caching-hash-algo sha256_cbor`, `PYTHONHASHSEED` unset, `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0`, a `topic` and a `replay_endpoint` in
  `--kv-events-config`, and requests without a body field it does not know (our client sent `request_id`; it now uses the `X-Request-Id` header).
  The counter `vllm_router_kv_placement_lookups_total` on port 29000 shows whether lookups hit.

**How much of these runs is chance.** The same simulations with every arrival moved by up to 50 ms, eight times each (mean, range):

| System prompts, router | Latency, s | TTFT, s | Prompt tokens cached | Cached in the two real runs |
| --- | --- | --- | --- | --- |
| One, default | 51.7 (51.5-51.9) | 33.8 (33.6-34.0) | 63.2% (62.8-63.5) | 63.1, 63.4% |
| One, kv-aware | 18.5 (18.0-18.8) | 4.4 (4.2-4.5) | 77.1% (76.1-78.6) | 77.2, 74.5% |
| One, round-robin | 21.2 (20.4-22.2) | 8.2 (6.1-10.1) | 73.2% (69.8-76.6) | 70.7, 72.4% |
| Four, default | 21.3 (21.2-21.3) | 7.1 (7.0-7.4) | 72.7% (72.3-73.1) | 72.1, 72.5% |
| Four, kv-aware | 22.0 (21.6-22.6) | 8.0 (7.5-8.6) | 70.8% (69.9-71.5) | 70.1, 68.1% |
| Four, round-robin | 27.7 (26.9-28.5) | 15.4 (13.9-17.0) | 64.8% (61.4-69.5) | 61.3, 64.1% |

A single round-robin run says little about TTFT here. Every real latency lies above
augur's whole range, so augur being too fast is not chance.

**Which API-server times these tables use (2026-12-30).** The first versions of the next three tables ran with 3.4 ms + 3.0 us per prompt token, from before
the correction to 1.5 ms + 0.23 us. All three tables below are new runs with the current times. The engine counts under the first two come from the old runs.

**Routers with shared prompts at 1,024 GPUs (simulated, one run each).** Llama-3.1-70B on 4 H100s per engine, 256 engines, 3,200 SWE-bench sessions (48,960 calls), an 8,192-token system
prompt per group of sessions. 99.7% of the steps lie beyond the H100 profile, which has no shared-KV price either: read the order, not the milliseconds.

| System prompts, router | TTFT mean / p99, ms | TPOT, ms | Prefix hits | Engine steps |
| --- | --- | --- | --- | --- |
| 4, default | 600 / 5,173 | 62 | 93.9% | 1.60 million |
| 4, thresholds 4 and 1.0 | 856 / 5,304 | 60 | 90.2% | 1.60 million |
| 4, kv-aware | 421 / 1,619 | 56 | 94.5% | 1.63 million |
| 64, default | 543 / 2,106 | 88 | 95.1% | 0.39 million |
| 64, thresholds 4 and 1.0 | 1,195 / 7,904 | 64 | 86.6% | 1.62 million |
| 64, kv-aware | 402 / 1,353 | 56 | 94.7% | 1.65 million |

kv-aware is best in both cases: its mean TTFT is 30% below the default's with 4 prompts and 26% with 64. The thresholds that repaired the default on two engines have the worst TTFT here: they give up prefix hits. With 64 prompts the default sends all
48,960 calls to 64 of the 256 engines, one per prompt; 192 stand idle. With 4 prompts every engine gets
calls, but three get about 1,000 each where the average is 191.

**The same at 4,096 GPUs (simulated, one run each, 2026-12-29).** 1,024 engines, 12,800 sessions (195,840 calls), so the load per engine is unchanged. 256 prompts keep the engines per prompt of the
64-prompt rows above; 64 prompts leave 200 sessions to each. 99.8% of the steps lie beyond the H100 profile.

| System prompts, router | TTFT mean / p99, ms | TPOT, ms | Prefix hits | Engine steps | Last call done after |
| --- | --- | --- | --- | --- | --- |
| 256, default | 549 / 2,190 | 88 | 95.1% | 1.55 million | 532 s |
| 256, kv-aware | 404 / 1,357 | 56 | 94.7% | 6.62 million | 483 s |
| 64, default | 1,323 / 8,577 | 75 | 85.4% | 5.15 million | 778 s |
| 64, kv-aware | 408 / 1,396 | 56 | 94.6% | 6.51 million | 481 s |

- **kv-aware does not change with size:** 402 ms at 1,024 GPUs with 64 prompts, 404 and 408 ms here.
- **With 50 sessions per prompt the default does as at 1,024 GPUs** (543 and 549 ms), and kv-aware's mean TTFT is again 26% lower. With 200 the default's is 3.2 times
  kv-aware's and its hit rate falls by 9 points. The likely reason is its imbalance rule (more than 64 calls in flight above the emptiest engine), which then sends calls away from their prefix.
- **Engines used by the default** (the two old runs repeated with their calls written out, same steps and TTFT): with 256 prompts 256 of the 1,024, one per prompt, and 768 stand idle.
  With 64 prompts all 1,024 get calls, one of them 1,246 where the average is 191 and the next has 317.

**The same at 16,384 GPUs (simulated, one run each, 2026-12-31).** 4,096 engines, 51,200 sessions (783,360 calls), the same load per engine. 1,024 prompts are 50 sessions each, 64 prompts 800.
99.7 to 99.9% of the steps lie beyond the H100 profile.

| System prompts, router | TTFT mean / p50 / p99, ms | TPOT, ms | Prefix hits | Engine steps | Last call done after |
| --- | --- | --- | --- | --- | --- |
| 1,024, default | 555 / 392 / 2,291 | 88 | 95.1% | 6.22 million | 561 s |
| 1,024, kv-aware | 405 / 286 / 1,382 | 56 | 94.6% | 26.36 million | 487 s |
| 64, default | 738 / 299 / 6,628 | 60 | 91.5% | 24.15 million | 567 s |
| 64, kv-aware | 421 / 289 / 1,597 | 56 | 94.5% | 26.04 million | 481 s |

- **kv-aware is again best:** 405 and 421 ms; 402 to 421 at the smaller sizes.
- **With 50 sessions per prompt the gap is the same at every size:** kv-aware's mean TTFT is 26% lower at 1,024 and 4,096 GPUs and 27% at 16,384.
- **With 64 prompts the gap is 43%, against 69% at 4,096 GPUs, and it is in the tail:** the medians are 3% apart, the default's p99 is 4.1 times kv-aware's. So the default does not simply get worse with more
  sessions per prompt: 800 here do better than 200 at 4,096 GPUs. The next table shows part of the reason.

**The default router by sessions per prompt (simulated, 2026-12-31).** 1,024 GPUs as above, 3,200 sessions, three router seeds each (they only draw between equally good engines). "Rule" is the share of calls routed while
the imbalance rule held (one engine more than 64 calls and 1.5 times above the emptiest: the prefix is ignored and the emptiest engine taken).

| Prompts | Sessions per prompt | TTFT mean, ms (three seeds) | Prefix hits | Rule | When it held | kv-aware, TTFT mean, ms |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 50 | 543, 543, 543 | 95.1% | 0% | never; 64 of the 256 engines used | 402 |
| 32 | 100 | 898, 1,131, 1,011 | 88.5-90.7% | 6.5-10.5% | from 90 s, for 3 minutes or more | 405 |
| 16 | 200 | 961, 1,048, 1,098 | 87.8-89.3% | 12.1-16.5% | from 30 s, for about 3 minutes | 409 |
| 8 | 400 | 1,063, 1,062, 988 | 89.3-90.5% | 12.1-16.8% | from 30 s, for 3.5 minutes | 414 |
| 4 | 800 | 600, 551, 659 | 93.3-94.2% | 2.2-3.9% | mostly the first minute | 421 |
| 2 | 1,600 | 756, 756, 757 | 94.2% | 1.5% | the first minute only | 426 |

- **kv-aware hardly changes:** 402 to 426 ms (one seed), p99 1,353 to 1,705 ms, hits 94.5 to 94.7%, over a range in which the default's mean goes from 543 to 1,131.
- **At this size the default is worst in the middle,** at 100 to 400 sessions per prompt. With 50 no engine gets busy enough for the rule. With 800 or more it holds at once, while sessions are short: it spreads them over all engines,
  and they stay there. In between it holds for minutes in the busy part of the run and sends long sessions away from their prefix.
- **The rule rescues the default, it is not what makes it slow.** Switched off (threshold 1,000,000 calls, router seed 0), every prompt stays on one engine and calls queue there without end: mean TTFT 15.5 s with 32 prompts, 151 s with 16, 434 s with 8,
  988 s with 4 and 2,073 s with 2, against 0.6 to 1.1 s with the rule. A tighter rule (thresholds 4 and 1.0, first table) does worse as well: 1,195 ms with 64 prompts, 856 with 4.
- **Where the extra TTFT comes from** (router seed 0, every routing decision matched to its call; "extra" is over kv-aware's mean):

| Prompts | Calls sent while the rule held: share, mean TTFT, prefix hits | Share of the extra TTFT: those calls | Calls sent to an engine with 32 or more in flight | All others |
| --- | --- | --- | --- | --- |
| 4 | 2.4%, 2,590 ms, 33% | 30% | 67% | 4% |
| 8 | 16.8%, 2,267 ms, 55% | 48% | 22% | 30% |
| 16 | 12.1%, 3,101 ms, 36% | 59% | 12% | 29% |

  With 8 and 16 prompts most of it comes from calls sent away from their prefix, which compute 5,500 to 7,500 new tokens instead of about 650. With 4 it is the queue on the few engines that follow a prompt.
  The others wait too (597 to 658 ms instead of about 410), probably behind those long prefills.
- **Sessions per prompt alone do not decide it.** At 4,096 GPUs (1,024 engines) 16 prompts, again 800 sessions each, give 1,117 ms: the rule held for 18.7% of the calls, over the first 4 minutes, and hits fell to 86.9%.
  64 prompts (200 each) give 1,323 and 1,313 ms with two router seeds (rule 14.8 and 13.6%). At 16,384 GPUs (4,096 engines) 64 prompts, 800 each, give 738 ms:
  the rule held for 5.7% of the calls, nearly all in the first 90 s. So at every size the slow cases are those where the rule holds for minutes, and TTFT rises with its share of the calls (800 sessions each: 2.4, 5.7 and 18.7% give 600, 738 and 1,117 ms).
  The rule compares the busiest engine with the emptiest of the whole cluster, so one overloaded engine turns prefix routing off for all of them; in the two larger runs one engine got 1,244 and 1,117 calls, the next 300 and 351 (with 4 prompts at 1,024 GPUs three got 864 to 1,076).
  Why that engine stays above the limit for minutes in one run and not in another is not known.
- So the default against kv-aware at one size and number of prompts says little about another.

**Where the shared-KV price is wrong, and two corrections that were not adopted (2026-12-29).** In the step logs of these router runs, steps of decodes that share
nothing are priced within 0.4%. Steps with sharing are 5.9% too fast, steps with a chunk of 1,900 tokens or more 3.7%, all steps 4.7%. Measured on the kernel
alone, with made-up batches:

- **Beside a prefill chunk few decodes gain from sharing.** Beside a 2,032-token chunk 2 to 4 requests keep 0-10% of the saving; with contexts of 3,000 tokens and more it
  comes back at about 25 to 30 requests, with shorter ones later. Whether the chunk reads the shared blocks too makes no difference. augur counts the whole saving.
- **Requests of unequal context share less well.** Over 541 random batches of 2 to 32 requests the price is right with nothing shared (bias -0.1%, mean error 1.5%) and 4.3% too
  low with sharing; the loss grows with the spread of the contexts, not with who stands next to whom or with the number of prompts. Above about 16 requests it is gone.

Corrections for both, fitted to the kernel only, bring the steps of the router runs from 4.7 to 0.7% too fast. They were tested on 159 recorded real runs under a rule fixed first (the mean
latency error falls and no run gets worse by more than 1 point) and failed twice. The better form of the first one alone improves agents with long contexts (OpenHands -5.3 to -2.9%) but makes
14 of the 70 runs it changes worse, up to 5.8 points, and the mean error goes from 2.47 to 2.59%. The price is unchanged; code and measurements are on the branch `shared-kv-corrections`.

**A third test, also failed (2026-12-29, blind set 10).** The first guess, that the price is 4-7% too high with little KV before the chunk, was wrong: that is the gap to the bare kernel, which misses 20-50 us a call that a
server pays. 4,731 real steps with one chunk beside decodes and nothing shared, from 16 recorded runs, are priced 0.0% off in total. The CPU time of a synchronous step was then measured directly (the same made-up batches
synchronous and asynchronous, twice each): 0.785 ms + 0.0104 ms a request, where augur adds 1.3 ms to every step. The correction beside a chunk and this line together were predicted for eight new workloads, locked, then run
for real (two rounds, two GPUs). Error of the mean, price as shipped -> corrected, %:

| Workload | TTFT | TPOT | Latency |
| --- | --- | --- | --- |
| agents, sync | -5.1 -> -5.4 | -0.5 -> -1.3 | -2.2 -> -2.6 |
| multi-turn, sync | +0.1 -> -0.8 | +0.3 -> 0.0 | +0.3 -> 0.0 |
| tenants, sync | +2.6 -> +8.8 | +4.1 -> +9.5 | +4.0 -> +9.2 |
| long agents, sync | -8.7 -> -8.2 | -4.3 -> -1.7 | -5.2 -> -4.0 |
| agents, async | -5.0 -> -1.5 | -1.2 -> -0.2 | -2.2 -> -0.2 |
| multi-turn, async | +3.3 -> +5.8 | +1.5 -> +3.0 | +1.6 -> +3.0 |
| tenants, async | -34.8 -> -19.6 | -11.5 -> -4.2 | -10.6 -> -3.6 |
| long agents, async | -3.0 -> -3.0 | -3.3 -> -1.4 | -3.7 -> -2.7 |
| mean absolute error | 7.8 -> 6.6 | 3.3 -> 2.7 | 3.7 -> 3.2 |

The rule allowed no workload to get worse by more than 1 point; two did. On the older recordings the mean latency error rose from 2.16 to 2.38%. Neither change is adopted.

What the steps of these runs show: two errors cancel. Chunk steps beside many decodes that share KV are up to 12% too fast (`tenants, async`, 97 to 128 decodes), and steps of 33 to 64 such decodes alone are 4-5% too slow in the two tenant runs. A run
comes out right when it holds enough of both, and correcting one alone moves it off. The cause of the second error is in the next paragraph. `tenants, async` overloads
the GPU, so its queue multiplies the step error.

**The cause of the second error, and a fourth test, failed by one workload (2026-12-29, blind set 11).** The sharing curve was measured on batches of equal contexts. Timed on the kernel in pairs that differ in one thing (1,192 batches),
unequal contexts make a sharing batch of 48 requests 1-7% faster than an equal one, and one of 16 2-6% slower; block placement, which request holds which prompt and the number of caches change 1% or less. At 48-64 requests
the price is 2-4% too slow for equal contexts and 5-9% for unequal ones where part of the KV is shared, about 1% with nothing shared. A curve for more than 16 decodes without prefill, by batch size and spread of the contexts, was fitted to kernel timings only (the original ones
and 706 new batches). It takes recorded steps of 33 to 64 decodes in asynchronous runs from +1.7 to -0.3% (multi-turn) and from +3.5 to +1.0% (tenants).

With the correction beside a chunk it was tested under the same rule, written first. Old recordings (153 runs): mean latency error 2.15 -> 2.10%, passed. Eight new workloads, predictions locked, 16 real runs, no failed request.
Error of the mean, price as shipped -> corrected, %:

| Workload | TTFT | TPOT | Latency |
| --- | --- | --- | --- |
| agents, sync | -2.9 -> -0.6 | -1.6 -> -0.3 | -2.2 -> -0.7 |
| multi-turn, sync | +2.4 -> -0.3 | +1.5 -> +0.8 | +1.6 -> +0.9 |
| tenants, sync | +0.3 -> +4.8 | +1.1 -> +2.5 | +1.2 -> +2.6 |
| long agents, sync | -4.5 -> -4.4 | -3.7 -> -2.6 | -4.1 -> -3.3 |
| agents, async | -7.5 -> -8.9 | -2.2 -> -2.7 | -3.2 -> -3.8 |
| multi-turn, async | +4.1 -> +4.2 | -1.1 -> -1.0 | -1.0 -> -1.0 |
| tenants, async | -9.1 -> -1.8 | -8.0 -> -2.8 | -7.4 -> -2.6 |
| long agents, async | -4.1 -> -3.6 | -3.3 -> -2.7 | -3.8 -> -2.4 |
| mean absolute error | 4.4 -> 3.6 | 2.8 -> 2.0 | 3.1 -> 2.2 |

`tenants, sync` gets worse by 1.44 points, in both repetitions, where the rule allows 1. So this is not adopted either and the price is unchanged. For information only, since its runs had been seen: on blind set 10 the same version gives 3.7 -> 2.3%
in latency and no workload more than 1 point worse. Its worst old recordings have small or large chunk budgets: 256 tokens +9.2 -> +15.0%, 4,096 tokens -7.1 -> -9.5%.

**A fifth and last test, failed (2026-12-29, blind set 12).** The same version, nothing fitted again, under the same rule, on ten more workloads with a new kind, single questions about twelve shared documents. 20 real runs, no failed request. Replacing the flat 1.3 ms
of CPU time by the line measured above was tried first on runs already seen; it made them worse (old recordings 2.10 -> 2.20%, eight synchronous workloads 2.00 -> 2.12%) and was left out. Error of the mean, price as shipped -> corrected, %:

| Workload | TTFT | TPOT | Latency |
| --- | --- | --- | --- |
| agents, sync | -3.4 -> -1.5 | -1.4 -> +1.0 | -1.7 -> +0.3 |
| multi-turn, sync | +4.6 -> +5.8 | -0.3 -> -0.3 | -0.2 -> -0.2 |
| tenants, sync | -0.6 -> +6.0 | +0.5 -> +2.8 | +0.6 -> +2.8 |
| documents, sync | +3.9 -> +7.3 | +2.7 -> +2.4 | +2.6 -> +2.4 |
| long agents, sync | -2.7 -> -1.9 | -3.9 -> -3.0 | -3.1 -> -2.2 |
| agents, async | -4.9 -> -2.1 | -1.4 -> 0.0 | -2.5 -> -0.8 |
| multi-turn, async | -0.2 -> -2.7 | +1.3 -> +0.8 | +1.3 -> +0.7 |
| tenants, async | +0.6 -> +7.1 | +0.3 -> +3.2 | +0.5 -> +3.3 |
| documents, async | +3.8 -> +6.3 | +2.1 -> +1.7 | +2.2 -> +1.9 |
| long agents, async | -10.2 -> -10.8 | -6.8 -> -5.2 | -7.2 -> -6.5 |
| mean absolute error | 3.5 -> 5.2 | 2.1 -> 2.0 | 2.2 -> 2.1 |

Both tenant workloads get worse by more than 2 points and TTFT gets worse on average, so the gain of the fourth test did not repeat: the correction helps agents and overloaded tenants and hurts tenants at a moderate load. The price stays as shipped and the
corrections stay on the branch `shared-kv-corrections`. Over the 26 workloads of sets 10 to 12, all predicted before they ran, the shipped price is 2.9% off in mean latency; the worst is an overloaded GPU with shared prompts (-10.6% latency, -34.8% TTFT).

**Two wrong constants, found, measured and corrected (2026-12-29, blind set 13).** Recorded steps with one request came out too fast, more so the longer the context up to about 8,000 tokens.

- **The cause is the profiler.** It times the attention call on one cache again and again. Below about 8,000 tokens the KV of one request fits the 32 MB L2 of this GPU, so the call reads cached data; on a server the other layers push it out. At 8,192 tokens
  the profile had 93 us, the same cache repeated takes 119 us and 28 layers in turn 148 us; from 12,288 tokens on they agree within 3%. `augur.profile_decode` now times one request with its layers in turn, behind other work so that the GPU and not the
  CPU sets the pace. The whole step of a server was then measured with single made-up requests of 256 to 20,000 tokens. The old price was 0.8 / 4.2 / 6.4% too low at 1,000 / 4,100 / 8,200 tokens and right at 20,000. Two and more requests keep their
  price: steps with little sharing are within about 1% there. The Qwen3-4B, H100 and RTX PRO 6000 profiles still have the old values.
- **The API server** with token-id prompts: section 3.

Both were tested together under a rule written first. Old recordings (153): TTFT error 3.60 -> 3.22%, latency 2.15 -> 2.13%. Eight new workloads, mostly at light load, predictions locked, 16 real runs, none failed. Error of the mean, before -> after, %:

| Workload | TTFT | TPOT | Latency |
| --- | --- | --- | --- |
| one or two agents, sync | +20.5 -> +17.3 | +5.2 -> +5.5 | +5.9 -> +5.7 |
| documents nobody shares, sync | +1.2 -> +0.5 | +0.8 -> +0.8 | +1.1 -> +0.9 |
| agents, sync | +19.2 -> -4.1 | -0.4 -> -0.2 | +0.1 -> -0.2 |
| multi-turn, sync | +11.7 -> +2.2 | +1.6 -> +1.7 | +1.8 -> +1.7 |
| one or two agents, async | +11.0 -> -3.1 | -0.1 -> +0.3 | +0.4 -> +0.1 |
| documents nobody shares, async | +2.1 -> +1.6 | +1.7 -> +1.7 | +1.8 -> +1.7 |
| agents, async | +22.1 -> 0.0 | -0.9 -> -0.3 | -0.5 -> -0.6 |
| multi-turn, async | +5.5 -> -1.4 | -0.6 -> -0.6 | -0.4 -> -0.6 |
| mean absolute error | 11.7 -> 3.8 | 1.4 -> 1.4 | 1.5 -> 1.4 |

Adopted. Left open: `one or two agents, sync`. Its agents nearly fill the KV cache, and a few calls differ by seconds because another prompt was evicted (the median call is 1.7 ms off). With every session's arrival moved by up to 50 ms, eight times, augur's TTFT ranges
from 796 to 891 ms and its latency from 8.62 to 8.77 s, against 746 ms and 8.29 s in both real runs: part of the gap is chance, 4% of latency is not. Recorded runs with KV offload lose up to 3 points in latency (-2.4 -> -4.3 and +1.0 -> -2.8%), so the late front end hid something there.

**Qwen3-4B has the same error and keeps it for now.** Single made-up requests: the shipped price is 2.6 / 4.0 / 3.7% too low at 4,100 / 8,200 / 20,000 tokens, and the API server takes the same time as with the 1.7B. The rule for the 13 recorded runs was that neither
mean error may rise; with the corrected price TTFT goes from 3.86 to 3.78% and TPOT from 1.24 to 1.12%, but latency from 1.554 to 1.562%. So the profile is unchanged. These runs are mostly busy and hold few steps with one request, so eight new workloads at light load decided (blind set 14, same rule as for
the 1.7B, predictions locked, 16 real runs, none failed): mean absolute error in latency 2.43 -> 2.60%, TTFT 7.6 -> 7.2%, TPOT 3.4 -> 3.6%, and synchronous agents 1 point worse. The profile keeps its price for good. Both predictions had a KV cache of 33,152 tokens, as an earlier
server that evening; 15 of the 16 real servers had 36,608. Predicted again afterwards with that size, for information: latency 1.23% with the shipped price and 1.54% with the other, TTFT 2.8 and 2.7%, so the
answer is the same and most of the errors above were the cache size (two agents at a time, async: TTFT +34% became -1.6%).
`scripts/check_real_runs.py` had skipped eight of the 13 (the repaired copies of runs whose originals the filter leaves out); fixed, and all eight replay step for step (39,452 steps).

**Runs with KV offload are 3% off, mostly too fast (8 recorded runs; TTFT 4.7%).** What it is not: a cost of offload in every step (the same made-up batches on a real server with a 16 GiB CPU tier and without: 0.01 ms apart, two runs each), or a different mix of steps.
What it is, in part: decode steps within three steps of a finished load take 0.6 to 4.3 ms longer, as the copy takes memory bandwidth; steps far from any transfer do not (median +0.01 and -0.12 ms). `--contention on` models this, but switched on it makes the eight runs worse
(latency 3.00 -> 3.28%, TTFT 4.7 -> 5.2%: SWE-bench up to 1.3 points better, both AgentX runs about 4.5 points slower), so it stays off by default.
Tested again on 2026-12-31, because those were single simulations: every run simulated 8 times with session arrivals moved by up to 50 ms, rule fixed first (both mean errors must fall; the two AgentX runs, repeats of one workload, count once, against their mean).
Latency error 2.88% off and 2.97% on, TTFT 3.85 and 4.00%: it stays off. The AgentX difference above was mostly chance (now about 1 point); SWE-bench moves by 0.7 points at most.

| Offload run, contention off | TTFT error, mean (8 simulations) | Latency error, mean (8 simulations) |
| --- | --- | --- |
| SWE-bench, 16 GiB, sync | -6.7% (-7.3 to -6.2) | -5.5% (-6.1 to -5.1) |
| SWE-bench, 16 GiB, async | -3.4% (-4.2 to -2.7) | -2.8% (-3.4 to -2.2) |
| SWE-bench, 8 GiB, four eviction policies | -1.8 to -3.8% | -1.4 to -3.1% |
| AgentX, 16 GiB, first / second real run | +11.8 / -2.8% | +3.6 / -0.6% |

In all six SWE-bench runs the real server is slower than every one of the 8 simulations, so 1.4 to 5.5% there is augur being too fast, not chance. The cause is still open. AgentX is within what two real runs differ by.

**Agents with speculative decoding, real for the first time.** SWE-bench, 50 sessions, ngram drafts of 3 tokens, one RTX 4060 Ti: latency -1.7% synchronous and -1.0% asynchronous, TTFT -2.0 and
-0.8%, TPOT -0.6 and -1.7%. The price of an uneven batch jumps by 15-20% from one to two query tokens; the kernel does too, by 26% (21% for equal contexts), and on average the price is 3% above
it (9% off for a single batch).

**Against Dooly** (commit 2efefd1, profiled on this GPU by its own tools: batches to 128, contexts to 8,192). Prefix caching off and synchronous,
which is what its command line models. Predictions locked, two real runs per workload. Its command line cannot set the KV cache size (it
assumes 39,789 blocks for the 1.7B and 30,947 for the 4B; the server has 5,480 and 2,288), so it is also scored with the real size.
Mean absolute error, TTFT / TPOT / latency:

| | Qwen3-1.7B, 4 workloads | Qwen3-4B, 3 workloads |
| --- | --- | --- |
| augur | 5.3 / 1.6 / 2.1% | 10.1 / 2.9 / 3.2% |
| Dooly as shipped | 41.6 / 24.4 / 30.5% | 44.5 / 13.8 / 28.7% |
| Dooly with the real KV size | 29.8 / 24.2 / 27.8% | 27.5 / 19.3 / 23.0% |

- **Why:** Dooly times each operation alone, so a weight matrix under the GPU's 32 MB L2 cache is read from it: 780-1,010 GB/s, where the memory
  gives at most 288. In a real step the rest of the model has pushed it out. Counting those weights at memory speed takes a decode step of 4
  requests from 11.2 to 14.9 ms (real 16.0, with about 1 ms of CPU) on the 1.7B and from 27.3 to 32.1 (real 33.3) on the 4B. Larger
  batches have a further gap that is not explained.
- **This is not Dooly's accuracy in general.** Its paper reports under 5% (TTFT) and 8% (TPOT) on A100 and H100 with larger models, where most
  weights do not fit the cache. augur's profile was developed on this GPU, and these workloads (with caching on) were used in earlier tests.
- **A prediction that failed:** we expected Dooly's error to be clearly smaller on the 4B. Per step it is (-18 against -30% at 4 requests), end to
  end barely; two of the 4B's four matrix groups still fit the cache, one by 2 MB.
- **augur's worst number:** TTFT +25% on light chat with the 4B. 15 of 300 calls make 76% of it, in one episode where the KV cache filled up; the
  two real runs differ by 9.6% there.

**Speed on agents, prefix caching on.** SWE-bench sessions at 0.2 per second per GPU, one run each. augur with 16 workers, BLIS one process (its
own H100 step times, so its steps differ by about 10%). Wall s / peak memory GB:

| GPUs | augur | BLIS |
| --- | --- | --- |
| 16 | 14 / 2.1 | 5 / 0.6 |
| 64 | 33 / 2.2 | 23 / 2.1 |
| 256 | 101 / 3.0 | 120 / 8.1 |
| 1,024 | 361 / 6.1 | 893 / 37.9 |
| 4,096 | 1,475 / 17.1 | stopped at 85 GB after 48 min |

BLIS uses about 4x less CPU (888 against 3,659 s at 1,024 GPUs). With prefix caching off, against LLMServingSim: 11 against 189 s at 16 GPUs, 23
against 843 at 64, 68 against 4,272 at 256 (17x, 37x, 63x; in CPU time 4x, 6x, 8x). LLMServingSim needs less memory (0.9 against 2.7 GB at 256).

**16,384 GPUs with vLLM's scheduler.** Llama-3.1-70B on 4 H100s per engine, 4,096 engines, 51,200 SWE-bench sessions, 783,360 calls, 16 workers:

| | Cache-aware | Round-robin |
| --- | --- | --- |
| Wall time, engine steps | 30 min, 28.6 million | 35 min, 24.8 million |
| Prefix hits | 88.1% | 0.2% |
| TTFT / TPOT, mean ms | 400 / 50 | 2,098 / 108 |

**32,768 GPUs (2026-12-29):** 8,192 engines, 102,400 sessions, 1,566,720 calls, cache-aware: 65 min, 57.2 million engine steps, about 82 GB on the same 125 GB host (another simulation ran beside its first
minutes). TTFT / TPOT 398 / 50 ms, prefix hits 88.1%, as at 16,384. 65,536 GPUs do not fit: stopped at about 114 GB after 18 minutes.

At 1,024 GPUs the same runs give 394 / 50 and 2,059 / 107 ms in under 3 minutes. Two limits: 96-97% of the steps lie beyond the H100 profile and are
extrapolated, and copies of a session share no tokens, so nothing here can show sharing between sessions. For that, `--group-prefix-tokens N` and
`--prefix-groups G` now put a shared system prompt before every prompt, one per group of sessions.

## Modeled, not yet checked against real vLLM

- **KV offload to CPU** (`--kv-offload-gib`), now partly checked. vLLM's OffloadingConnector
  scheduler half runs unmodified; augur stands in for its GPU worker
  (augur/sim/offload.py). Checked against augur's own logs only: sync and
  async runs replay step for step, and runs repeat exactly. Transfer time is
  latency + bytes / bandwidth on three FIFO lanes (stores, loads, sync loads)
  that do not share bandwidth. Checked against real runs since 2026-11-21
  (section 3: exact replay, end to end within 3-4% mean TTFT);
  `scripts/real_offload_check.sh` reruns the check.
- **Secondary KV tiers** (`--kv-offload-tier`). vLLM's TieringOffloadingManager
  runs unmodified (stores cascade from the CPU tier to every secondary tier;
  hits there are promoted to the CPU tier, then loaded to the GPU). augur's
  `SimMemoryTier` stands in for the tier itself: capacity with LRU eviction,
  a write lane and a read lane, each FIFO at latency + bytes / bandwidth on
  the virtual clock. Checked against augur's own logs (exact replay, sync and
  async). Nothing real to compare with yet; the same goes for a pool shared by
  several engines (section 9). `--kv-offload-tier cxl:GIB` takes
  LLMServingSim's cxl_mem defaults, 60 GB/s and 250 ns per device (the fork's
  example values, not a measured device).
- **vLLM Router policies** (`--router`). Ported from the router's source
  (src/policies, main of 2026-11-18): random, power-of-two, cache-aware
  (its default; per-engine token prefix trees), consistent-hash,
  rendezvous-hash, sticky-least-loaded. Its hash function is replaced by
  BLAKE2b (engine URLs are synthetic, so placement is statistically, not
  bit-for-bit, the same); every engine is healthy.
- **kv-aware router** (`--router kv-aware`). Scoring ported from the vLLM
  Router's kv_aware.rs (only part of its source was read): cost = (new prefill
  + active prefill) x (batch + 1), GPU blocks credited 1.0 and CPU-tier blocks
  0.8, the last token never credited. The index is fed by vLLM's own KV events
  (block pool and offload connector) when each step lands, with no transport
  delay. Ties go to the lowest engine id (the router picks at random). Block
  hashes are vLLM's own; the router's hashing was not checked. With PD only
  prefill placement uses it.
- **KV offload with PD and DP.** vLLM's MultiConnector of NIXL and the
  OffloadingConnector (NIXL first: remote KV wins, else the CPU tier). DP ranks
  run the offload worker: sync rounds commit loads when the round is priced;
  async rounds start loads at launch and ignore store-flush waits (both
  approximations). Checked by exact replay of augur's own logs (every engine,
  sync and async), not against hardware.

- **EAGLE / EAGLE-3 / MTP** (`--speculative-method`). vLLM's scheduling,
  lookahead slots and KV for the draft layers are vLLM's own, driven by a
  synthetic draft config (no weights). The drafter's time is an approximation:
  k passes priced as one target decoder layer plus 2-3x o_proj, final norm,
  lm_head and sampler. Acceptance is a rate parameter. Verification attention
  is priced at query length 1 unless the profile has longer decode queries.
  Not checked against a real EAGLE head.

- **Transfer contention** (`--contention on`, off by default). Every KV
  transfer (offload stores and loads, tier writes and reads, PD pulls) is a
  flow through shared resources: each GPU's PCIe link per direction, the host's
  PCIe root, host memory, each tier and each GPU's NIC, shared max-min fairly
  (augur/sim/fabric.py); offload lanes stay FIFO streams, and completion times
  reach vLLM's connectors as before, so its scheduler reacts. One flow alone
  costs what the uncontended model charges, and a single shared link
  reproduces the PD link model to the ns. Calibrated on the RTX 4060 Ti host
  (section 3): 12.7 / 13.15 GB/s per direction, GPU-to-host 15% slower while
  host-to-GPU runs (`--d2h-duplex-penalty`), two GPUs independent on an idle
  host, host memory shared under CPU load (`--host-mem-background-gbps`;
  aggregates of 14 and 24 GB/s reproduced, the per-GPU asymmetry is not). A
  step beside transfers takes t x (1 + K x PCIe rate / GPU memory
  bandwidth), sampled at its start, with K = 1.1 for decode-only steps
  (`--hbm-interference`) and 0.1 for steps with prefill tokens
  (`--hbm-interference-prefill`), fitted on real vLLM steps (below). With
  contention off, outputs and the real-GPU replays are unchanged; with it on,
  own-log replay is exact.

  Checked against real contended runs (2026-11-23, one RTX 4060 Ti,
  `KV_GIB=4 scripts/real_offload_check.sh`): SWE-bench 50 sessions with a
  16 GiB CPU tier and the GPU KV cache cut to 4 GiB (37,440 tokens), so
  138 GB is loaded back and 341-348 GB stored per run. Transfers ran at the
  idle-host rates (12.6-12.8 GB/s loads, 12.3-13.0 stores): the link itself
  was not contended, and the fabric agrees (the same transfers with and
  without it). What the real runs do show is the GPU slowing down beside
  transfers. Replaying each run through the fabric gives every real step's
  PCIe rate; against steps with none, measured / predicted rose by
  4.4% (async) and 5.6% (sync) for decode steps beside a one-way transfer
  (8.9-11% with both directions), and by 0.1-0.8% for steps with prefill
  (`scripts/fit_hbm_interference.py`): K = 0.99 / 1.25 for decode and
  0.17 / 0.03 with prefill. The microbenchmark's 1.4 (a memory-bound GEMV
  kernel) was too high for real steps, and for compute-bound ones by far.
  End to end, mean TTFT / TPOT / latency (K fitted on these runs, so this is
  a calibration, not a held-out check):

  | Run | Contention off | On, K = 1.4 (before) | On, fitted K |
  | --- | --- | --- | --- |
  | async | −1.1 / −0.8 / −1.0% | +2.4 / −0.2 / +2.0% | −0.1 / −0.8 / −0.2% |
  | sync | −0.6 / −1.0 / −0.5% | −0.9 / −1.2 / −0.7% | −0.8 / −0.2 / −0.7% |

  Decisions: both replay exactly (24,373 / 24,373 async, 24,195 / 24,195
  sync). The sync run first differed in 4 steps: vLLM's worker submits a
  step's async loads after the forward and polls only once its CPU has
  launched the copies, so a large load (127 blocks, 233 MB) was reported in
  the step that issued it, which took 71.5 ms against ~31. Replay now reports
  such a job in its issuing step too. That CPU time is not priced in normal
  runs: steps reporting loads ran 0.7 s (sync) and 0.3 s (async) longer than
  priced over runs of 990 and 940 s. Four host
  processes streaming memory barely slow one GPU's copies (H2D −2%, D2H 0%;
  the losses of 11-56% need both GPUs copying), so a loaded-host run on one
  GPU was not made. Before 2026-11-23 `--hardware RTX4060Ti` had no GPU
  memory bandwidth, so interference was off for it unless `--hbm-bw-gbps` was
  given; it now defaults to 288 GB/s.

  What it changes, on SWE-bench sessions compressed 500x on 8 engines per
  host (Qwen3-1.7B, 16 GiB CPU tier each): with 100 GB/s of host memory and
  PCIe root, about 5% of scheduling steps differ and latency moves 0.1%; with
  host memory busy (6 GB/s free) offload transfers take 3-5x longer, half the
  steps differ and mean TTFT rises 3.2%; with prefill/decode (4+4) and KV
  pulls sharing NICs at 12.5 GB/s, 82% of steps differ and p99 TPOT rises from
  27.4 to 29.8 ms. Wall time +2 to +7%. Not checked against contended real
  runs at 8 GPUs per host (these numbers predate the fitted K).

## Not modeled yet

- Pipeline parallelism; storage tiers (files, object stores) as anything but a slower memory tier.
- API-server time as a function of prompt length (one constant now).
- On the shipped tables: MoE at TP 8, and DP layouts other than DP2 + EP2 of
  TP1 ranks (they use the fork). TP4 is shipped for the projected bundle only
  (bf16-tp4proj).
