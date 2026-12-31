# augur to-do

Goal: augur replaces running vLLM on GPUs for serving research. It runs vLLM's own control plane, unmodified, on a
virtual clock. Focus now: scale, speed and research value, then a simulator others can install and reuse.

Part A lists every feature that works today, part B what is open, in priority order. Status: [x] done, [~] in progress, [ ] open.
How each finished feature was checked, strongest first:
- **real:** compared with real vLLM on GPUs (decisions replayed step for step, or times, or both; docs/accuracy.md);
- **tests:** covered by the test suite or by replays of augur's own logs, nothing real to compare with yet.

Rule for every change: output stays byte-identical unless the change is meant to move it, the six real-GPU replays
stay exact, and the full test suite passes.

Rule for large-scale runs (items 1, 2, 16): engines must be loaded as in production, so time goes to real
scheduling work, not start-up, idle engines or a draining tail. scripts/baselines/speed.py's defaults do this:
replicated ShareGPT at 10 req/s per GPU and SWE-bench at 0.2 sessions/s per GPU (the real single-GPU runs' rates).
Report each run's busy share, mean batch against the real run's, and start-up CPU apart from the run
(docs/accuracy.md section 7).

# Part A: what augur does (checked against the code on 2026-12-29)

**The engine: vLLM's own code on a virtual clock**
- [x] vLLM's scheduler, KV-cache manager and block pool, unmodified, with no GPU and no weights (real: 207 recorded runs, 1.06 million steps, identical decisions)
- [x] Prefix caching, chunked prefill, preemption (real); running without chunked prefill (tests)
- [x] Synchronous and asynchronous scheduling (real)
- [x] Priority scheduling; your own scheduler class through `--scheduler-cls`, the same file a real server loads (real)
- [x] Speculative decoding with ngram drafts, token-faithful when the outputs are known (real)
- [x] EAGLE, EAGLE-3 and MTP drafts: vLLM's drafter path, acceptance as a rate (tests)
- [x] Structured outputs through vLLM's xgrammar path (real)
- [x] KV-cache size as vLLM computes it; fp8 KV (block size only, priced as bf16)
- [x] Sliding-window, MLA, Mamba-hybrid and mixed models: vLLM's KV-cache behaviour (tests; no step prices shipped for them)
- [x] vLLM 0.33 to 0.36 (real on 0.33 and 0.36; eleven configurations run on 0.34 and 0.35)

**Many GPUs**
- [x] Tensor parallelism, with collectives priced as ASTRA-Sim does (real at TP 2; TP 4 and 8 simulated)
- [x] Data parallelism and MoE expert parallelism (real decisions on a small MoE, DP2 + EP; larger layouts through the LLMServingSim fork)
- [x] Prefill/decode over vLLM's NIXL connector (real, one prefill and one decode server)
- [x] Many engines behind a router: least-loaded, round-robin and the vLLM Router's seven policies (real on two engines: round-robin, cache-aware, kv-aware; the others tests)
- [x] Sharing-aware router, augur's own experiment (tests; gains little, kept as a tool)
- [x] Mixed clusters with `--engine-group` (tests)
- [x] Parallel workers with byte-identical output, prefill/decode included (tests, and 240 random configurations)
- [x] 32,768 GPUs on one host in 65 minutes (simulated; steps mostly beyond the H100 profile)

**KV beyond the GPU, and CXL**
- [x] KV offload to CPU memory through vLLM's OffloadingConnector, with your own eviction policy (real)
- [x] Offload together with prefill/decode and with data parallelism (tests)
- [x] Further tiers behind the CPU one, with CXL numbers (tests; no CXL hardware to compare with)
- [x] One CXL pool shared by several engines, with a capped port (tests)
- [x] LMCache, its own connector and cache manager, one server or shared by engines (real for one server: times, and decisions replayed step for step)
- [x] Transfer contention on PCIe, host memory, tiers and NICs (real on one and two GPUs; larger hosts simulated)

**Workloads**
- [x] `augur bench`: the arguments, sampling and report of `vllm bench serve` (real)
- [x] Traces of requests and of agent sessions with tool calls that grow turn by turn (real: SWE-bench, OpenHands, GAIA, AgentX, Mooncake)
- [x] Copies of a session trace for large clusters, with a system prompt shared per group (tests)
- [x] Clients that give up, and a limit on requests in flight (real)

**Step prices**
- [x] Shipped profiles: RTX 4060 Ti (Qwen3-1.7B, 4B), RTX PRO 6000 (Llama-3.1-8B, Qwen3-30B-A3B), H100 (Llama-3.1-70B, short contexts only)
- [x] Decodes that share KV blocks, and decodes of unequal context (real, 4060 Ti only)
- [x] `augur.profile`: profile a new GPU or model (real, two models)
- [x] No profile: `--cost roofline` from datasheet numbers (25-40% off), `--cost fixed`, and scales fitted on one real run
- [x] A warning and a count when a run goes beyond its profile
- [x] The API server's and the client's time around the engine, for token-id and for text prompts (real)

**Checking and research tools**
- [x] Step logs, exact replay, per-step price check, error breakdown, trace client for real servers (real)
- [x] `scripts/check_real_runs.py`: replay and score every recorded real run
- [x] Example scheduler and eviction policies (real)
- [x] Comparisons with LLMServingSim, BLIS, Frontier, Vidur and Dooly

# Part B: what is open

**Needed before others use it or the paper goes out**
- [ ] A LICENSE: there is none in the repository, so nobody may legally reuse it. The owners choose.
- [x] CI runs on `main` and on pull requests: the suite on vLLM 0.33 and 0.36, and the Docker image built and tried on the README's
  example. All nine jobs passed on pull request 7 (2026-12-31).
- Also needed for the paper, listed below: the H100 profile for long contexts (item 12; 96-99.9% of the steps in the large runs are extrapolated today).

The order of work agreed on 2026-12-29 is done.

## 1. Scale, speed and utility (no new hardware)

Where things stand (docs/accuracy.md sections 5-7):
- **Speed** (scale study, quiet host, 2026-11-29): with `--workers 16`, augur's wall time beats BLIS's CPU time from
  64 GPUs up on ShareGPT (40 against 95 s at 256) and from 256 up on SWE-bench (287 against 1,354 s at 1,024, on
  2026-12-26). BLIS still wins at 16 GPUs, where augur's ~7 s start-up dominates, and spends 1.3-7x less CPU than
  one augur process.
- **Memory:** on SWE-bench at 1,024 GPUs augur needs 3.7 GB (one process) or 4.6 GB (16 workers), against BLIS's
  62 GB. BLIS passes 100 GB on ShareGPT at 1,024 GPUs and on SWE-bench at 4,096. augur runs SWE-bench at 16,384 GPUs
  in 76 GB (16 workers, 1 h 55 min) and ShareGPT at 16,384 in 75.7 GB (51 min). Least-loaded routing no longer
  stops the workers at each arrival (ShareGPT 256 GPUs, 8 workers: 92 to 60 s).
- **Utility:**
  - BLIS with one fixed speculation acceptance rate picks the wrong ngram depth on code, RAG and chat, outside
    run-to-run noise. augur's picks hold within noise.
  - Scheduler policies written once rank the same in real vLLM and augur, over two real runs each.
  - On 2 real engines augur places 95-100% of requests where real round-robin and cache-aware routing did; BLIS
    places 50-54%.
  - Structured outputs run through vLLM's own xgrammar path and replay a real run step for step; BLIS has none.

BLIS's scheduler port is exact on our runs, so better scheduling logic is not a claim augur can make. augur wins
where the answer depends on token content and vLLM's own block ids (overlapping prompts, shared-KV pricing,
speculation acceptance), on memory at scale, and on running a researcher's code unchanged. It will not win CPU per
step. Compiling vLLM's scheduler with Cython was tried and gave 5-7% (not adopted; docs/accuracy.md section 7).

1. [x] **Prefill/decode engines with workers** (2026-12-30): 2.4x faster with 16 workers at 128 GPUs, 2.7x at 512, same bytes. The longer safe window
   found for it also makes ordinary runs with 16 workers 1.7-2.3x faster at 512 GPUs, 1.4x at 1,024 and no faster at 16,384 (docs/accuracy.md section 7).
   [x] With shared system prompts the routers' lookups held the workers up (2026-12-30): the default router is now 2.1x faster at 1,024 GPUs and 3.3x at 4,096,
   kv-aware 1.2x at 4,096, same results. [x] kv-aware stopped the workers at every call; they now run ahead by the API server's 1.5 ms (same results,
   with the lookups 1.6x faster than before at 4,096 GPUs and 3.3x at 16,384: 4.5 hours to 83 minutes). [x] The default router at 16,384 GPUs with 1,024 prompts: same result, no faster (2,511 and 2,536 s).
   Left out: `--pd-contention`, client timeouts and cancelled calls, shared CXL pools.
2. [ ] **Router choice at scale, for real.** 2 real engines anchor placement (augur matches 95-100%), but augur and BLIS rank
   the routers differently at 64 and 1,024 engines. Settling which router is best needs more GPUs (rented).

## 2. Accuracy (docs/accuracy.md sections 9 and 10)

3. [ ] **The shared-KV curve of the other shipped profiles** (H100, RTX PRO 6000). Without it they price prefix-cached workloads too
   slow, by 10-12% on Qwen3-4B multi-turn. `augur.profile_shared measure --grid all`, then `fit --profile`, under a minute on each GPU.
4. [~] **The other profiles' price of one request:** the profiler timed it on cached data (4-6% too fast at 4,000 to 8,000 tokens). Corrected for Qwen3-1.7B on the RTX 4060 Ti and in `augur.profile` (2026-12-29; TTFT error of
   eight new workloads 11.7 to 3.8% together with the API server's times). Qwen3-4B: measured (2.6-4.0% too fast), but not adopted: latency over 13 recorded runs 1.554 to 1.562%,
   over eight new light workloads 2.43 to 2.60%. Closed. H100 and RTX PRO 6000 need their GPUs.
5. [ ] **Small errors found on the way:** runs with KV offload are 3% off, mostly too fast: steps beside a load are 0.6-4.3 ms slower in reality, and `--contention on`, which
   models that, makes the recorded runs worse (3.00 to 3.28%), above all AgentX: tested again with 8 simulations per run (2026-12-31): no help (2.88 to 2.97%), it stays off; the six SWE-bench runs are truly too fast (1.4-5.5%), cause open; two agents at a time in synchronous mode are 4% too slow;
   a disconnect takes 0.3 ms, not 1.5; the first token reaches the client later after a long prompt (0.9 ms at 256 tokens, 10.4 at 20,000; augur 2.0).
6. [~] **Sharing between sessions at scale:** copies of `--replicate-sessions` can now share a system prompt per group
   (`--group-prefix-tokens`, `--prefix-groups`), nine routers are compared on it at 16 engines, and the default router's collapse with one system
   prompt is shown on two real engines (docs/accuracy.md section 11). At 1,024, 4,096 and 16,384 simulated GPUs kv-aware
   beats the default in every case. Open: augur is 1-11% too fast in the real runs;
   [x] which calls of the default router are slow (2026-12-31): with 8 and 16 prompts those its overload rule sends away from their prefix, with 4 those queued on the busiest engines; without the rule mean TTFT is 15 s to 35 minutes. The router tables used API-server times from
   before their correction, so they are run again: [x] 1,024 and [x] 4,096 GPUs (2026-12-30: kv-aware's mean TTFT 26% lower with 50 sessions per
   prompt at both sizes); [x] 16,384 GPUs (2026-12-31: 27% lower). [x] 800 against 200 sessions per prompt (2026-12-31): at 1,024 GPUs the default is worst at 100 to 400, where its overload rule holds for minutes; at 4,096 GPUs 800 are slow too (1,117 ms), so sessions per prompt alone do not decide it. [x] The rule counted at 16,384 GPUs with 64 prompts: 5.7% of the calls, nearly all in the first 90 s, hence 738 ms. [x] kv-aware at the same points: flat, 402 to 426 ms.
7. **The shared-prompt price: closed as a known limit (2026-12-29).** The saving is too large beside prefill chunks and too small for large batches of unequal context; the two mostly cancel. Both causes are measured,
   five corrections failed on real runs under rules fixed first, and the price stays (docs/accuracy.md section 11; branch `shared-kv-corrections`). The shipped price is 2.9% off in latency over 26 blind workloads.
8. [ ] **Sharing and decode measurements for the other profiles:** `augur.profile`'s stages shared and decode exist for both RTX 4060 Ti profiles, whole decode steps (`augur.profile_step`)
   for Qwen3-1.7B only, and none of them for the H100 and RTX PRO 6000 (see item 3).

## 3. Standalone and reusable

10. [~] **Install and run anywhere.** Done: no GPU or driver needed, vLLM 0.33 to 0.36, `scripts/setup_fork.sh`, a Dockerfile
   and a CI workflow. The setup script was run from scratch, and CI runs the tests and builds the image on GitHub's
   machines, which have no driver. Open: a LICENSE (the owners' choice).
11. [ ] **An unreleased vLLM on day one:** a release candidate or an open pull request run without changes to augur.

## 4. Needs rented GPUs

12. [ ] **H100 profiles** for Llama-3.1-70B TP4 out to 32k KV tokens (the shipped one stops at 2,048 KV tokens and
   2,048 tokens per step; augur warns and reports steps_beyond_profile). About 4-12 GPU hours.
13. [ ] **MoE with wider expert parallelism** than DP2 + EP2 of TP1 ranks: profile those layouts, then price them from
   tables. Today they fall back to the fork's legacy EP table (unverified; its collective rule was derived for two
   ranks, and DP rounds through ASTRA-Sim cost ~25 ms each). MoE TP8 has no profile to fit against.
14. [ ] **Multi-GPU timing on faster links** (NVLink, InfiniBand). Prefill/decode and TP 2 are checked on two 4060 Tis over PCIe.
15. [ ] **The per-step CPU term on a second host.** 1.3 ms is one host's value (i7-12700, vLLM 0.33).
16. [ ] **Engines across hosts:** the same worker sync over the network, for 100k+ GPUs.

## 5. Parked

No work planned; kept so the findings are not lost.

- Pipeline parallelism; EAGLE with DP; MoE MTP pricing (needs per-layer MoE); profiling a real EAGLE head.
- Contention: refit K and host memory on more hosts and GPUs and on two-socket hosts; a transfer-bound run; the
  measured per-GPU asymmetry of copy bandwidth under CPU memory load is not reproduced.
- Tiered offload: a real-hardware check (CXL or a second memory pool); storage tiers (fs/obj) as more than a slow
  memory tier.
- LMCache: storage behind its CPU cache, prefill/decode, DP, contention and kv-aware routing with it.
- Not suggested by any measurement yet, and mostly logic of our own rather than vLLM's: autoscaling, engine failures,
  prefill/decode role switching. LoRA needs step times nobody has profiled.
- Accuracy refinements:
  - stepcheck builds its dispatcher without the speculative config (0.2%);
  - the shared-KV term on other GPUs, at query length > 1 and for prefill chunks;
  - more than one run per policy in the plugin study, a second workload, and kv-aware routing at scale;
  - the breakdown's step/decision split is not meaningful on always-busy runs;
  - SWE-bench at 2.0 sessions/s async: augur preempts 7 times against real's 20 (replay exact, so step time);
  - async DP: an idle DP group sleeps where vLLM runs dummy rounds until the next sync.
  - profiling: a second `augur.profile` run to measure run-to-run noise, and why GEMMs at 512-2,048 tokens came
    out 5.5% faster on 2026-11-30 than in the shipped profile;
  - structured outputs: later structured calls wait 78 ms longer than plain ones in the real run, 3 ms in augur;
    grammars with EAGLE or MTP drafts; the backend's 580 ms start-up blocks only the first request.
- LLMServingSim's scheduler against vLLM's under a cut KV cache: higher session rates did not separate them
  (docs/accuracy.md section 4), because KV, not the rate, sets the batch.
- Front end: token-id prompts (the trace client) and other hosts.
- Ask Revati's authors for their code.
