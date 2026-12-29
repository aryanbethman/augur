# augur to-do

Goal: augur replaces running vLLM on GPUs for serving research. It runs vLLM's own control plane, unmodified, on a
virtual clock. Focus now: scale, speed and research value, then a simulator others can install and reuse.

Part A lists every feature that works today, part B what is open, in priority order. Status: [x] done, [~] in progress, [ ] open.
How each finished feature was checked, strongest first:
- **real:** compared with real vLLM on GPUs (decisions replayed step for step, or times, or both; docs/accuracy.md);
- **tests:** covered by the test suite or by replays of augur's own logs, nothing real to compare with yet;
- **run:** tried by hand, no automated test.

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
- [x] Prefix caching, chunked prefill, preemption (real); running without chunked prefill (run)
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
- [x] Parallel workers with byte-identical output (tests)
- [x] 32,768 GPUs on one host in 65 minutes (simulated; steps mostly beyond the H100 profile)

**KV beyond the GPU, and CXL**
- [x] KV offload to CPU memory through vLLM's OffloadingConnector, with your own eviction policy (real)
- [x] Offload together with prefill/decode and with data parallelism (tests)
- [x] Further tiers behind the CPU one, with CXL numbers (tests; no CXL hardware to compare with)
- [x] One CXL pool shared by several engines, with a capped port (tests)
- [x] LMCache, its own connector and cache manager, one server or shared by engines (real for one server)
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

**Checking and research tools**
- [x] Step logs, exact replay, per-step price check, error breakdown, trace client for real servers (real)
- [x] `scripts/check_real_runs.py`: replay and score every recorded real run
- [x] Example scheduler and eviction policies (real)
- [x] Comparisons with LLMServingSim, BLIS, Frontier, Vidur and Dooly

# Part B: what is open

**Needed before others use it or the paper goes out**
- [ ] A LICENSE: there is none in the repository, so nobody may legally reuse it. The owners choose.
- [ ] CI has never run (it starts on `main` and on pull requests) and the Docker image was never built.
- [ ] Automated tests for options only tried by hand on 2026-12-29: `--enforce-eager`, `--no-chunked-prefill`, `--no-prefix-caching`, `--tp-link-bw`, `--tp-link-latency-ns`,
      `--replay-arrivals`, `--router-decode-term`, `--lmcache-eviction`. `--roofline-params` has neither.
- [ ] H100 profile for long contexts (item 12). Every large-scale result leans on it: 96-99.9% of those steps are extrapolated today.
- [ ] The shared-prompt price (items 7 and 8): the fifth and last test of its correction is running (2026-12-29).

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

1. [ ] **Prefill/decode engines with workers.** Worth at most 3.7-4.0x with 8 workers (measured 2026-12-26,
   docs/accuracy.md section 7), less once the pulls' ends are ordered too. Design: windows that end at the next instant a
   prefill can hand a call over (known when its step starts) or an unpulled call can start its pull; the decode placement
   and the pulls' ends go through main, a handover applied in the instant it happens, after that instant's steps have
   started. It is the riskiest change left in the event loop: byte-identical output or nothing.
   **Workers wait for each other** on session workloads: 16 workers keep 4 to 7 cores busy (70B on 16,384 GPUs), probably because a session's
   next call may come right after an answer, which bounds how far a worker may run ahead. Finding a longer safe window is the
   biggest speed-up left.
2. [ ] **Router choice at scale, for real.** 2 real engines anchor placement (augur matches 95-100%), but augur and BLIS rank
   the routers differently at 64 and 1,024 engines. Settling which router is best needs more GPUs (rented).

## 2. Accuracy (docs/accuracy.md sections 9 and 10)

3. [ ] **The shared-KV curve of the other shipped profiles** (H100, RTX PRO 6000). Without it they price prefix-cached workloads too
   slow, by 10-12% on Qwen3-4B multi-turn. `augur.profile_shared measure --grid all`, then `fit --profile`, under a minute on each GPU.
4. [ ] **OpenHands sessions come out 4-5% too fast** (docs/accuracy.md section 10). In batches of 3 to 7 requests with a common prompt it matters
   which of them the attention kernel runs side by side; the price only knows how much is shared in all.
5. [ ] **The front end:** about 4 ms too slow at light load since the host runs at full CPU speed; a disconnect takes 0.3 ms, not 3.4.
6. [~] **Sharing between sessions at scale:** copies of `--replicate-sessions` can now share a system prompt per group
   (`--group-prefix-tokens`, `--prefix-groups`), nine routers are compared on it at 16 engines, and the default router's collapse with one system
   prompt is shown on two real engines (docs/accuracy.md section 11). At 1,024 and 4,096 simulated GPUs kv-aware
   beats the default in every case; 16,384 is running. Open: augur is 1-11% too fast in the real runs.
7. [ ] **The saving from shared KV is too large beside prefill chunks and for unequal contexts:** agents with long contexts come out 3-6% too fast. Both effects are
   measured, two corrections failed on recorded runs (docs/accuracy.md section 11, branch `shared-kv-corrections`). A third test on eight new real workloads failed too.
   It cancels against item 8's 3-5%. Both corrected together: latency error 3.1 to 2.2% on eight more new workloads, but one got worse by 1.44 points where the rule allows 1, so not adopted.
8. [ ] **Shared KV:** decodes sharing much of their KV are 3-5% too slow at 48 requests or more, because the curve was measured on equal contexts (fitted anew on the branch, see item 7); which requests share with which is not
   priced (in batches of 3 to 7 it matters who runs side by side); prefill chunks that read a shared prefix are not discounted.
   The sharing and decode measurements (`augur.profile`, stages shared and decode) exist for both RTX 4060 Ti profiles, whole decode steps
   (`augur.profile_step`) for Qwen3-1.7B only, and none of them for the H100 and RTX PRO 6000.
9. [ ] **LMCache replay:** the step log lacks the lookups' answers and the loads' ends.

## 3. Standalone and reusable

10. [~] **Install and run anywhere.** Done: no GPU or driver needed, vLLM 0.33 to 0.36, `scripts/setup_fork.sh`, a Dockerfile
   and a CI workflow. The setup script was run from scratch; the Docker build and the workflow were not. Open: a LICENSE (the
   owner's choice).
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
