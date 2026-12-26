# augur to-do

Goal: augur replaces running vLLM on GPUs for serving research. It runs vLLM's own control plane, unmodified, on a
virtual clock. Focus now: scale, speed and research value, then a simulator others can install and reuse.

Sections are in priority order, and so are the items inside each. Status: [ ] open, [~] in progress.
Finished work lives in docs/accuracy.md and git history, not here.

Rule for every change: output stays byte-identical unless the change is meant to move it, the six real-GPU replays
stay exact, and the full test suite passes.

Rule for large-scale runs (items 1, 2, 13): engines must be loaded as in production, so time goes to real
scheduling work, not start-up, idle engines or a draining tail. scripts/baselines/speed.py's defaults do this:
replicated ShareGPT at 10 req/s per GPU and SWE-bench at 0.2 sessions/s per GPU (the real single-GPU runs' rates).
Report each run's busy share, mean batch against the real run's, and start-up CPU apart from the run
(docs/accuracy.md section 7).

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
2. [ ] **Router choice at scale, for real.** 2 real engines anchor placement (augur matches 95-100%), but GPU 1's clock
   lock hides timing, and augur and BLIS rank the routers differently at 64 and 1,024 engines. Settling which router
   is best needs unlocked GPUs (rented, item 11).

## 2. Checks that need the 4060 Ti host (its NVIDIA driver is down since the reboot of 2026-12-26)

Everything here is written and tested without a GPU; what is missing is the real run. About 15 min of GPU each.

3. [ ] **LMCache against a real server:** `scripts/real_lmcache_check.sh` (never run). Then replay with LMCache, for which
   the step log lacks the lookups' answers and the loads' ends.
4. [ ] **Clients that give up, for real:** `CLIENT_ARGS="--request-timeout-s 20" scripts/real_trace_run.sh`, replay it, and
   measure how long a disconnect takes to reach the engine (augur assumes `--frontend-latency-ms`).
5. [ ] **Real runs on vLLM 0.36:** the six replays, and async KV offload, where 0.36 decides differently from 0.33
   (docs/accuracy.md section 8). Then the CPU term and the front-end constants, which are 0.33's.

6. [ ] **Two step-time gaps the logs cannot settle** (docs/accuracy.md section 8), each a short microbenchmark:
   - a prefill chunk below 2,048 tokens beside a few decodes takes about 5 ms longer than priced (1,024 + 1 tokens: 86.4 ms
     against 81.6; 1,024 alone: 80.6 against 80.9), which makes `augur bench` TTFT 5-6% low at light load;
   - decodes sharing much of their KV: 3-5% too slow at 48 requests or more, too fast below 16
     (`python -m augur.profile_shared measure`), and prefill chunks that read a shared prefix are not discounted.

## 3. Standalone and reusable

7. [~] **Install and run anywhere.** Done: no GPU or driver needed, vLLM 0.33 to 0.36, `scripts/setup_fork.sh`, a Dockerfile
   and a CI workflow. The setup script was run from scratch; the Docker build and the workflow were not. Open: a LICENSE (the
   owner's choice).
8. [ ] **An unreleased vLLM on day one:** a release candidate or an open pull request run without changes to augur.

## 4. Needs rented GPUs

9. [ ] **H100 profiles** for Llama-3.1-70B TP4 out to 32k KV tokens (the shipped one stops at 2,048 KV tokens and
   2,048 tokens per step; augur warns and reports steps_beyond_profile). About 4-12 GPU hours.
10. [ ] **MoE with wider expert parallelism** than DP2 + EP2 of TP1 ranks: profile those layouts, then price them from
   tables. Today they fall back to the fork's legacy EP table (unverified; its collective rule was derived for two
   ranks, and DP rounds through ASTRA-Sim cost ~25 ms each). MoE TP8 has no profile to fit against.
11. [ ] **Real prefill/decode replay** (one prefill and one decode engine; needs NIXL), and multi-GPU timing on
   GPUs without a clock lock (GPU 1 here is locked).
12. [ ] **The per-step CPU term on a second host.** 1.3 ms is one host's value (i7-12700, vLLM 0.33).
13. [ ] **Engines across hosts:** the same worker sync over the network, for 100k+ GPUs.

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
