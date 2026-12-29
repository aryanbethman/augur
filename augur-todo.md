# augur to-do

Goal: augur replaces running vLLM on GPUs for serving research. It runs vLLM's own control plane, unmodified, on a
virtual clock. Focus now: scale, speed and research value, then a simulator others can install and reuse.

Sections are in priority order, and so are the items inside each. Status: [ ] open, [~] in progress.
Finished work lives in docs/accuracy.md and git history, not here.

Rule for every change: output stays byte-identical unless the change is meant to move it, the six real-GPU replays
stay exact, and the full test suite passes.

Rule for large-scale runs (items 1, 2, 16): engines must be loaded as in production, so time goes to real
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
   prompt is shown on two real engines (docs/accuracy.md section 11). Open: larger runs; augur is 1-11% too fast in those real runs.
7. [ ] **The saving from shared KV is too large beside prefill chunks and for unequal contexts:** agents with long contexts come out 3-6% too fast. Both effects are
   measured, two corrections failed on recorded runs (docs/accuracy.md section 11, branch `shared-kv-corrections`). A third test on eight new real workloads failed too.
   It cancels against item 8's 3-5%. Both corrected together: latency error 3.1 to 2.2% on eight more new workloads, but one got worse by 1.44 points where the rule allows 1, so not adopted.
8. [ ] **Shared KV:** decodes sharing much of their KV are 3-5% too slow at 48 requests or more, because the curve was measured on equal contexts (fitted anew on the branch, see item 7); which requests share with which is not
   priced (in batches of 3 to 7 it matters who runs side by side); prefill chunks that read a shared prefix are not discounted.
   The finer grid and the decode measurements (`augur.profile`, stages layers and decode) exist for Qwen3-1.7B on the RTX 4060 Ti only.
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
