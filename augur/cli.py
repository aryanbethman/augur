"""augur command line: run a workload on simulated vLLM engines."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import functools
import json
import os
import shlex
import sys

from augur.cost import parse_class_scales
from augur.cost.profiles import default_fork
from augur.cost.tables import GPU_FACTS, gpu_mem_bw_gbps, measured_reserve_gib, profile_vllm_memory
from augur.sim.grammar import (GRAMMAR_COMPILE_MS, GRAMMAR_HIT_MS, GRAMMAR_INIT_MS, GRAMMAR_STEP_US,
                               StructuredOutputsError)
from augur.sim.router import ROUTERS, make_router


def pin_hash_seed(module: str) -> None:
    """Re-run this program once with PYTHONHASHSEED=0 if it is unset.

    vLLM iterates sets of request ids (e.g. the requests finished in a step),
    so with KV offload the order the CPU tier ranks blocks for eviction, and
    so later hits, depends on Python's string hashing, which is random per
    process unless the seed is fixed at start-up. Pinned, a run repeats
    exactly; a real vLLM run to compare with should use the same seed.
    Called by: cli.main, bench.main (as programs only)."""
    if os.environ.get("PYTHONHASHSEED") is not None:
        return
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, "-m", module, *sys.argv[1:]])


def _scheduler_cls(a) -> str | type | None:
    """The scheduler class of the run: --scheduler-cls (checked to be a vLLM scheduler of the run's sync / async
    kind), with the step log added when --step-log-vllm is set; else the logging scheduler alone, or None for
    vLLM's own. Raises ValueError. Called by: main."""
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler
    cls = None
    if a.scheduler_cls:
        try:
            cls = resolve_obj_by_qualname(a.scheduler_cls)
        except (ImportError, AttributeError, ValueError) as e:
            raise ValueError(f"--scheduler-cls {a.scheduler_cls}: cannot import it ({e})") from None
        if not (isinstance(cls, type) and issubclass(cls, Scheduler)):
            raise ValueError(f"--scheduler-cls {a.scheduler_cls} is not a subclass of vLLM's Scheduler")
        is_async = issubclass(cls, AsyncScheduler)
        if is_async != a.async_scheduling:
            fix = "pass --no-async-scheduling" if is_async else "pass --async-scheduling or subclass AsyncScheduler"
            raise ValueError(f"--scheduler-cls {a.scheduler_cls} is {'an async' if is_async else 'a synchronous'} "
                             f"scheduler but the run is {'async' if a.async_scheduling else 'synchronous'}: {fix}")
    if not a.step_log_vllm:
        return cls
    os.environ["AUGUR_STEP_LOG"] = a.step_log_vllm
    if cls is not None:
        from augur.verify.hooks import with_step_log
        return with_step_log(cls)
    return ("augur.verify.hooks.LoggingAsyncScheduler" if a.async_scheduling
            else "augur.verify.hooks.LoggingScheduler")


def _tp_params(a, cpu_bw, cpu_lat) -> dict:
    """TableCost keyword arguments for TP>1 or a DP + EP group: flags, or the cluster config file (then a flag that
    contradicts it is an error). With --dp N the file must hold one node of N TP instances in one DP group, expert
    parallel over all of them."""
    flags = {"link_bw": a.tp_link_bw, "link_latency_ns": a.tp_link_latency_ns, "npu_mem_bw": a.npu_mem_bw,
             "cpu_mem_bw": cpu_bw, "cpu_mem_latency_ns": cpu_lat}
    if a.lss_cluster_config:
        with open(a.lss_cluster_config, encoding="utf-8") as f:
            c = json.load(f)
        nodes = c.get("nodes") or []
        insts = nodes[0].get("instances") or [] if len(nodes) == 1 else []
        inst = insts[0] if insts else {}
        bad = []
        if len(nodes) != 1 or len(insts) != a.dp:
            bad.append(f"not one node with {a.dp} instance(s)")
        if any(i.get("num_npus") != a.tp or i.get("tp_size") != a.tp for i in insts):
            bad.append(f"num_npus/tp_size are not {a.tp}")
        if any(i.get("pd_type") or (i.get("pp_size") or 1) != 1 for i in insts):
            bad.append("PD or PP instance")
        if a.dp == 1 and inst.get("dp_group"):
            bad.append("DP instance")
        if a.dp > 1 and (len({i.get("dp_group") for i in insts}) != 1 or not inst.get("dp_group")
                         or any(i.get("ep_size") != a.dp * a.tp for i in insts)
                         or any(i.get("npu_mem") != inst.get("npu_mem") for i in insts)):
            bad.append(f"not one DP group of {a.dp} instances with ep_size {a.dp * a.tp} and equal npu_mem")
        if "collective_links" in c or "cxl_mem" in c:
            bad.append("collective_links / cxl_mem")
        for k in ("link_bw", "link_latency"):
            if not isinstance(c.get(k), (int, float)):
                bad.append(f"{k} missing or not a number (the fork would take it from hardware.yaml)")
        if bad:
            raise ValueError(f"--lss-cluster-config {a.lss_cluster_config}: {'; '.join(bad)}: "
                             "the closed-form pricer does not cover it (use --cost llmservingsim)")
        cpu = nodes[0].get("cpu_mem") or {}
        fromfile = {"link_bw": c["link_bw"], "link_latency_ns": c["link_latency"],
                    "npu_mem_bw": (inst.get("npu_mem") or {}).get("mem_bw"),
                    "cpu_mem_bw": cpu.get("mem_bw"), "cpu_mem_latency_ns": cpu.get("mem_latency")}
        names = {"link_bw": "--tp-link-bw", "link_latency_ns": "--tp-link-latency-ns", "npu_mem_bw": "--npu-mem-bw",
                 "cpu_mem_bw": "--cpu-mem-bw", "cpu_mem_latency_ns": "--cpu-mem-latency-ns"}
        for k, v in fromfile.items():
            if v is None:
                continue
            if flags[k] is not None and float(flags[k]) != float(v):
                raise ValueError(f"{names[k]} {flags[k]} contradicts {a.lss_cluster_config} ({v})")
            flags[k] = v
    defaults = {"link_bw": 16.0, "link_latency_ns": 20_000, "cpu_mem_bw": 256.0, "cpu_mem_latency_ns": 0}
    return {k: defaults.get(k) if v is None else v for k, v in flags.items()}


def _offload_link(a, cpu_bw, cpu_lat):
    """GPU <-> CPU KV transfer cost: --kv-offload-* flags, else the CPU memory's
    (--cpu-mem-* flags, else the cluster config's cpu_mem, else the fork's
    defaults), the numbers LLMServingSim prices its KV loads with."""
    from augur.sim.offload import OffloadLink
    if a.lss_cluster_config and (cpu_bw is None or cpu_lat is None):
        with open(a.lss_cluster_config, encoding="utf-8") as f:
            cpu = ((json.load(f).get("nodes") or [{}])[0]).get("cpu_mem") or {}
        cpu_bw = cpu.get("mem_bw") if cpu_bw is None else cpu_bw
        cpu_lat = cpu.get("mem_latency") if cpu_lat is None else cpu_lat
    bw = a.kv_offload_gbps if a.kv_offload_gbps is not None else (cpu_bw if cpu_bw is not None else 256.0)
    lat = a.kv_offload_latency_ns if a.kv_offload_latency_ns is not None else (cpu_lat or 0)
    return OffloadLink(gbps=float(bw), latency_ns=int(lat))


def _offload_tiers(a) -> tuple:
    """--kv-offload-tier values as TierSpecs, in order. Raises ValueError with
    the reason on a malformed or misplaced tier. Called by: main."""
    shared = a.kv_tier_shared_by != 1
    if a.kv_tier_shared_by < 1 or (a.kv_tier_pool_gbps is not None and a.kv_tier_pool_gbps <= 0):
        raise ValueError("--kv-tier-shared-by and --kv-tier-pool-gbps must be positive")
    if (shared and not a.kv_offload_tier) or (a.kv_tier_pool_gbps is not None and not shared):
        raise ValueError("--kv-tier-shared-by needs --kv-offload-tier, and --kv-tier-pool-gbps needs --kv-tier-shared-by")
    if shared and (a.contention == "on" or a.replay_durations or a.dp > 1):
        raise ValueError("--kv-tier-shared-by does not support --contention on (give --kv-tier-pool-gbps), "
                         "--replay-durations or --dp yet")
    if not a.kv_offload_tier:
        return ()
    if not a.kv_offload_gib:
        raise ValueError("--kv-offload-tier needs --kv-offload-gib (the CPU tier every secondary tier sits behind)")
    from augur.sim.tiers import TierSpec
    tiers = tuple(dataclasses.replace(TierSpec.parse(t), shared_by=a.kv_tier_shared_by, pool_gbps=a.kv_tier_pool_gbps)
                  for t in a.kv_offload_tier)
    names = [t.name for t in tiers]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"--kv-offload-tier: {', '.join(twice)} named twice")
    return tiers


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="augur")
    p.add_argument("--fork", default=default_fork(),
                   help="LLMServingSim fork checkout (model configs, profiles); "
                        "not needed for the models and GPUs augur ships profiles for")
    p.add_argument("--model", required=True, help="e.g. meta-llama/Llama-3.1-8B")
    p.add_argument("--model-config", default=None,
                   help="the model's HF config.json (default: the --cost tables profile's, else the fork's "
                        "configs/model/<model>.json, else the config of a profile shipped with augur)")
    p.add_argument("--workload", required=True, help="JSONL in the fork's format (flat and/or agentic)")
    p.add_argument("--num-entries", type=int, default=None, help="first N requests/sessions only")
    p.add_argument("--replicate-sessions", type=int, default=1, metavar="K",
                   help="a session workload K times over, for a larger cluster: copy k of session S is S-r<k>, "
                        "arriving up to --replicate-jitter-s after S; copies share no prefix (workload.py)")
    p.add_argument("--replicate-jitter-s", type=float, default=5.0)
    p.add_argument("--group-prefix-tokens", type=int, default=0, metavar="N",
                   help="put a shared system prompt of N tokens before every prompt, one per group of sessions "
                        "(--prefix-groups); copies of --replicate-sessions then share it too")
    p.add_argument("--prefix-groups", type=int, default=1, metavar="G",
                   help="how many different shared prompts; a session's is drawn from its name")
    p.add_argument("--workers", type=int, default=1,
                   help="run the engines in this many worker processes (same output as 1; needs the engines to be "
                        "independent: no --dp, prefill/decode engines, --contention on or replay)")
    p.add_argument("--engines", type=int, default=1, help="colocated engines (ignored with --prefill-engines)")
    p.add_argument("--engine-group", action="append", default=None, metavar='"COUNT [FLAG ...]"',
                   help="COUNT engines with their own flags on top of the run's, e.g. --engine-group '4 --hardware H100' "
                        "--engine-group '8 --hardware RTX4060Ti --max-num-seqs 64'. Repeat for a mixed cluster; the counts "
                        "replace --engines, or with prefill/decode fill the prefill engines first, then the decode ones. "
                        "A group on another --hardware does not take over the run's memory and profile flags")
    p.add_argument("--prefill-engines", type=int, default=0, help="PD: prefill engines (NIXL kv_producer)")
    p.add_argument("--decode-engines", type=int, default=0, help="PD: decode engines (NIXL kv_consumer)")
    p.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=True,
                   help="vLLM async scheduling, on by default as in vLLM 0.33: schedule step k+1 while step k runs")
    p.add_argument("--num-speculative-tokens", type=int, default=0,
                   help="speculative decoding: draft tokens per step")
    p.add_argument("--speculative-method", choices=["ngram", "eagle", "eagle3", "mtp"], default="ngram",
                   help="drafter: ngram (prompt lookup, no draft cost), eagle / eagle3 (a head derived from the "
                        "target's config, priced as one target layer per pass), mtp (the target's own MTP layers; "
                        "models that define them)")
    p.add_argument("--spec-us-per-draft-token", type=float, default=56.0,
                   help="speculative decoding: extra step time per draft token verified, on top of the profile: vLLM "
                        "computes and samples logits for each of them (rejection sampling, draft bookkeeping). 56 us "
                        "on an RTX 4060 Ti (vLLM 0.33; 33 real ngram runs at depths 1 to 5; 54-58 us with any one "
                        "workload left out; docs/accuracy.md section 3), after attention is priced at the multi-token "
                        "query length (needs a profile made with --attention-decode-q-lens, else attention is priced "
                        "as a one-token decode). Ignored with --replay-durations")
    p.add_argument("--spec-accept-rate", type=float, default=0.7,
                   help="probability each draft token is accepted. Used only for calls that have no recorded output "
                        "ids (--no-recorded-outputs, or a trace/--replay-tokens that lacks them) and for EAGLE/MTP: "
                        "with ngram, a call whose outputs are all recorded drafts with the model runner's own ngram "
                        "drafter (V2: NgramGPUSpeculator) over its real context and accepts the drafts that equal "
                        "the next recorded ids, as a GPU would")
    p.add_argument("--spec-rate-only", action="store_true",
                   help="ngram: accept drafts at --spec-accept-rate even for calls with recorded output ids "
                        "(the drafter then proposes the recorded next ids)")
    p.add_argument("--dp", type=int, default=1, help="DP ranks in one lockstep group (vLLM data_parallel_size)")
    p.add_argument("--enable-expert-parallel", action="store_true", help="MoE experts split across DP x TP ranks")
    p.add_argument("--pd-link-bw", type=float, default=16.0, help="PD KV pull bandwidth, GB/s")
    p.add_argument("--pd-link-latency-ns", type=int, default=20_000)
    p.add_argument("--pd-contention", choices=["none", "decode"], default="none",
                   help="decode: concurrent KV pulls into a decode engine share its link bandwidth")
    p.add_argument("--router", default="least-loaded", choices=[*ROUTERS, "sharing-aware"],
                   help="engine for each call (and, with PD, the decode engine): least-loaded (fewest requests in "
                        "the engine, as LLMServingSim) and round-robin, or a vLLM Router policy: random, "
                        "power-of-two, cache-aware (the vLLM Router's default), consistent-hash, rendezvous-hash, "
                        "sticky-least-loaded, kv-aware (routes by the KV blocks each engine holds, from its KV events) (augur/sim/router.py); or "
                        "sharing-aware, augur's own (augur/sim/share_router.py)")
    p.add_argument("--router-seed", type=int, default=0, help="random, power-of-two; cache-aware, kv-aware: equally good engines are drawn at random")
    p.add_argument("--router-cache-threshold", type=float, default=0.3,
                   help="cache-aware: share of the prompt an engine must already hold to be preferred "
                        "(vLLM Router --cache-threshold)")
    p.add_argument("--router-balance-abs-threshold", type=int, default=64,
                   help="cache-aware: in-flight counts are imbalanced (prefix ignored) when max - min exceeds "
                        "this and max exceeds min times --router-balance-rel-threshold")
    p.add_argument("--router-balance-rel-threshold", type=float, default=1.5)
    p.add_argument("--router-eviction-interval-s", type=float, default=120.0,
                   help="cache-aware: how often each engine's prefix tree is cut back to --router-max-tree-size")
    p.add_argument("--router-max-tree-size", type=int, default=1 << 25,
                   help="cache-aware: characters each engine's prefix tree keeps (the router counts 8 per token)")
    p.add_argument("--router-decode-term", choices=["shared", "unshared", "off"], default="shared",
                   help="sharing-aware: count KV that several calls read once in a step's time, or for each of them "
                        "(unshared: plain load balancing), or leave the step's time out")
    p.add_argument("--router-session-expiry-s", type=float, default=7200.0,
                   help="sticky-least-loaded: a session idle this long gets an engine afresh "
                        "(VLLM_ROUTER_SLL_SESSION_EXPIRATION_IN_S)")
    p.add_argument("--router-session-ids", action=argparse.BooleanOptionalAction, default=True,
                   help="consistent-hash, rendezvous-hash, sticky-least-loaded: clients send each call's session "
                        "id (x-session-id); without, those policies key a call on its prompt")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--tp-link-bw", type=float, default=None,
                   help="--cost tables at TP>1: GPU-to-GPU link bandwidth for the collectives, GB/s (default 16; "
                        "with --lss-cluster-config: the file's link_bw)")
    p.add_argument("--tp-link-latency-ns", type=int, default=None,
                   help="--cost tables at TP>1: link latency per hop (default 20000; or the file's link_latency)")
    p.add_argument("--npu-mem-bw", type=float, default=None,
                   help="--cost tables at TP>1: GPU memory bandwidth, GB/s (default: the profile's, if the fork "
                        "defines one for the hardware, else augur's for it (H100: 3350, SXM); or the file's "
                        "npu_mem.mem_bw)")
    p.add_argument("--hbm-gb", type=float, default=None,
                   help="simulated GPU memory in GiB as torch reports it (default: augur's for --hardware: "
                        + ", ".join(f"{h} {f.mem_gib}" for h, f in GPU_FACTS.items()) + ")")
    p.add_argument("--mem-util", type=float, default=0.9, help="vLLM's --gpu-memory-utilization")
    p.add_argument("--kv-reserve-gib", type=float, default=None,
                   help="memory vLLM keeps besides weights (non-torch + peak activation, which holds the CUDA-graph "
                        "estimate; 0.65-0.97 GiB for Qwen3-1.7B on an RTX 4060 Ti). KV = hbm*mem_util - weights - this "
                        "(default: the profile's measured numbers, else an estimate from the model shape)")
    p.add_argument("--kv-cache-gb", type=float, default=None, help="override the KV-cache size per GPU")
    p.add_argument("--num-gpu-blocks", type=int, default=None,
                   help="exact KV-cache block count (vLLM num_gpu_blocks_override), e.g. from a real run's log")
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--max-num-batched-tokens", type=int, default=None,
                   help="default: what `vllm serve` picks for the simulated GPU (--hbm-gb, --hardware)")
    p.add_argument("--max-num-seqs", type=int, default=None,
                   help="default: what `vllm serve` picks for the simulated GPU (--hbm-gb, --hardware)")
    p.add_argument("--block-size", type=int, default=None,
                   help="tokens per KV block (default: the installed vLLM's own, 16 in 0.33, 64 since 0.34)")
    p.add_argument("--scheduler-cls", default=None, metavar="DOTTED.PATH",
                   help="a vLLM scheduler class (a Scheduler subclass, or AsyncScheduler with --async-scheduling) to "
                        "decide every step; --step-log-vllm still logs (the class is wrapped)")
    p.add_argument("--scheduling-policy", choices=("fcfs", "priority"), default="fcfs",
                   help="vLLM's scheduling policy; priority orders requests by the workload's per-request "
                        "\"priority\" (lower first, default 0)")
    p.add_argument("--kv-cache-dtype", choices=("auto", "fp8", "fp8_e4m3", "fp8_e5m2"), default="auto",
                   help="vLLM's KV cache dtype: fp8 halves a block's bytes, so the same memory holds twice the blocks "
                        "(step prices stay bf16)")
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument("--no-shared-kv", action="store_true",
                   help="--cost tables: price decode attention as if no two requests shared a KV block, ignoring the "
                        "profile's shared-KV model (what a simulator without vLLM's block ids prices; "
                        "scripts/baselines/run.sh uses it for augur's control run)")
    p.add_argument("--no-chunked-prefill", action="store_true")
    p.add_argument("--frontend-latency-ms", type=float, default=1.5,
                   help="API-server time before the engine sees a request (HTTP, hand-off), independent of prompt "
                        "length; counted in TTFT and latency. Plus --frontend-us-per-token per prompt token. "
                        "Defaults measured with vLLM 0.33 on an i7-12700 with token-id prompts of 256 to 20,000 tokens "
                        "(scripts/frontend_tokens.py; `augur bench` sends text and uses 2.8 ms); the further wait for the engine's next loop iteration is "
                        "simulated, not part of this. Ignored with --replay-durations and --replay-arrivals")
    p.add_argument("--frontend-us-per-token", type=float, default=0.23,
                   help="API-server time per prompt token (request parsing), added to "
                        "--frontend-latency-ms; calls still reach the engine in the order they were sent: 0.23 us fits token-id "
                        "prompts (intake 1.5 ms at 256 tokens, 6.1 at 20,000, median); text also needs tokenizing, 1.8 us in all (`augur bench`). Ignored with --replay-durations "
                        "and --replay-arrivals")
    p.add_argument("--delivery-latency-ms", type=float, default=2.0,
                   help="the client receives each token this long after the engine emits it (output "
                        "processing, detokenization, streaming, client parse): token times, TTFT, end time "
                        "and latency grow by this, inter-token latencies do not, and a session's next call "
                        "is released this much later. Engine behaviour is unchanged. Measured with vLLM 0.33 on "
                        "an i7-12700: 1 ms with one request in the step, 2 ms with 8 to 23, 6 ms from 48 (the "
                        "default, 2, is for light load, where TTFT is short enough to show it). Ignored with --replay-durations and --replay-arrivals")
    p.add_argument("--step-cpu-us", type=float, default=1300.0,
                   help="vLLM's per-step CPU time, which GPU profiles do not hold (sync: added to the step; "
                        "async: delays the launch, hidden behind the previous batch). Default: the constant that "
                        "fits 15 real sync runs best (RTX 4060 Ti, Qwen3-1.7B, vLLM 0.33, i7-12700; 0.7 to 2.2 ms "
                        "from run to run, with no dependence on the batch that holds up on held-out runs); "
                        "0 for GPU time only. Ignored with --replay-durations")
    p.add_argument("--step-time-scale", type=float, default=1.0,
                   help="multiply every GPU step time from the cost model by this (sensitivity runs: 0.99, 1.01); "
                        "not the CPU term, KV transfers or front-end latency. Ignored with --replay-durations")
    p.add_argument("--step-class-scales", default=None, metavar="JSON|CLASS=X,...",
                   help="multiply the GPU step time of each step class (decode, prefill, mixed) by its own factor, on top of "
                        "--step-time-scale: a JSON file from `python -m augur.verify.calibrate` or text like "
                        "decode=0.99,mixed=1.03. Ignored with --replay-durations")
    p.add_argument("--step-cpu-per-request-us", type=float, default=0.0,
                   help="vLLM's per-step CPU time per scheduled request")
    p.add_argument("--structured-outputs", action="store_true",
                   help="serve the workload's structured-output constraints (a call's `structured_outputs`: json, "
                        "regex, choice, grammar) through vLLM's own xgrammar path: requests wait for their grammar "
                        "to compile, each step builds the grammar bitmasks, and a call ends at its grammar's stop "
                        "token or its output_toks. With speculation, only ngram drafting")
    p.add_argument("--tokenizer", default=None,
                   help="with --structured-outputs: the tokenizer (and generation config) xgrammar compiles against, "
                        "a local directory or a model in the local Hugging Face cache (default: --model)")
    p.add_argument("--grammar-compile-ms", type=float, default=GRAMMAR_COMPILE_MS,
                   help="with --structured-outputs: time to compile a grammar the first time (a request waits that "
                        "long, off the engine's step loop); with --replay-durations the log says when it was ready")
    p.add_argument("--grammar-cache-hit-ms", type=float, default=GRAMMAR_HIT_MS,
                   help="with --structured-outputs: the same for a grammar xgrammar's compiler has cached")
    p.add_argument("--grammar-init-ms", type=float, default=GRAMMAR_INIT_MS,
                   help="with --structured-outputs: extra time for the engine's first grammar (builds the "
                        "tokenizer tables; a server pays it once, at its first structured request)")
    p.add_argument("--grammar-step-us", type=float, default=GRAMMAR_STEP_US,
                   help="with --structured-outputs: per-step CPU time for each request sampling under a grammar "
                        "(bitmask fill and FSM advance), on the engine's step like --step-cpu-us")
    p.add_argument("--growing-sessions", action="store_true",
                   help="a session's prompts without recorded token ids are longer and longer starts of one text, as an "
                        "agent's turns are, so prefix caching finds the earlier turns (needs --filler-vocab)")
    p.add_argument("--filler-vocab", type=int, default=None,
                   help="fill unrecorded prompt tokens with in-vocabulary ids below this (match augur.verify.client runs)")
    p.add_argument("--no-recorded-outputs", action="store_true",
                   help="emit unique output ids instead of the trace's recorded outputs (as a real model does)")
    p.add_argument("--replay-tokens", default=None, metavar="TOKENS_JSONL",
                   help="emit the output ids a real run generated (augur.verify.client --tokens-out) instead of the "
                        "trace's or unique ones, so that identical generations hit the prefix cache as they did")
    p.add_argument("--step-log-vllm", default=None,
                   help="write vLLM-scheduler step events (augur.verify.hooks format) to <path>.<pid>.jsonl; "
                        "with several engines, one log each: <path>.e<engine id>.<pid>.jsonl")
    p.add_argument("--contention", choices=["off", "on"], default="off",
                   help="on: every KV transfer (offload stores and loads, tier writes and reads, PD pulls) is a flow "
                        "through shared resources (PCIe links, root complex, host memory, tiers, NICs) and concurrent "
                        "flows share bandwidth max-min fairly (augur/sim/fabric.py). off: each transfer has its link "
                        "to itself, as before")
    p.add_argument("--fabric", default=None, metavar="FILE",
                   help="--contention on: JSON topology overrides (see augur.sim.fabric.Topology.from_file)")
    p.add_argument("--gpus-per-host", type=int, default=8, help="--contention on: GPUs sharing a host's PCIe root and memory")
    p.add_argument("--host-mem-gbps", type=float, default=None,
                   help="--contention on: host memory bandwidth shared by every transfer on the host (default: --cpu-mem-bw)")
    p.add_argument("--pcie-root-gbps", type=float, default=None,
                   help="--contention on: a host's PCIe root bandwidth shared by every GPU transfer on it (default two GPUs' links, both directions)")
    p.add_argument("--d2h-duplex-penalty", type=float, default=0.15, metavar="P",
                   help="--contention on: a GPU's D2H capacity drops by this fraction while an H2D copy runs on it "
                        "(RTX 4060 Ti measured 0.15; H2D loses about 1%%)")
    p.add_argument("--host-mem-background-gbps", type=float, default=0.0,
                   help="--contention on: host memory bandwidth other work takes (a loaded host); the default "
                        "assumes an idle host")
    p.add_argument("--hbm-interference", type=float, default=None, metavar="K",
                   help="--contention on: a decode-only step runs t * (1 + K * r / HBM bandwidth) where r is what the "
                        "GPU's PCIe flows move when the step starts (default 1.1, fitted on two real vLLM offload runs "
                        "on an RTX 4060 Ti, 288 GB/s: 0.99 async, 1.25 sync; 0: none). Not applied in replays")
    p.add_argument("--hbm-interference-prefill", type=float, default=None, metavar="K",
                   help="--contention on: K for steps with prefill tokens (default 0.1, fitted on the same runs: 0.17 "
                        "async, 0.03 sync; compute-bound steps are hardly slowed; 0 when --hbm-interference is 0)")
    p.add_argument("--hbm-bw-gbps", type=float, default=None,
                   help="GPU memory bandwidth for --hbm-interference (default: --npu-mem-bw, else the fork's for --hardware)")
    p.add_argument("--replay-durations", default=None,
                   help="price step k with the duration recorded in this vLLM step log (see augur.verify.replay). "
                        "With several engines: the --step-log-vllm prefix of the run, or one log per engine, "
                        "comma separated in engine order")
    p.add_argument("--replay-arrivals", default=None,
                   help="requests reach the engine when this vLLM step log says, steps priced by --cost "
                        "(separates arrival timing from step pricing)")
    p.add_argument("--enforce-eager", action="store_true", help="no CUDA graphs, so no step padding")
    p.add_argument("--cost", default="auto", choices=["fixed", "tables", "llmservingsim", "roofline", "auto"],
                   help="step prices. auto (default): tables when augur ships a profile for --hardware, "
                        "--model and --tp (no DP/EP), else llmservingsim. "
                        "tables: a profile shipped with augur (dense models, any TP it ships, one node, no DP/EP; "
                        "no fork needed). At TP>1 a step whose CPU-memory accesses are long next to a ring step "
                        "(see augur/cost/tables.py) is refused. "
                        "llmservingsim: the fork's profiles and ASTRA-Sim (MoE, TP>1, DP). "
                        "roofline: no profile; FLOPs and bytes against the GPU's peak bf16 FLOP/s and memory "
                        "bandwidth (augur/cost/roofline.py), for GPUs and models nobody profiled; never chosen by auto "
                        "(dense and routed-expert MoE with GQA attention, no DP). "
                        "fixed: one constant step time (--fixed-step-ms, --fixed-per-token-us), no profile")
    p.add_argument("--profile-variant", default=None, metavar="NAME",
                   help="--cost llmservingsim: read the fork's profiles from the folder perf/<hardware>/<model>/NAME/ "
                        "(e.g. bf16-tp4proj, a projected TP4 bundle) instead of the one the model's dtype names; "
                        "the fork's --profile-variant. --cost tables/auto read augur's shipped NAME-tp<N> profile "
                        "when there is one (python -m augur.cost.profiles lists them), else --cost auto uses the fork")
    p.add_argument("--profile", default=None, help="profile file for --cost tables (default: the one shipped "
                                                   "for --hardware and --model; python -m augur.cost.profiles lists them)")
    p.add_argument("--roofline-params", default=None, metavar="JSON",
                   help="--cost roofline: efficiency and overhead parameters from `python -m augur.cost.roofline_fit "
                        "fit --out JSON` (default: the ones fitted on all shipped profiles)")
    p.add_argument("--peak-tflops", type=float, default=None,
                   help="--cost roofline: the GPU's peak dense bf16 TFLOP/s (default: augur's for --hardware; "
                        "--npu-mem-bw sets the bandwidth)")
    p.add_argument("--fixed-step-ms", type=float, default=None, help="--cost fixed only: base step time (default 25)")
    p.add_argument("--fixed-per-token-us", type=float, default=None,
                   help="--cost fixed only: added per batched token (default 0)")
    p.add_argument("--hardware", default="RTXPRO6000", help="profile hardware for --cost tables / llmservingsim")
    p.add_argument("--lss-cluster-config", default=None,
                   help="LLMServingSim cluster config for ASTRA-Sim (needed for --cost llmservingsim at --tp > 1). With "
                        "--cost tables at --tp > 1 its link_bw, link_latency, npu_mem.mem_bw and cpu_mem values "
                        "are used (so one file drives either pricer); a contradicting flag is an error")
    p.add_argument("--cpu-mem-bw", type=float, default=None, help="GB/s, the fork's cpu_mem.mem_bw (default 256)")
    p.add_argument("--cpu-mem-latency-ns", type=int, default=None, help="default 0")
    p.add_argument("--kv-offload-gib", type=float, default=None,
                   help="KV offload to CPU memory, GiB per engine: vLLM's --kv-offloading-size (native "
                        "OffloadingConnector; its scheduler half runs unmodified, augur/sim/offload.py stands in "
                        "for its GPU worker)")
    p.add_argument("--kv-offload-extra-config", type=json.loads, default=None, metavar="JSON",
                   help="the OffloadingConnector's kv_connector_extra_config, as `vllm serve --kv-transfer-config "
                        "{\"kv_connector_extra_config\": JSON}` takes it: e.g. {\"eviction_policy\": \"ToolWaitPolicy\", "
                        "\"cache_policy_module_path\": \"examples.kv_offload_policies\"} loads an out-of-tree CPU-tier "
                        "eviction policy, the same file a real vLLM 0.33 loads")
    p.add_argument("--kv-offload-gbps", type=float, default=None,
                   help="GPU <-> CPU KV transfer bandwidth, GB/s each way (default: the CPU memory's, "
                        "--cpu-mem-bw or the cluster config's cpu_mem.mem_bw, as LLMServingSim prices its KV "
                        "loads; a PCIe link is usually far slower, so set it for real hardware)")
    p.add_argument("--kv-offload-latency-ns", type=int, default=None,
                   help="per GPU <-> CPU transfer (default: --cpu-mem-latency-ns or the cluster config's "
                        "cpu_mem.mem_latency)")
    p.add_argument("--kv-offload-tier", action="append", default=None, metavar="NAME:GIB[:GBPS[:LATENCY_NS]]",
                   help="a secondary KV tier behind the CPU one (e.g. CXL memory: cxl:64 or cxl:64:60:250), as vLLM's "
                        "offload tiering runs it: stores cascade to it, hits in it are promoted to the CPU "
                        "tier, then loaded to the GPU. Capacity in GiB, bandwidth in GB/s each way, latency per "
                        "transfer. 'cxl:64' alone takes 60 GB/s and 250 ns from LLMServingSim's cxl_mem. "
                        "Repeat for more tiers (in order); needs --kv-offload-gib")
    p.add_argument("--kv-tier-shared-by", type=int, default=1, metavar="N",
                   help="N engines (0..N-1, N..2N-1, ...) share each --kv-offload-tier as one pool, as hosts on a CXL switch: "
                        "what one stored, the others find. The tier's size is then the pool's, its bandwidth and latency "
                        "each engine's own link")
    p.add_argument("--kv-tier-pool-gbps", type=float, default=None, metavar="GBPS",
                   help="what a shared pool moves each way for all its engines together (default: no limit but their links)")
    p.add_argument("--lmcache-gib", type=float, default=None,
                   help="run LMCache's own vLLM connector and cache manager (pip install 'augur[lmcache]') with a CPU cache "
                        "of this many GiB per LMCache server, as `lmcache server --l1-size-gb`. KV moves at "
                        "--kv-offload-gbps / --kv-offload-latency-ns. Instead of --kv-offload-gib")
    p.add_argument("--lmcache-chunk-size", type=int, default=256, help="tokens per LMCache chunk (its --chunk-size)")
    p.add_argument("--lmcache-eviction", choices=["LRU", "ARC"], default="LRU", help="its --eviction-policy")
    p.add_argument("--lmcache-engines-per-server", type=int, default=1, metavar="N",
                   help="N engines in a row (one host's) share an LMCache server, so one can load what another stored")
    p.add_argument("--lmcache-rpc-us", type=float, default=200.0,
                   help="one request to the LMCache server and its answer; a lookup takes two (default: the mean of 2,000 "
                        "calls to a real, idle LMCache 0.5.9 server over gRPC on an i7-12700)")
    p.add_argument("--lmcache-extra-config", type=json.loads, default=None, metavar="JSON",
                   help='more kv_connector_extra_config entries, e.g. \'{"lmcache.mp.save_decode_cache": true}\'')
    p.add_argument("--max-concurrency", type=int, default=None,
                   help="the client has at most this many calls sent and unanswered; the others wait for a slot, first "
                        "come first served, and their times count from when they are sent (as in vllm bench serve)")
    p.add_argument("--request-timeout-s", type=float, default=None,
                   help="the client gives up on a call this long after sending it, and vLLM aborts it; a session ends "
                        "there. A call's own cancel_after_ns in the workload counts too, whichever comes first")
    p.add_argument("--output", default=None, help="request CSV (fork format)")
    p.add_argument("--step-log", default=None, help="per-step CSV: start, duration, batch shape")
    p.add_argument("--lss-loop-compat", action="store_true",
                   help="comparison only: reproduce LLMServingSim's main-loop timing artifacts "
                        "(1 ms idle quantum, TP>1 same-instant admission); not vLLM behaviour")
    p.add_argument("--quiet", action="store_true")
    return p


def _has_dp_tables(profile, dp: int) -> bool:
    """The profile file carries DP round tables for ``dp`` ranks (moe.dp). Called by: _pick_cost, main."""
    import gzip
    with gzip.open(profile, "rt", encoding="utf-8") as f:
        return str(dp) in ((json.load(f).get("moe") or {}).get("dp") or {})


def _pick_cost(a, cpu_flags) -> str | None:
    """--cost auto: the shipped tables when augur has a profile for --hardware, --model and --tp (no DP/EP and a TP
    config the closed form covers), else the fork, whose profile must exist. Sets ``a.cost``; returns the tables'
    profile (None for the fork). Raises FileNotFoundError. Called by: main."""
    auto = a.cost == "auto"
    profile = None
    if a.cost == "roofline":
        return None
    if a.cost in ("tables", "auto"):
        from augur.cost.tables import bundled_profile
        # one engine per profile, or a DP + EP group of TP1 ranks when the profile has its round tables
        plain = (a.dp == 1 and not a.enable_expert_parallel) or (a.dp > 1 and a.enable_expert_parallel and a.tp == 1)
        variant = a.profile_variant or "bf16"
        if a.cost == "tables" or a.profile:
            profile = a.profile or bundled_profile(a.hardware, a.model, a.tp, variant)
        elif plain:
            try:
                profile = bundled_profile(a.hardware, a.model, a.tp, variant)
                if a.dp > 1 and not _has_dp_tables(profile, a.dp):
                    raise FileNotFoundError(profile)
                if a.tp > 1 or a.dp > 1:
                    _tp_params(a, *cpu_flags)  # a config the closed form does not cover: use the fork
            except FileNotFoundError:
                pass
            except ValueError:
                profile = None
        a.cost = "tables" if profile else "llmservingsim"
    if a.cost == "llmservingsim" and not a.replay_durations:
        from augur.cost.profiles import check, shipped
        try:
            check(a.fork, a.hardware, a.model, a.tp, a.profile_variant)
        except FileNotFoundError:
            if not auto:
                raise
            have = "\n".join(f"  {h} {m} {d} tp{t}" for h, m, d, t in shipped())
            raise FileNotFoundError(
                f"no step-time profile for {a.model} on {a.hardware} (tp={a.tp}, dp={a.dp}). "
                f"Profiles shipped with augur (--cost tables, DP=1 and no expert parallelism):\n{have}\n"
                "For another model or GPU, point augur at an LLMServingSim fork that has the profile "
                "(--fork DIR or AUGUR_FORK=DIR; python -m augur.cost.profiles --fork DIR lists them), "
                "or use --cost fixed (a constant step time, no profile).") from None
    return profile


def _kv_reserve_bytes(a, mdir, profile) -> int:
    """What vLLM keeps from the KV cache besides the weights: --kv-reserve-gib, else the memory numbers measured with
    the profile (python -m augur.profile), else an estimate from the model shape (warned once unless the KV size is
    moot because of --num-gpu-blocks); either of the last two plus the speculative logits' share when the run
    speculates (the profiles are measured without it). Called by: main."""
    if a.kv_reserve_gib is not None:
        return int(a.kv_reserve_gib * 2**30)
    from augur.sim.engine import default_batch_limits
    from augur.sim.models import estimate_reserve_bytes, spec_reserve_bytes
    tokens, seqs = default_batch_limits(a.hardware, a.hbm_gb)
    tokens, seqs = a.max_num_batched_tokens or tokens, a.max_num_seqs or seqs
    config = os.path.join(mdir, "config.json")
    spec = spec_reserve_bytes(config, seqs, a.num_speculative_tokens or 0)
    mem = profile_vllm_memory(profile) if profile else None
    if mem and "peak_activation_gib" in mem:
        if mem.get("max_num_batched_tokens", tokens) != tokens and not a.num_gpu_blocks:
            print(f"augur: the profile's vLLM memory was measured with --max-num-batched-tokens "
                  f"{mem['max_num_batched_tokens']}, this run uses {tokens}: the reserve is not rescaled", file=sys.stderr)
        return int(measured_reserve_gib(mem) * 2**30) + spec
    reserve = estimate_reserve_bytes(config, tokens, seqs, a.tp) + spec
    if not a.num_gpu_blocks:
        print(f"augur: no measured vLLM memory for this profile: the reserve is estimated at {reserve / 2**30:.2f} GiB "
              "(--kv-reserve-gib sets it; python -m augur.profile --stages memory measures it)", file=sys.stderr)
    return reserve


class _Refused(Exception):
    """A configuration augur cannot run; the message is the reason. main prints it and exits with code 2."""


@dataclasses.dataclass
class _Setup:
    """What engines of one kind are built from: all of them, or one --engine-group."""

    a: argparse.Namespace  # the run's flags, with the group's own on top
    spec: object
    cost: object
    replay_costs: list | None = None
    replay_logs: list | None = None
    flags: str = ""  # the group's own flags, as given


def _cost_model(a, mdir, profile, cpu_flags):
    """The step pricer --cost names. Raises _Refused. Called by: _setup."""
    from augur.cost import FixedCost
    if a.cost == "fixed":
        step_ms = 25.0 if a.fixed_step_ms is None else a.fixed_step_ms
        return FixedCost(base_ns=int(step_ms * 1e6), per_token_ns=int((a.fixed_per_token_us or 0.0) * 1e3))
    elif a.cost == "tables":
        from augur.cost.tables import TableCost
        if (a.dp != 1 or a.enable_expert_parallel) and not (a.dp > 1 and a.enable_expert_parallel and a.tp == 1
                                                            and _has_dp_tables(profile, a.dp)):
            raise _Refused(f"--cost tables prices DP only with expert parallelism over TP1 ranks and a profile with "
                  f"DP{a.dp} round tables ({profile} has none; use --cost llmservingsim)")
        try:
            kw = _tp_params(a, *cpu_flags) if a.tp > 1 or a.dp > 1 else dict(cpu_mem_bw=a.cpu_mem_bw,
                                                                               cpu_mem_latency_ns=a.cpu_mem_latency_ns)
            cost = TableCost(profile, **kw, shared_kv=not a.no_shared_kv, lss_lookup=a.lss_loop_compat)
            if cost.tp != a.tp:
                raise ValueError(f"profile {profile} is tp={cost.tp}, --tp is {a.tp}")
            return cost
        except (NotImplementedError, ValueError) as e:
            hint = "" if "--cost llmservingsim" in str(e) else " (use --cost llmservingsim)"
            raise _Refused(f"{e}{hint}")
    elif a.cost == "roofline":
        from augur.cost.roofline import DEFAULT_PARAMS, RooflineCost, RooflineParams
        if a.dp != 1 or a.enable_expert_parallel:
            raise _Refused("--cost roofline prices one engine per replica: no --dp or expert parallelism")
        try:
            params = DEFAULT_PARAMS
            if a.roofline_params:
                with open(a.roofline_params, encoding="utf-8") as f:
                    params = RooflineParams.from_json(json.load(f))
            kw = _tp_params(a, *cpu_flags) if a.tp > 1 else dict(cpu_mem_bw=a.cpu_mem_bw, npu_mem_bw=a.npu_mem_bw,
                                                                  cpu_mem_latency_ns=a.cpu_mem_latency_ns)
            return RooflineCost(os.path.join(mdir, "config.json"), a.hardware, a.tp, params, a.peak_tflops, **kw)
        except (NotImplementedError, ValueError, OSError) as e:
            raise _Refused(f"{e}")
    else:
        from augur.cost.llmservingsim import LLMServingSimCost
        return LLMServingSimCost(fork_root=a.fork, hardware=a.hardware, model=a.model, tp=a.tp,
                                 max_num_batched_tokens=a.max_num_batched_tokens or 2048,
                                 cpu_mem_bw_gbps=a.cpu_mem_bw, cpu_mem_latency_ns=a.cpu_mem_latency_ns,
                                 cluster_config=a.lss_cluster_config, dp=a.dp, profile_variant=a.profile_variant,
                                 ep=a.dp * a.tp if a.enable_expert_parallel else 1)


def _setup(a, cpu_flags, flags: str = "") -> _Setup:
    """The engine configuration and pricer that flags ``a`` ask for. Raises _Refused. Called by: main."""
    from augur.sim.engine import EngineSpec
    from augur.sim.models import estimate_weight_bytes, model_dir

    cache_root = os.path.expanduser("~/.cache/augur/models")
    try:
        profile = _pick_cost(a, cpu_flags)
        mdir = model_dir(a.fork, a.model, cache_root, a.model_config, profile)
    except FileNotFoundError as e:
        raise _Refused(f"{e}")
    try:
        a.kv_offload_tiers = _offload_tiers(a)
    except ValueError as e:
        raise _Refused(f"{e}")
    if a.hbm_gb is None:
        if a.hardware not in GPU_FACTS:
            raise _Refused(f"no GPU memory size known for --hardware {a.hardware} (known: {', '.join(GPU_FACTS)}): "
                  "give --hbm-gb")
        a.hbm_gb = GPU_FACTS[a.hardware].mem_gib
    try:
        scheduler_cls = _scheduler_cls(a)
    except ValueError as e:
        raise _Refused(f"{e}")
    if a.kv_cache_dtype != "auto":
        print(f"augur: --kv-cache-dtype {a.kv_cache_dtype}: the KV cache takes fp8 bytes, but attention is priced as "
              "bf16 (the profiles were measured with a bf16 cache)", file=sys.stderr)
    if a.kv_cache_gb is not None:
        kv_bytes = int(a.kv_cache_gb * 2**30)
    else:
        ep = a.dp * a.tp if a.enable_expert_parallel else 1
        weights = estimate_weight_bytes(os.path.join(mdir, "config.json"), tp=a.tp, ep=ep)
        if a.num_speculative_tokens and a.speculative_method != "ngram":
            from augur.sim.draft import draft_weight_bytes
            weights += draft_weight_bytes(os.path.join(mdir, "config.json"), a.speculative_method, tp=a.tp)
        reserve = _kv_reserve_bytes(a, mdir, profile)
        kv_bytes = int(a.hbm_gb * 2**30 * a.mem_util) - weights - reserve
        if kv_bytes <= 0:
            raise _Refused(f"model weights ({weights / 2**30:.1f} GiB/GPU) and vLLM's reserve ({reserve / 2**30:.2f} GiB) "
                  f"do not fit in {a.hbm_gb} GiB x {a.mem_util}")

    replay_costs = replay_logs = None
    if a.replay_durations:
        from augur.verify.replay import ReplayCost, resolve_logs
        try:
            replay_logs = resolve_logs(a.replay_durations, a.num_engines)
        except ValueError as e:
            raise _Refused(f"{e}")
        replay_costs = ReplayCost.from_logs(replay_logs)
        if a.lmcache_gib is not None and any(c.durations and c.lookups is None for c in replay_costs):
            raise _Refused("--replay-durations with --lmcache-gib needs a log with LMCache's answers (\"look\"), which step logs "
                           "have since 2026-12-29")
        cost = replay_costs[0]
    else:
        cost = _cost_model(a, mdir, profile, cpu_flags)

    speculative = None
    if a.num_speculative_tokens:
        from augur.sim.draft import speculative_config
        try:
            speculative = speculative_config(a.speculative_method, a.num_speculative_tokens, mdir, cache_root)
        except ValueError as e:
            raise _Refused(f"{e}")
        if a.dp > 1:
            raise _Refused("speculative decoding is not priced with --dp yet")
    lmcache = None
    if a.lmcache_gib is not None:
        try:
            from augur.sim.lmcache import LMCacheSpec, connector_config
            lmcache = LMCacheSpec(size_bytes=int(a.lmcache_gib * 2**30), chunk_size=a.lmcache_chunk_size,
                                  eviction=a.lmcache_eviction, rpc_ns=int(a.lmcache_rpc_us * 1e3),
                                  extra=tuple((a.lmcache_extra_config or {}).items()))
            connector_config(lmcache)
        except (ImportError, ValueError) as e:
            raise _Refused(f"{e}")
    spec = EngineSpec(model_dir=mdir, model_name=a.model, kv_cache_bytes=kv_bytes,
                      max_model_len=a.max_model_len, max_num_batched_tokens=a.max_num_batched_tokens,
                      max_num_seqs=a.max_num_seqs, block_size=a.block_size,
                      enable_prefix_caching=not a.no_prefix_caching,
                      enable_chunked_prefill=not a.no_chunked_prefill, tensor_parallel_size=a.tp,
                      enforce_eager=a.enforce_eager,
                      async_scheduling=a.async_scheduling,
                      speculative=speculative,
                      spec_accept_rate=a.spec_accept_rate, spec_rate_only=a.spec_rate_only,
                      scheduler_cls=scheduler_cls, scheduling_policy=a.scheduling_policy,
                      kv_cache_dtype=a.kv_cache_dtype, num_gpu_blocks=a.num_gpu_blocks,
                      kv_offload_gib=a.kv_offload_gib,
                      kv_offload_link=_offload_link(a, *cpu_flags) if a.kv_offload_gib or a.lmcache_gib else None,
                      lmcache=lmcache,
                      kv_offload_extra=a.kv_offload_extra_config,
                      kv_offload_tiers=a.kv_offload_tiers, hbm_gb=a.hbm_gb, hardware=a.hardware,
                      structured_tokenizer=(a.tokenizer or a.model) if a.structured_outputs else None,
                      kv_events=a.router == "kv-aware",
                      step_log_tag=bool(a.step_log_vllm) and a.num_engines > 1)
    return _Setup(a, spec, cost, replay_costs, replay_logs, flags)


# Flags an --engine-group may set for its engines. The rest hold for the whole run.
GROUP_FLAGS = ("--hardware", "--tp", "--profile", "--profile-variant", "--cost", "--hbm-gb", "--mem-util", "--kv-cache-gb",
               "--kv-reserve-gib", "--num-gpu-blocks", "--max-num-seqs", "--max-num-batched-tokens", "--enforce-eager",
               "--tp-link-bw", "--tp-link-latency-ns", "--npu-mem-bw", "--lss-cluster-config", "--fixed-step-ms",
               "--fixed-per-token-us", "--step-time-scale", "--step-class-scales", "--peak-tflops", "--kv-offload-gib",
               "--kv-offload-gbps", "--kv-offload-latency-ns")
# Of the run's flags, the ones that describe its GPU: a group on another GPU does not take them over.
GPU_BOUND = ("profile", "profile_variant", "hbm_gb", "kv_cache_gb", "kv_reserve_gib", "num_gpu_blocks", "npu_mem_bw",
             "peak_tflops", "step_class_scales", "lss_cluster_config")


def _parse_group(a, text: str) -> tuple[int, argparse.Namespace, str]:
    """(engines, flags, the flags as given) of one --engine-group "COUNT [FLAG ...]". Raises _Refused.
    Called by: main."""
    count, *flags = shlex.split(text) or [""]
    if not count.isdigit() or int(count) < 1:
        raise _Refused(f"--engine-group {text!r}: it starts with a number of engines, then their flags")
    given = [f.split("=", 1)[0] for f in flags if f.startswith("--")]
    for f in given:
        if f not in GROUP_FLAGS:
            raise _Refused(f"--engine-group {text!r}: {f} is not a per-engine flag (those are {', '.join(GROUP_FLAGS)})")
    g = argparse.Namespace(**vars(a))
    if "--hardware" in given or "--tp" in given:
        for k in GPU_BOUND:
            setattr(g, k, None if "--hardware" in given or k in ("profile", "lss_cluster_config") else getattr(g, k))
    _parser().parse_args(["--model", a.model, "--workload", a.workload, *flags], namespace=g)
    return int(count), g, " ".join(flags)


def _build_engines(setups, of, a, topology, ids=None) -> list:
    """The run's engines: DP ranks, prefill + decode engines, or colocated ones, with augur's per-step terms.
    Engine i is built from setups[of[i]]. ids picks which engines to build (--workers: each worker builds its own).
    Called by: main."""
    from augur.sim.engine import SimEngine
    net_of = (lambda i: topology.net(i)) if a.contention == "on" else (lambda i: None)
    engines = []
    servers: dict = {}  # host -> its LMCache server
    if a.lmcache_gib is not None:
        from augur.sim.lmcache import LMCacheServer
    for i in range(a.num_engines) if ids is None else ids:
        st = setups[of[i]]
        spec = st.spec
        if a.dp > 1:
            spec = dataclasses.replace(spec, data_parallel_size=a.dp, data_parallel_rank=i,
                                       enable_expert_parallel=a.enable_expert_parallel)
        elif a.prefill_engines:
            spec = dataclasses.replace(spec, kv_role="kv_producer" if i < a.prefill_engines else "kv_consumer")
        server = None
        if a.lmcache_gib is not None:
            host = i // a.lmcache_engines_per_server
            server = servers[host] if host in servers else servers.setdefault(host, LMCacheServer(st.spec.lmcache))
        engines.append(SimEngine(i, spec, st.replay_costs[i] if st.replay_costs else st.cost, net_of(i), server))
    if not a.replay_durations:  # a logged step's duration already holds its CPU time
        class_scales = [parse_class_scales(st.a.step_class_scales) for st in setups]
        for e in engines:
            g = of[e.engine_id]
            e.ctx.cpu_fixed_ns = int(a.step_cpu_us * 1e3)
            e.ctx.cpu_per_request_ns = int(a.step_cpu_per_request_us * 1e3)
            e.ctx.spec_ns_per_draft_token = int(a.spec_us_per_draft_token * 1e3)
            e.ctx.grammar_step_ns = int(a.grammar_step_us * 1e3)
            e.ctx.step_time_scale = setups[g].a.step_time_scale
            e.ctx.class_scales = class_scales[g]
    for e in engines:  # a replay takes when a grammar was ready from the log (SimEngine.grammar_ready_ns)
        e.ctx.grammar_compile_ns = int(a.grammar_compile_ms * 1e6)
        e.ctx.grammar_hit_ns = int(a.grammar_cache_hit_ms * 1e6)
        e.ctx.grammar_init_ns = int(a.grammar_init_ms * 1e6)
    if a.step_log:
        for e in engines:
            e.step_log = []
    return engines


def _hbm_bandwidth(a) -> float | None:
    """GPU memory bandwidth (GB/s) for --contention's step interference; None (with a note) when it is not known.
    Raises _Refused when a flag asked for the interference. Called by: main."""
    hbm_bw = a.hbm_bw_gbps or a.npu_mem_bw
    if hbm_bw is None:
        try:
            from augur.cost.convert import _npu_mem_bw_default
            hbm_bw = _npu_mem_bw_default(a.fork, a.hardware)
        except Exception:  # no fork on this machine
            hbm_bw = None
    if hbm_bw is None:
        hbm_bw = gpu_mem_bw_gbps(a.hardware)
    if not hbm_bw:
        if a.hbm_interference is not None or a.hbm_interference_prefill is not None:
            raise _Refused("--hbm-interference needs the GPU memory bandwidth: give --hbm-bw-gbps")
        print("augur: no GPU memory bandwidth known for --hardware %s: steps are not slowed by PCIe traffic "
              "(give --hbm-bw-gbps to model it)" % a.hardware, file=sys.stderr)
    return hbm_bw


def _group_summary(setups, of, rec, engines) -> list:
    """Per --engine-group: its engines and how the calls they served did. Called by: _summary."""
    out = []
    for g, st in enumerate(setups):
        ids = [i for i, k in enumerate(of) if k == g]
        part = type(rec)()
        mine = set(ids)
        part.done.extend(r for r in rec.done if r.instance_id in mine)
        s = part.summary()
        row = {"flags": st.flags, "engines": len(ids), "hardware": st.a.hardware, "tp": st.a.tp,
               "num_gpu_blocks": engines[ids[0]].vllm_config.cache_config.num_gpu_blocks,
               "steps": sum(engines[i].steps for i in ids), "calls": s["calls"]}
        row.update({k: s[k] for k in ("ttft_ms", "tpot_ms", "output_tok_per_s", "prefix_hit_rate") if k in s})
        out.append(row)
    return out


def _summary(a, rec, coord, engines, setups, of, topology) -> dict:
    """The JSON summary main prints after a run. Called by: main."""
    summary = rec.summary()
    steps = sum(e.steps for e in engines)
    cpu = sum(e.sched_cpu_s for e in engines)
    costs = [st.cost for st in setups]
    oracles = [c.oracle for c in costs if getattr(c, "oracle", None) is not None]
    if oracles:
        summary["astra_runs"] = sum(o.runs for o in oracles)
    if coord.dp_group:
        summary["dp_rounds"] = coord.dp_rounds
        summary["dp_dummy_forwards"] = coord.dp_dummy_forwards
    if coord.client_waits_ns:
        w = coord.client_waits_ns
        summary["client_queue_ms"] = {"mean": round(sum(w) / len(w) / 1e6, 3), "max": round(max(w) / 1e6, 3)}
    summary["async_scheduling"] = engines[0].spec.async_scheduling
    jobs = [x for e in engines if e.ctx.offload is not None for x in e.ctx.offload.job_ns]
    if jobs:
        def dist(ns):
            ns = sorted(ns)
            return {"n": len(ns), "mean_ms": round(sum(ns) / len(ns) / 1e6, 3),
                    "p50_ms": round(ns[len(ns) // 2] / 1e6, 3), "p99_ms": round(ns[min(len(ns) - 1, int(0.99 * len(ns)))] / 1e6, 3)}
        summary["offload_transfers"] = {kind: dist([ns for is_load, ns in jobs if is_load == (kind == "load")])
                                        for kind in ("store", "load") if any(is_load == (kind == "load") for is_load, _ in jobs)}
    servers = list({id(e.lmcache_server): e.lmcache_server for e in engines
                    if getattr(e, "lmcache_server", None) is not None}.values())
    if servers:
        summary["lmcache"] = {"servers": len(servers), "stored_tokens": sum(s.stored_tokens for s in servers),
                              "loaded_tokens": sum(s.loaded_tokens for s in servers),
                              "dropped_tokens": sum(s.dropped_tokens for s in servers),  # the CPU cache was full
                              "eviction_passes": sum(s.evictions for s in servers)}
    if a.contention == "on":
        summary["fabric"] = {"hosts": len({n for n in topology.gpu_of.values()}) and
                             max(topology.gpu_of.values()) // topology.gpus_per_host + 1,
                             "rate_recomputations": topology.fabric.recomputes}
    beyond = [c.steps_beyond_profile for c in costs if hasattr(c, "steps_beyond_profile")]
    if beyond:
        summary["steps_beyond_profile"] = sum(beyond)
    summary.update({"engines": len(engines), "steps": steps, "wall_s": round(coord.wall_s, 2),
                    "vllm_step_cpu_ms_per_step": round(1e3 * cpu / max(steps, 1), 3),
                    "kv_cache_gib_per_engine": round(setups[0].spec.kv_cache_bytes / 2**30, 2),
                    "num_gpu_blocks": engines[0].vllm_config.cache_config.num_gpu_blocks})
    if len(setups) > 1:  # the two above are the first group's
        summary["engine_groups"] = _group_summary(setups, of, rec, engines)
    return summary


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        pin_hash_seed("augur.cli")
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["bench"]:
        from augur.bench import main as bench_main
        return bench_main(args[1:])
    a = _parser().parse_args(argv)
    if a.profile_variant and a.cost == "fixed":
        print("augur: --profile-variant names a profile: it does not apply to --cost fixed", file=sys.stderr)
        return 2
    if a.group_prefix_tokens and (a.replay_durations or a.replay_arrivals):
        print("augur: --group-prefix-tokens changes the prompts, so it does not go with a replay", file=sys.stderr)
        return 2
    if a.profile_variant and a.profile:
        print("augur: --profile (a --cost tables file) and --profile-variant (a fork folder) exclude each other",
              file=sys.stderr)
        return 2

    if a.block_size is None:
        from vllm.config import CacheConfig
        a.block_size = CacheConfig.DEFAULT_BLOCK_SIZE
    cpu_flags = (a.cpu_mem_bw, a.cpu_mem_latency_ns)
    a.cpu_mem_bw = 256.0 if a.cpu_mem_bw is None else a.cpu_mem_bw
    a.cpu_mem_latency_ns = 0 if a.cpu_mem_latency_ns is None else a.cpu_mem_latency_ns
    if a.cost != "fixed" and (a.fixed_step_ms is not None or a.fixed_per_token_us is not None):
        print(f"augur: --fixed-step-ms and --fixed-per-token-us only apply with --cost fixed (this run: --cost {a.cost})",
              file=sys.stderr)
        return 2
    if bool(a.prefill_engines) != bool(a.decode_engines):
        print("augur: PD needs both --prefill-engines and --decode-engines", file=sys.stderr)
        return 2
    if a.structured_outputs:
        drafting = bool(a.num_speculative_tokens)
        for flag, used in (("EAGLE or MTP drafting (only ngram, whose drafts are real tokens)",
                            drafting and a.speculative_method != "ngram"),
                           ("--spec-rate-only", drafting and a.spec_rate_only)):
            if used:
                print(f"augur: --structured-outputs does not support {flag} yet", file=sys.stderr)
                return 2
    if a.router == "sharing-aware":
        for flag, used in (("prefill/decode engines", bool(a.prefill_engines)), ("--engine-group", bool(a.engine_group)),
                           ("--dp", a.dp > 1)):
            if used:
                print(f"augur: --router sharing-aware does not support {flag} yet", file=sys.stderr)
                return 2
    if a.lmcache_gib is not None:
        for flag, used in (("--kv-offload-gib", bool(a.kv_offload_gib)), ("--dp", a.dp > 1),
                           ("prefill/decode engines", bool(a.prefill_engines)), ("--contention on", a.contention == "on"),
                           ("--router kv-aware", a.router == "kv-aware"),
                           ("an LMCache server shared between --workers", a.workers > 1 and a.lmcache_engines_per_server > 1)):
            if used:
                print(f"augur: --lmcache-gib does not support {flag} yet", file=sys.stderr)
                return 2
        if a.lmcache_gib <= 0 or a.lmcache_engines_per_server < 1 or a.lmcache_chunk_size % a.block_size:
            print("augur: --lmcache-gib and --lmcache-engines-per-server must be positive, --lmcache-chunk-size a multiple "
                  f"of --block-size ({a.block_size})", file=sys.stderr)
            return 2
    if a.max_concurrency is not None and a.max_concurrency <= 0:
        print("augur: --max-concurrency must be positive", file=sys.stderr)
        return 2
    if a.request_timeout_s is not None and a.request_timeout_s <= 0:
        print("augur: --request-timeout-s must be positive", file=sys.stderr)
        return 2
    if (a.max_concurrency or a.request_timeout_s) and (a.replay_durations or a.replay_arrivals):
        print("augur: a replay takes arrivals and aborts from the log: no --max-concurrency or --request-timeout-s",
              file=sys.stderr)
        return 2
    if a.workers > 1:
        from augur.sim.parallel import unsupported
        if why := unsupported(a):
            print(f"augur: {why}", file=sys.stderr)
            return 2
    try:
        groups = [_parse_group(a, t) for t in a.engine_group or ()]
        if groups:
            n = sum(count for count, _, _ in groups)
            if a.dp > 1 or a.replay_durations or a.replay_arrivals or a.lss_loop_compat:
                raise _Refused("--engine-group does not go with --dp, a replay or --lss-loop-compat")
            if a.prefill_engines and n != a.prefill_engines + a.decode_engines:
                raise _Refused(f"the --engine-group counts add up to {n}, not to the {a.prefill_engines} prefill and "
                               f"{a.decode_engines} decode engines (groups fill the prefill engines first)")
            if a.prefill_engines and len({g.tp for _, g, _ in groups}) > 1:
                raise _Refused("prefill and decode engines of different --tp are not modelled")
            a.engines = n
    except _Refused as e:
        print(f"augur: {e}", file=sys.stderr)
        return 2
    num_engines = a.dp if a.dp > 1 else (a.prefill_engines + a.decode_engines or a.engines)
    a.num_engines = num_engines
    if a.quiet:
        os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    from augur.trace.metrics import ensure_parent_dir
    for path in (a.output, a.step_log, a.step_log_vllm):
        ensure_parent_dir(path)  # before the run: results are written at its end
    from augur.sim.coordinator import Coordinator
    from augur.trace.workload import Workload

    try:
        if groups:
            for _, g, _ in groups:
                g.num_engines = num_engines
            setups = [_setup(g, cpu_flags, flags) for _, g, flags in groups]
            of = [k for k, (count, _, _) in enumerate(groups) for _ in range(count)]
        else:
            setups, of = [_setup(a, cpu_flags)], [0] * num_engines
    except _Refused as e:
        print(f"augur: {e}", file=sys.stderr)
        return 2
    spec, replay_costs, replay_logs = setups[0].spec, setups[0].replay_costs, setups[0].replay_logs
    topology = None
    if a.contention == "on":
        from augur.sim.fabric import Topology
        topo_args = dict(gpus_per_host=a.gpus_per_host,
                         h2d_gbps=spec.kv_offload_link.gbps if spec.kv_offload_link else 25.0,
                         mem_gbps=a.host_mem_gbps if a.host_mem_gbps is not None else a.cpu_mem_bw,
                         root_gbps=a.pcie_root_gbps, nic_gbps=a.pd_link_bw,
                         d2h_duplex_penalty=a.d2h_duplex_penalty, host_mem_background_gbps=a.host_mem_background_gbps,
                         tiers={t.name: t.gbps for t in a.kv_offload_tiers})
        tps = [(i, setups[g].a.tp) for i, g in enumerate(of)]
        try:
            topology = (Topology.from_file(a.fabric, tps, **topo_args) if a.fabric
                        else Topology.build(tps, **topo_args))
        except (OSError, ValueError, KeyError) as e:
            print(f"augur: --fabric: {e}", file=sys.stderr)
            return 2
    elif a.pd_contention == "decode" and a.prefill_engines:
        from augur.sim.fabric import Topology  # each decode engine's pulls share its pd.<engine> link
        topology = Topology.build([(i, setups[g].a.tp) for i, g in enumerate(of)], nic_gbps=a.pd_link_bw,
                                  pd_mode="decode-link")
    if a.workers > 1:  # the workers build the engines; main keeps stand-ins and one real engine's config
        from augur.sim.parallel import RemoteEngine
        # with prefill/decode, main runs the prefill engines itself and only the decode ones are elsewhere
        here = a.prefill_engines or 0
        first = {g: i for i, g in reversed(list(enumerate(of))) if i >= here}  # each group's first engine in a worker
        real = _build_engines(setups, of, a, topology, ids=[*range(here), *first.values()])
        firsts = dict(zip(first, real[here:]))
        engines = real[:here] + [RemoteEngine(i, firsts[g]) for i, g in enumerate(of) if i >= here]
        build = functools.partial(_build_engines, setups, of, a, topology)
    else:
        engines = _build_engines(setups, of, a, topology)
    k_decode = 1.1 if a.hbm_interference is None else a.hbm_interference
    k_prefill = a.hbm_interference_prefill
    if k_prefill is None:  # --hbm-interference 0 alone turns interference off for every step
        k_prefill = 0.0 if a.hbm_interference == 0 else 0.1
    if a.contention == "on" and (k_decode or k_prefill):
        for g, st in enumerate(setups):
            try:
                hbm_bw = _hbm_bandwidth(st.a)
            except _Refused as e:
                print(f"augur: {e}", file=sys.stderr)
                return 2
            for e in engines:
                if hbm_bw and of[e.engine_id] == g:
                    e.ctx.hbm_interference, e.ctx.hbm_interference_prefill = k_decode, k_prefill
                    e.ctx.hbm_bw_gbps = float(hbm_bw)
    for g, st in enumerate(setups):
        if hasattr(st.cost, "max_num_batched_tokens"):  # the fork's traces are built for the engine's real budget
            st.cost.max_num_batched_tokens = engines[of.index(g)].vllm_config.scheduler_config.max_num_batched_tokens
    from augur.sim.coordinator import PDLink
    replaying = bool(a.replay_durations or a.replay_arrivals)  # arrival times are engine-side: no client latencies
    int32_filler = True if a.lmcache_gib is not None else None
    if replaying:
        from augur.verify.replay import ReplayWorkload
        workload = ReplayWorkload(a.workload, max_entries=a.num_entries,
                                  log_path=a.replay_durations or a.replay_arrivals,
                                  log_paths=replay_logs if replay_costs and a.num_engines > 1 else None,
                                  recorded_outputs=not a.no_recorded_outputs, filler_vocab=a.filler_vocab,
                                  output_tokens=a.replay_tokens, int32_filler=int32_filler)
    else:
        workload = Workload(a.workload, max_entries=a.num_entries, recorded_outputs=not a.no_recorded_outputs,
                            filler_vocab=a.filler_vocab, output_tokens=a.replay_tokens, growing_sessions=a.growing_sessions,
                            replicas=a.replicate_sessions, replica_jitter_s=a.replicate_jitter_s,
                            group_prefix_tokens=a.group_prefix_tokens, prefix_groups=a.prefix_groups,
                            int32_filler=int32_filler)
    router_options = dict(seed=a.router_seed, cache_threshold=a.router_cache_threshold,
                          balance_abs_threshold=a.router_balance_abs_threshold,
                          balance_rel_threshold=a.router_balance_rel_threshold,
                          eviction_interval_s=a.router_eviction_interval_s, max_tree_size=a.router_max_tree_size,
                          session_expiry_s=a.router_session_expiry_s, session_ids=a.router_session_ids)
    if a.router == "sharing-aware":
        from augur.sim.share_router import fit_step
        cache, sched = engines[0].vllm_config.cache_config, engines[0].vllm_config.scheduler_config
        kv_tokens = cache.num_gpu_blocks * cache.block_size
        # a copy: these are no steps of the run
        line = fit_step(copy.deepcopy(setups[0].cost), kv_tokens, sched.max_num_seqs, sched.max_num_batched_tokens)
        router_options.update(step_line=line, kv_tokens=kv_tokens, decode=a.router_decode_term)
    entry_router = make_router(a.router, **router_options)
    decode_router = make_router("least-loaded" if a.router == "kv-aware" else a.router, **router_options)
    if replay_costs and a.num_engines > 1:
        # Each call goes where its log says (the placing policy is not what is replayed).
        from augur.verify.replay import ReplayRouter
        entry_router, decode_router = ReplayRouter.from_logs(replay_logs)
    if a.workers > 1:
        from augur.sim.parallel import ParallelCoordinator
        from augur.sim.parallel_pd import PDCoordinator
        make_coordinator = functools.partial(PDCoordinator if a.prefill_engines else ParallelCoordinator, workers=a.workers, build=build)
    else:
        make_coordinator = Coordinator
    coord = make_coordinator(engines, entry_router, workload,
                        lss_idle_quantum_ns=1_000_000 if a.lss_loop_compat else 0,
                        decode_router=decode_router, topology=topology,
                        pd_link=PDLink(bw_gbps=a.pd_link_bw, latency_ns=a.pd_link_latency_ns, contention=a.pd_contention),
                        frontend_latency_ns=0 if replaying else int(a.frontend_latency_ms * 1e6),
                        frontend_ns_per_token=0.0 if replaying else a.frontend_us_per_token * 1e3,
                        delivery_latency_ns=0 if replaying else int(a.delivery_latency_ms * 1e6),
                        max_concurrency=a.max_concurrency,
                        request_timeout_ns=None if a.request_timeout_s is None else int(a.request_timeout_s * 1e9))
    if a.replay_durations and not (a.prefill_engines or a.decode_engines):
        # the logged engines' request ids (see Coordinator.request_ids); every engine's log when there are several
        coord.request_ids = {c: r for rc in replay_costs for c, r in rc.rids.items()}
    if a.step_log_vllm:
        from augur.sim.coordinator import install_step_log_clock
        install_step_log_clock(coord)
    from augur.cost.tables import OutsideRegime
    try:
        rec = coord.run()
    except (OutsideRegime, StructuredOutputsError) as e:
        print(f"augur: {e}", file=sys.stderr)
        return 2
    if a.output:
        rec.write_csv(a.output)
    if a.step_log:
        import csv as _csv
        with open(a.step_log, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["engine", "start_ns", "dur_ns", "total_tokens", "prefill_tokens", "n_decode", "n_prefill",
                        "forward_tokens", "dummy"])
            for e in engines:
                for row in e.step_log:
                    w.writerow([e.engine_id, *row])
    print(json.dumps(_summary(a, rec, coord, engines, setups, of, topology), indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
