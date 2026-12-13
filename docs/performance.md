# Single-GPU serving performance

Published measurements use one NVIDIA GeForce RTX 5090 through NInfer's public HTTP serving route.
Choose a model below for its detailed results, run conditions, output limitations, and reproduction
commands. These are recorded measurements; a model/backend being supported does not
mean every workload or concurrency has a published measurement.

Read the [measurement and publication rules](performance/methodology.md) for workload definitions,
metric formulas, statistics, comparison requirements, and the standard result-page format.

## Published coverage

Each cell links to the relevant result section. “Not published” describes measurement coverage,
not product support. C is configured request concurrency; K is the number of draft tokens.

| Model / weights | MTP0 context profile | Single-request speculative decode | Corpus makespan | MTP3 decode saturation |
|---|---|---|---|---|
| Qwen3.6-27B / `groupwise-int` | [8K–256K](performance/qwen3.6-27b.md#no-speculation-context-profile) | [MTP3](performance/qwen3.6-27b.md#single-request-speculative-decode) | Not published | [C=1, 2, 4, 8](performance/qwen3.6-27b.md#decode-saturation) |
| Qwen3.6-27B / `nvfp4` | [8K–256K](performance/qwen3.6-27b.md#no-speculation-context-profile) | [MTP3](performance/qwen3.6-27b.md#single-request-speculative-decode) | Not published | [C=1, 2, 4, 8](performance/qwen3.6-27b.md#decode-saturation) |
| Qwen3.6-35B-A3B / `groupwise-int` | [8K–256K](performance/qwen3.6-35b-a3b.md#no-speculation-context-profile) | [MTP3; DFlash K=7 stochastic/greedy](performance/qwen3.6-35b-a3b.md#single-request-speculative-decode) | [MTP3 C=1, 2, 4, 8; DFlash C=1](performance/qwen3.6-35b-a3b.md#corpus-makespan) | [C=1, 2, 4, 8](performance/qwen3.6-35b-a3b.md#decode-saturation) |
| Qwen3.8-27B / `groupwise-int` | [8K–256K](performance/qwen3.8-27b.md#no-speculation-context-profile) | [MTP3; DFlash2 K=7](performance/qwen3.8-27b.md#single-request-speculative-decode) | [MTP3 C=1, 2, 4, 8; DFlash2 C=1](performance/qwen3.8-27b.md#corpus-makespan) | [C=1, 2, 4, 8](performance/qwen3.8-27b.md#decode-saturation) |
| Qwen3.8-27B / `nvfp4` | [8K–256K](performance/qwen3.8-27b.md#no-speculation-context-profile) | [MTP3; DFlash2 K=7](performance/qwen3.8-27b.md#single-request-speculative-decode) | [MTP3 C=1, 2, 4, 8; DFlash2 C=1](performance/qwen3.8-27b.md#corpus-makespan) | [C=1, 2, 4, 8](performance/qwen3.8-27b.md#decode-saturation) |

Qwen3.8 and Qwen3.6-35B-A3B C=1 corpus points also supply their single-request phase tables.
The Qwen3.6-27B NVFP4 MTP3 phase table comes from a corpus C=1 point whose full makespan is
not published here. Qwen3.8 measurements use FP8 E4M3 row-256 KV; the Qwen3.6 measurements
use INT8 group-64 KV. Each model page records its build and run conditions.

Qwen3.8-Flash-Next 125B-A6B has a first end-to-end serving record on GB10,
[run `gb10-125b-first`](performance/qwen3.8-flash-next-125b-a6b.md#first-end-to-end-text-serving-2026-11-10-run-gb10-125b-first):
load, prefill, decode and two concurrent requests, with `--spec none`, a text-only artifact, 4,096
tokens of context and one lane, measured on revision `33e79d81` rather than master. It is a smoke
record, not a campaign point: it publishes no context profile, speculative decode, corpus makespan
or saturation suite, and Vision, MTP/DFlash2, 8,192 context, concurrency above one and a soak are
unmeasured. The Qwen3.8-27B measurements above describe a different architecture and artifact.

## Cross-engine parity

[Cross-engine parity](performance/cross-engine-parity.md) records a measured comparison of NInfer
against capy-flash on one RTX 5090 with one shared 27B artifact. It covers decode and TTFT parity at
tp 1 without speculation, and it states the conditions and the limits of that comparison. The
harness is [`bench/parity/measure_parity.py`](../bench/parity/measure_parity.py).

## Qwen4-35B-A3B: the quality-at-speed lanes

Qwen4-35B-A3B ships as two artifacts with different trade-offs, measured on one RTX 5090 with
CUDA Graphs on, one lane, batch 1 and temperature 0, at revision `782864805`. The scores are the
six-trial hardmode scenario campaigns described below; the decode rates are the median of four
no-profiler 200-token runs with a 1,616-token prompt.

| Lane | Score (6-trial true mean) | Decode | Artifact |
|---|---|---|---|
| Quality | **93.43 ± 0.73** (churn-corrected ~92.55 ± 0.90) | 186.6 tok/s | `qwen4_35b_a3b_q38fn_q4g64.ninfer` |
| Speed | **92.87 ± 1.41** | **272.6 tok/s** | `qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer` (combined) |
| Official reference | 91.3 ± 2.1 | 354 tok/s | — |

Decode is the median of four no-profiler 200-token runs per lane. The official reference is the
same harness and box on its own artifact.

Both lanes measure at or above the official reference's score true mean. The speed lane gained
0.085 ms/token from the MoE-chain PDL alone and is 75% faster than the lane this effort started
from (156 tok/s). The HyperConnection and GDN input blocks are within a few percent of the
official's per-class times, and the MoE chain's GPU-busy union (0.873 ms) is below the official's
device-time class (1.066 ms) though still above its wall-clock class (0.731 ms; the 0.334 ms
difference is the official's intra-class overlap). The remaining decode gap to 354 is the
official's attention/norm kernel set and its deeper overlap; closing it is a separate effort.

This is an acceptance record for the port, not a published campaign: it has no context profile,
speculative-decode, corpus-makespan or saturation coverage, and its scores come from the hardmode
scenario suite rather than a serving benchmark.

### Score measurement and the chaos finding

The score is the TEB's point-normalised `total_points/208*100` per trial. Acceptance is a
statistical true-mean comparison, not a single-score equality, because the harness is not
deterministic across binaries: 11 of 104 scenarios flip between runs of an identical binary, and
the same binary moves ~1 point between campaign pairs with statistical significance (p = 0.03).
The earlier 93.0 record was a +0.5 draw from a true mean of about 92.5.

Each gate is therefore two fresh-server three-trial hardmode campaigns per lane (six trials; seed
42, `--host-cache-capacity=16GiB`), compared with a Welch t test against the same-tree base; the
bar is the official's 91.3. Session churn is ~2 points, larger than any single change this port makes,
and a lane's delta can reverse sign between sessions on the same binaries. The byte-level
evidence (bit-identical kernel outputs, bit-stable graph replay, an adversarial acquire stress)
is the reproducible instrument; the score gate is the acceptance reading.

### Decode structure (ms/token)

The final tip's combined-lane capture, per token:

| Term | ms/token | Basis |
|---|---|---|
| MoE chain (router, select, gate, down) | 0.873 | GPU-busy interval union |
| HyperConnection pair | 0.627 | GPU-busy interval union |
| GDN input block (`conv_control`) | 0.541 | GPU-busy interval union |
| Dense projections, attention/GDN recurrence, norms, PLE, LM head, sampling | 1.410 | remainder of the all-kernel union |
| All-kernel GPU-busy union | 3.451 | interval union |
| GPU idle | 0.277 | span minus union, fixed anchor |
| Token span | 3.728 | |

The pre-port capture of the same lane measured a 5.205 ms/token span, 4.399 ms device and
0.806 ms idle. The measured levers account for the difference within ~0.03 ms/token: the
shared-expert fusion (MoE class 1.220 -> 0.929, then the chain PDL to 0.873), the two-launch
HyperConnection block (1.031 -> 0.627), the fused GDN input block (0.718 -> 0.541) and the
deleted launches and launch gaps (idle 0.806 -> 0.277; the pre-port tree's idle is itself
session-dependent, 0.374-0.806 across captures). The dense and attention classes were not
ported; their kernels are unchanged.

A PDL chain's per-kernel durations include each consumer's dependency wait, so the device sum of
a fused chain is not a time. The MoE chain's device sum is 1.52 ms against its 0.873 ms union;
the union and the token span are the honest numbers.

### Rejected levers

Each of these has a measured root cause. Do not re-try them:

| Lever | Result | Why |
|---|---|---|
| Tuned CUDA-core MoE decode | 865.7 GB/s cold against the shipped NVFP4 kernels' 987.4; the warm bench's 1198.8 is an L2 artifact (the repeated experts fit L2) | Instruction-bound, not bandwidth-bound. The MoE class was closed on this result. |
| Fusing norm/combine into the GEMV epilogue | 29x slower where it fires (down 272 µs vs 5.2; q4g64 decode 170.5 -> 28.1 tok/s) | The epilogue destroys the GEMV's efficiency. The combine fusion is the 29x case; the norm fusion never fires on the combined lane (FP8 HyperConnection vs the BF16 guard). |
| PDL by re-applying the attribute to graph nodes | no end-to-end gain (-1.5 tok/s A/B) | CUDA 13.4 rejects the programmatic-stream-serialization attribute on graph nodes (`cudaErrorInvalidValue`); the re-apply reached 0 of 993 nodes. Only the creation-time path works. |
| Parallel QSA merge | score 90.3 vs 92.55, -1.76, p = 0.0136 | The +3.4% decode is real, but the quality trade crosses below the official bar. The serial reduce stays. |

## Reading the results

| Question | Metric to use |
|---|---|
| How fast is prompt processing or an individual decode phase? | Prefill phase, Server TTFT, Decode phase |
| How long does the full fixed request set take? | Corpus makespan, Corpus decode, Requests/s |
| What aggregate decode rate is sustained at a full batch? | Steady decode |

These rates use different time boundaries. Server TTFT is an internal phase sum; external
streaming TTFT has its [own benchmark contract](../tools/bench/ttft/README.md). Stochastic runs
can generate different token totals even with the same prompts and seeds. Output-limit and
repetition samples remain labeled in the measured corpus; throughput alone does not establish
successful task completion. See the [35B termination and anomalies](performance/qwen3.6-35b-a3b.md#termination-and-anomalies)
and [Qwen3.8 completion outcomes](performance/qwen3.8-27b.md#completion-outcomes).

## Related references

- [Serving benchmark runners](../tools/bench/README.md#serving-corpus-benchmark): usage and local report files.
- [Engine and Op benchmarks](../bench/README.md): their separate measurement scopes and commands.
- [Capability evaluation](../eval/README.md): evaluation workflow; published scores live in the
  [model cards](../model-cards/), with the [historical README summary](../HISTORY.md#evaluation).
- [Perplexity](perplexity.md): offline causal-scoring measurement and comparison rules.

Model pages are the detailed result authority. README and model-card performance tables are
excerpts linked to those pages; update them together when replacing an applicable measurement.
