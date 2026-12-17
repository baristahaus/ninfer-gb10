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
CUDA Graphs on, one lane, batch 1 and temperature 0. The speed lane is the cycle-3 record at
revision `01b187822`; the quality lane's score campaign and both artifacts date from
`782864805`. The scores are the six-trial hardmode scenario campaigns described below; the
decode rates are no-profiler 200-token runs with a 1,616-token prompt, and each ladder below
states its own run count and statistic.

| Lane | Score (6-trial true mean) | Decode | Artifact |
|---|---|---|---|
| Quality | **93.43 ± 0.73** (churn-corrected ~92.55 ± 0.90) | 186.6 tok/s | `qwen4_35b_a3b_q38fn_q4g64.ninfer` |
| Speed | **91.99 ± 0.95** | **325.1 tok/s** | `qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer` (combined) |
| Official reference | 91.3 ± 2.1 | 354 tok/s | — |

Decode is the median of four no-profiler 200-token runs per lane for the cycle-2 lanes; the
cycle-3 items' run counts and statistics are in the ladder below. The official reference is the
same harness and box on its own artifact. The quality lane also takes the cycle-2 reduce, MoE
epilogue and decode-select items; stage A measured its decode at 186.6 → 194.9 tok/s (+4.4%) on
a mid-cycle build, so the table keeps the campaign-measured 186.6 rather than a partial-tree
figure.

Both lanes measure at or above the official reference's score true mean. The speed lane gained
0.085 ms/token from the MoE-chain PDL alone and is 2.0× the lane this effort started from
(156 tok/s); cycle 2 added 15.5% on top of the 272.6 tok/s the port closed at, and cycle 3
added 3.2% more. The HyperConnection down and the GDN input block are within a few percent of
the official's per-class times; the up is 0.48 µs/block slower (4.00 against 3.52). The MoE
chain's GPU-busy union is 0.743 ms, below the official's device-time class (1.066 ms) though
still above its wall-clock class (0.731 ms; the 0.334 ms difference is the sum of the
official's dependency waits, not banked wall — see the overlap-depth row under rejected
levers). The largest remaining piece of the decode gap to 354 is the attention core's reduction
order: the port that closes it measured +4.43% but cost about 1.5 score points, so it was
rejected (see the cycle-3 ladder and the rejected levers).

### The cycle-2 decode ladder

Cycle 2 raised the speed lane from 272.6 to 314.9 tok/s (+15.5%) in four gated stages. Each
stage's rate is the median of runs 2–4 of four no-profiler 200-token requests, with the stage's
own base lane measured in the same session.

| Stage | Items landed | Decode (base → stage) | Gain |
|---|---|---|---|
| A | the QSA split reduce (grid 4 → 16, two outputs per lane; bit-identical on the real partials) and the MoE overwrite epilogue (the per-layer 4 KB memset and its two cross-stream nodes deleted) | 272.4 → 288.0 tok/s | +5.72% |
| B | the HC down's vectorized combine and the QSA projection PDL chain | 287.7 → 300.9 tok/s | +4.52% |
| C | the decode select's fixed-indices sort with one fence per CTA, and the fused QSA decode prepare (seven launches → one) | 300.9 → 312.3 tok/s | +3.79% |
| D | the HC up's fence removed after a dedicated 7200-run stress | 312.3 → 314.9 tok/s | +0.83% |

The token costs 3.671 → 3.472 ms (A), 3.476 → 3.326 (B), 3.3234 → 3.2021 (C) and 3.2020 →
3.1756 (D): 0.495 ms less than the stage-A base lane. 314.9 tok/s is 89% of the official's 354
and 94% of the 336 tok/s 95% target. Each stage's accounting closes on measured items: A's
reduce −0.0970 ms and GPU-side idle −0.0908; B's QSA projection wall −0.078 and HC wall −0.062;
C's select −0.042 and prepare −0.071; D's fence −0.0264.

The stage-C merge message records 311.6 tok/s (+3.77%). That figure came from the lanes'
8-token probe requests; the 200-token requests give 312.3 (+3.79%), and the corrected record is
committed with the tree. Stage B's and stage D's merge messages quote the same-session pairs.

The score gate ran at every stage that could move numerics (seed 42, hardmode, six trials per
lane, interleaved campaigns, Welch t against the same-tree base; bar 91.3):

| Stage | Base | Stage | Δ | Welch p |
|---|---|---|---|---|
| A | 92.23 ± 1.15 | 91.83 ± 0.86 | −0.40 | 0.51 |
| B | 91.43 ± 1.91 | 92.39 ± 1.23 | +0.96 | 0.33 |
| C | not run: the select is selection-identical and the prepare is bitwise, so stage D's gate is the tree's | | | |
| D | 90.14 ± 2.08 | 91.99 ± 0.95 | +1.84 | 0.089 |

Stage D's two lanes are the same code after the D1 revert, so its Δ is session churn, not an
effect of the change: four campaigns of one configuration spread 89.3–92.3. The shipped tree's
reading is 91.99 ± 0.95 (CI [91.07, 92.90]), above the bar on the point estimate.

This is an acceptance record for the port, not a published campaign: it has no context profile,
speculative-decode, corpus-makespan or saturation coverage, and its scores come from the hardmode
scenario suite rather than a serving benchmark.

### The cycle-3 ladder

Cycle 3 raised the speed lane from 314.9 to 325.1 tok/s (+3.2%) with two bitwise items. Each
item's rate is measured against its own same-session base lane.

| Stage | Items landed | Decode (base → stage) | Gain |
|---|---|---|---|
| L1 | the MoE down's routed dot takes the reference's BF16 product path and 16-byte activation loads; the per-output accumulation order is unchanged | 314.87 → 324.20 tok/s | +2.96% |
| L3+L5 | the HC down's four injection dots spread over sixteen CTAs and the up's gate mix through a 32-slot shared tile; the four narrow QSA decode projections fused into one launch, with the packed query/gate as its programmatic dependent | 314.9 → 315.7 tok/s | +0.25% |

L1 is the cycle's main item. Its bitwise probe on a real steady-state decode token reports
**0/2048** outputs different from the shipped kernel, and the SASS keeps the same FMA sequence.
In-model the down's work falls 8.23 → 5.83 µs/call (the official's 5.72) and the MoE chain's
union 838.81 → 742.79 µs/token, which moves the MoE class wall gap against the official from
+0.108 to +0.012 ms — near parity. The same-session ABAB pair (6 steady runs per lane) measures
314.87 → 324.20 tok/s (+2.96%, −0.091 ms/token).

L3 and L5 are rate-only: the HC numerics probe's five dumped tensors are byte-identical and the
QSA projection probe's comparison is 0/9856 words. In-model the HC pair union falls 6.656 →
6.592 µs/block and the QSA projection union 14.72 → 14.37 µs/layer, 0.0097 ms/token together;
the branch's same-session A/B measures 314.9 → 315.7 tok/s (+0.25%). That pair was measured
against the pre-S1a tree, not against the S1a merge, so the transferable quantity is the
−0.0097 ms/token device saving, which is what the merged tree's 325.1 reflects. Neither brief
union bar (the HC pair 6.375, the QSA projections 13.75) is reached: both were priced at the
official's kernel bodies, and the bitwise-preserving routes land above them. The residual causes
are measured (the up's weight-stream latency; the MMA staging round trip).

The L1 decode gate was recorded as the honest pooled +2.96%, 0.04 points under the stage's
+3.0% bar and inside the run-to-run spread. The first A/B pair was lost before the fixback
because the driver wrote fixed filenames and the queued second pair overwrote it; the driver
now takes a pair label and writes unique names, and the pooled number from the two preserved
pairs is the record. The kernel-level saving is not in doubt: the nsys captures show the
−96.0 µs/token union saving independently of the end-to-end pair.

### Where the lane sits among other engines

The non-speculative, batch-1, RTX 5090 field around this lane:

| Engine | Model / weights | Decode | Conditions |
|---|---|---|---|
| NInfer, this lane | Qwen4-35B-A3B NVFP4 | **325.1 tok/s** | the record above |
| Basalt | Qwen4-35B-A3B NVFP4 | 313 tok/s | `--spec 0`, int8 KV, 400 W |
| NInfer, official | Qwen4-35B-A3B NVFP4 | 354 tok/s | the same harness and box |
| NInferno | Qwen4-35B-A3B IQ3_XXS | 333.9 tok/s | a smaller format, fewer bytes per token |
| Tintero | Qwen4-35B-A3B Q4_K_M | 64 tok/s (89 MTP, 102 DFlash2) | a from-scratch MIT engine on the GB10, not the 5090 |

Basalt is the closest peer: the same model, the same NVFP4 weights and the same GPU class, and
it lands at 313 against our 325.1. The official's 354 is 13% ahead of Basalt and 9% ahead of
this lane. NInferno's 333.9 runs IQ3_XXS, so it moves fewer bytes per token and is not a
like-for-like format comparison. Tintero is measured on the GB10, where our artifact runs at
65–66.5 tok/s; its 89 and 102 figures use MTP and DFlash2 speculation.

Every published 5090 number above this non-speculative field uses speculation: SGLang 328.7
(MTP) and 380.1 (DFlash2), Basalt 392 (MTP) and 445 (DFlash2), NInferno 536.5 (MTP3). They are
not comparable to a no-speculation decode. That is the basis for cycle 4.

### The 95% position

The cycle-3 plan priced the four bitwise-safe levers at 0.210 ms/token, enough to reach the
336 tok/s 95% target at point estimates. The campaign banked 0.101 ms of it, so the 95% target
is about 0.10 ms away. The known-lever set is spent: the MoE down is at the official's work
time, the HC down is 0.03 µs/block from it, the GDN body is a NO-GO with a measured bound, and
the attention core port is a NO-GO on the score gate. 325.1 tok/s is 91.8% of the official's
354.

The next step is speculative decoding, not another kernel-rate pass. Cycle 4 scopes the DFlash2
port (a drafter artifact, the hidden-state tap, the verify/bundle kernels and the scheduling);
its costed plan is a separate document, and this page records no speculative rate for this
artifact until that work lands.

### Score measurement and the chaos finding

The score is the TEB's point-normalised `total_points/208*100` per trial. Acceptance is a
statistical true-mean comparison, not a single-score equality, because the harness is not
deterministic across binaries: 11 of 104 scenarios flip between runs of an identical binary, and
the same binary moves ~1 point between campaign pairs with statistical significance (p = 0.03).
The earlier 93.0 record was a +0.5 draw from a true mean of about 92.5. Cycle 2 reproduced the
signature twice more: a −1.76 draw at p = 0.010 on the quality lane whose kernel outputs were
bit-identical, and a 2.0-point spread across four campaigns of one configuration.

Each gate is therefore two fresh-server three-trial hardmode campaigns per lane (six trials; seed
42, `--host-cache-capacity=16GiB`), compared with a Welch t test against the same-tree base; the
bar is the official's 91.3. Session churn is ~2 points, larger than any single change this port makes,
and a lane's delta can reverse sign between sessions on the same binaries. The byte-level
evidence (bit-identical kernel outputs, bit-stable graph replay, an adversarial acquire stress)
is the reproducible instrument; the score gate is the acceptance reading.

### Decode structure (ms/token)

The cycle-1 tip's combined-lane capture (revision `782864805`), per token:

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

Cycle 2 then took the lane to 3.176 ms/token (314.9 tok/s). The stage-A base lane's capture read
3.671 ms/token, so the four stages removed 0.495 ms; the ladder above gives each stage's measured
items.

### GB10 (`sm_121a`)

The same speed artifact serves on the GB10 (`twofour`): score 92.3 ± 2.5 in the leg (c)
campaign and 93 in the round-2 spot check, at 65–66.5 tok/s unprofiled. The box's bandwidth
record was re-measured on 2026-12-13 and the earlier 129.8 GB/s figure was wrong:

- **The platform sustains 237 GB/s read**, 86.7% of the 273 GB/s LPDDR5x bus figure (256 best-of
  over short runs; 239.4 by ncu's L2-byte count over an isolated kernel, 2% from the wall-clock
  instrument). Writes run about 17% slower (196–198 GB/s), and a mixed copy or triad workload
  reaches 216–223 GB/s.
- **The 129.8 GB/s was two instrument faults.** One probe timed two launches and divided one
  launch's bytes by the interval: half the true rate, so the round-1 print means 259.6 measured.
  The other probe's strided kernel used 25% of each 128 B sector per instruction: 117.6–119.7
  strided against 233.2–234.4 for its coalesced twin. Two unrelated faults landing on the same
  number made it look like a platform constant.
- **The engine runs at 193.9 GB/s end to end** (2.9515 GB/token ÷ 15.2279 ms/token), 82% of the
  sustained ceiling. Its largest kernel, the LM head (508.56 MB/call), runs at 256.2 GB/s — the
  best rate the platform produces anywhere.
- **The corrected ceiling for this artifact is about 80 tok/s** at the read rate (75.1 if the
  write mix is charged at triad rate), so 65–66.5 tok/s is 82–88% of it. The corrected G7 gate is
  ≥48 tok/s; the round-1 gate of 26 was 1.85× too lenient.
- **The remaining headroom is +10% to +21%**, not the +85% the round-1 numbers implied: the NVFP4
  expert pair (138.1 and 99.5 GB/s, the only class far below ceiling) and the 3.10 ms/token of
  non-weight `gdn_conv_control` time.

The Qwen3.8-125B page's platform figure (232–247 GB/s measured, 246 in the hardware record) is
consistent with this re-measurement.

### Rejected levers

Each of these has a measured root cause. Do not re-try them:

| Lever | Result | Why |
|---|---|---|
| Tuned CUDA-core MoE decode | 865.7 GB/s cold against the shipped NVFP4 kernels' 987.4; the warm bench's 1198.8 is an L2 artifact (the repeated experts fit L2) | Instruction-bound, not bandwidth-bound. The MoE class was closed on this result. |
| Fusing norm/combine into the GEMV epilogue | 29x slower where it fires (down 272 µs vs 5.2; q4g64 decode 170.5 -> 28.1 tok/s) | The epilogue destroys the GEMV's efficiency. The combine fusion is the 29x case; the norm fusion never fires on the combined lane (FP8 HyperConnection vs the BF16 guard). |
| PDL by re-applying the attribute to graph nodes | no end-to-end gain (-1.5 tok/s A/B) | CUDA 13.4 rejects the programmatic-stream-serialization attribute on graph nodes (`cudaErrorInvalidValue`); the re-apply reached 0 of 993 nodes. Only the creation-time path works. |
| Parallel QSA merge | score 90.3 vs 92.55, -1.76, p = 0.0136 | The +3.4% decode is real, but the quality trade crosses below the official bar. The serial reduce stays. |
| GDN `conv_control` occupancy | isolated block 36.17 → 35.25 µs/layer at four CTAs per SM (92 → 64 registers, no spills), but in-model 20.64 → 20.58 µs duration and 18.26 → 18.11 µs work, decode 300.9 → 301.1 tok/s (+0.07%, inside the capture's noise); reverted | The class gap is 0.071 ms of PDL wait double-count plus 0.030 ms of work. Official parity is 1.14 µs × 30 = 0.034 ms/token = +1.0% decode, below the +2.5% gate, and the 2.38 µs wait is worth more than the gap. |
| The MoE down's dedicated shared warp | bitwise (0/2048) and 0.93 µs faster in the warm probe (5.312 vs 6.240 µs), but in-model work 8.10 → 8.11 µs/call and the chain wall 0.8739 → 0.8707 ms/token (+0.08% decode); not shipped | The cold kernel is HBM-bound: the same 6.0 MB moves in 8.1 µs (740 GB/s) whatever the tile or warp count. The reference's 5.72 µs on the same bytes is its bf16 `fma` dot with 16-byte code loads — a numerics-visible change, not a warp-structure effect. |
| The in-graph PLE gather (the token boundary) | ported, verified bitwise (175 rounds, 0 differing staged bytes), then measured 314.3 against 315.0 tok/s (−0.22%) in two interleaved pairs; reverted | The PLE row for token *t* is hashed from the trigram ending in *t*, so the gather is serial by data dependency, and the first consumer is layer 0. The boundary is already at its floor: 34.8 µs unprofiled (13.8 gather + 13.9 grammar/commit + 3.8 launch + 3.3 copies). The scope's 79 µs was a profiler artifact: `cudaGraphLaunch` reads 88.9 µs profiled and 3.8 µs without, 1.39 µs in isolation for a 615-node graph. |
| The QSA split-D schedule hoist | bitwise-compatible (the per-output-element reduction order kept), in-model 11.20 → 11.34 µs/call, decode 316.1 → 316.1 (0%); reverted | The page-table lookups were already pipelined across 256 threads. The ≤ 8 µs target needs the reference's tensor-core body, whose `mma_f16` fragment tree sums in a different order: the speed gate and the bitwise gate are mutually exclusive. The KV-read volume is not the gap: both kernels read 2.10 MB/call, ours at 187 GB/s and the reference at 319. |
| MoE overlap depth (a deeper PDL chain) | no depth exists to bank: the chain's union equals the sum of its works exactly on all 199 official tokens, and our edges already run 1.024 / 4.224 / 11.040 µs deep against the official's 2.91 µs median | PDL banks wall only through a consumer's producer-independent pre-acquire work. The select reads the router's only output, and the gate/down weight addresses come from the select's ids, so there is none. The official's 0.334 ms is the sum of its wait windows, not banked wall. |
| The parallel QSA merge (D3) | NO-GO by decision: the remaining measured levers' best case is about 332 tok/s (the merge's remaining 0.08 ms, the split-D body 0.046 ms and the HC up to official parity 0.042 ms off 3.1756 ms/token), below the 336 tok/s target; and the lever carries the −1.76 draw that already failed the bar (p = 0.0136) | The merge's remaining 0.08 ms needs a reduction-order change, so the lever is numerics-visible; its −1.76 draw is a sampler re-roll that three trials cannot separate from churn. Only the pre-registered ≥12-trials-per-lane protocol can re-open it. |
| GDN `conv_control` body (cycle 3, L4) | in-model work 18.26 µs/call (the brief's 18.5 bar is met on work) but official parity is worth 1.14 µs × 30 = +1.08% decode, below the +1.5% gate; the 4-CTA occupancy variant moved the in-model kernel by −0.1 µs and was reverted | The body is at the reference's rate within the PDL acquire (0.7 µs) and about 0.44 µs of body. The class gap is the 2.2 µs PDL wait (overlap, not wall) plus 0.015 ms of recurrent/norm/outproj outside the lever; removing the acquire would lose the PDL edge (net +1.69 µs/layer). |
| QSA attention core port (cycle 3, S2) | the official's split-D + dimension-merge body ran 22.14 → 9.46 µs/layer in-model and decode 325.4 → 339.8 tok/s (+4.43%), but TEB hardmode at 12 trials/lane measured 90.59 ± 1.32 against the base's 92.11 ± 1.76: Δ −1.52, 95% CI [−2.84, −0.20], p = 0.026. NO-GO on both pre-registered clauses; reverted, branch kept as evidence | The tensor-core reduction order costs about 1.5 TEB points. The port stages K/V more precisely (FP16 against our BF16) and accumulates in FP32 either way, but the harness prefers our per-lane BF16 path. A later cycle could try BF16 `mma_bf16` staging or run the port only where the score cannot see it. |
| Restoring the HC up acquire fence (the 1214 review's finding #4, cycle 5 verify) | REFUTED evidence-only (plan/evidence/cycle5-fence-verify.md + -metrics.md, 2026-12-17): 21,165 perturbed bare-form runs of the dedicated stress — producer spin 0–24000 cycles × three shapes (1×256, 256×64, the October 1×32) × consumer-launch delay 0–500 µs × a concurrent 256 MiB L2-eviction stream × graph/eager/mix × CUDA_LAUNCH_BLOCKING × cold/heat-soaked — bitwise compare per run, **0 stale reads**; the no-wait positive control at the same timing fails 824/1,125 (73%), so the harness detects this race class | The bare `cudaGridDependencySynchronize()` is the documented acquire on every timing path: the CUDA 13.5 guide gates the wait's *return* on "the producer grid has completed and all of its memory operations have been made visible" (§4.6.2 Table 14; the PTX ISA's "in flight" qualifier selects which grids are tracked, not whether visibility holds), and on sm_120a the wait compiles to `ACQBULK` — the acquire is in the wait. A post-wait `__threadfence()` is model-inert: it orders only the executing thread's own accesses, so it is redundant if the wait acquires and ineffective if it does not — it cannot be the correctness boundary under either reading. The reference tree ships the bare wait on this exact edge (neroued-ninfer `small_mix.cuh` `up_stream_mma`) and CUTLASS's `wait_on_dependent_grids()` (sm_90–sm_121) is the bare form. The 0.83% decode is not paid; the fence stays off. The October d2ea57969 battery failure is not reproducible evidence for the fast-path race (its micro-repro is not on disk and its remedy is model-inert, cycle5-fence-verify.md §2.5). Follow-up docs note: the `src/core/pdl.cuh:45-54` comment states the wrong model and should be corrected in a docs pass (no product change made). |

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
