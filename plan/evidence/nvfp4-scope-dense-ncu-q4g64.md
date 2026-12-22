# Dense-kernel ncu profile of the q4g64 decode lane (E1 mechanism input, S5 profile input)

Worker: worker-d. Captured 2026-12-09 19:37–19:51 UTC (14:37–14:51 local), RTX 5090, GPU flock held
19:37:32Z–19:51Z and released. Brief: `plan/briefs/dense-ncu-profile.md`. Method reference:
`plan/nvfp4-scope.md` §2.3 (this is the dense complement of the `sparse_moe_d`-filtered capture)
and Appendix A (byte accounting cross-check).

## 1. Method and provenance

| Item | Value |
|---|---|
| Engine | `~/qwen4/ninfer-gb10/build/final-gate2/apps/ninfer-serve` (`feat/qwen4-q38fn` @ 48b6eff3b) |
| Artifact | `~/qwen4/artifacts/qwen4_35b_a3b_q38fn_q4g64.ninfer` (+ `.part-0001`) |
| Serve line | 93.0-lane convention: `--max-context 32768 --kv-capacity auto --max-concurrency 2 --kv-dtype fp8 --host-cache-capacity=16GiB`, `NINFER_VRAM_BUDGET_MIB=24000`, **plus `--no-cuda-graph`** (§6.2) |
| Load | batch 1, three TEB-shaped streaming requests (12 tool definitions + TEB system prompt), temperature 0: 1 571-tok prompt/8 out, 1 572/64, 1 571/45 → **121 decode tokens**, speculative off |
| ncu | `ncu --metrics gpu__time_duration.sum --csv --page raw --force-overwrite --target-processes all --cache-control all` over **all kernels, no MoE filter** |
| Raw capture | `plan/evidence/nvfp4-scope-dense-ncu-q4g64-dur.csv` (217 MB, 115 467 kernel-launch records, `gpu__time_duration.sum` in ns, kernel-replay-isolated durations with cold caches) |
| ncu stderr | `plan/evidence/nvfp4-scope-dense-ncu-q4g64-ncu-stderr.txt` |
| Server log | `/tmp/d-dense-ncu-<suffix>-server.log`, request accounting `nvfp4-scope-dense-ncu-q4g64-dur-requests.json` |
| Scripts | `d_dense_ncu_run.sh` (readability guard + flock + retry), `d_dense_ncu_inner.sh` (capture), `d_dense_ncu_client.py` (load), `d_dense_ncu_parse.py` (per-kernel aggregate → `nvfp4-scope-dense-ncu-q4g64-dur-bykernel.tsv`), `d_dense_ncu_rounds.py` (per-round table → `nvfp4-scope-dense-ncu-q4g64-rounds.txt`), `d_dense_ncu_table.py` |

Per-token numbers: the sampling kernel (`sampling_sampling_partial_topk_kernel`) fires exactly once
per decode token and is used as the round marker; a **round** is the launch-ID interval between two
consecutive sampling launches. 120 rounds, of which **111 are clean** (no prefill-path kernel inside
the interval); all per-token figures below are means over those 111 rounds. Cross-check: the
once-per-layer-per-token `sparse_moe_d2_warp_kernel` was captured 4 840 times = 40 layers × 121
tokens exactly, and its mean 4.87 µs reproduces §2.3's 4.85 µs.

**Weight bytes are derived, not counted**: for `bf16_gemv_kernel<Bf16GemvGeometry<N, K>>` /
`bf16_gemm_mma_kernel<…>` the weight bytes per call are exactly `N·K·2` (BF16). This reproduces
Appendix A to 0.6 % (§3), so the byte side of the table is arithmetic, not an estimate. A
`dram__bytes_read.sum` pass was **not** completed (§6.3); it is only needed for the non-weight
groups, whose bytes are activations/state, not weights.

## 2. Grouping rule

| Group | Rule (kernel-name match) | Meaning |
|---|---|---|
| A dense weight streaming | `bf16_gemv_kernel` / `bf16_gemm_mma_kernel` | every dense projection + LM head weight read; exact `N·K·2` bytes |
| B HC / mix / elementwise | `hyperconnection::`, `*rmsnorm*`, `gate_mix*`, `combine*`, `grouped*`, `sigmoid_mul`, `residual_add`, `repeat`, `scatter` | HyperConnection arithmetic + norms + adds (activation-bound) |
| C attention / GDN / state | `selected_attention*`, `*index*`, `append_cache*`, `rope_fixed`, `hadamard*`, `packed_batch`, `*conv1d*`, `gate_kernel`, `dilated_conv*`, `chunk*` | QSA indexer attention, GDN recurrence/conv, KV+state I/O |
| D MoE | `sparse_moe*` | routed experts + shared expert + router (the §2.3 set) |
| E sampling / embed / control | everything else | sampler, embedding gather, scalar fills |

## 3. Headline result

| Group | µs/token | % of kernel time | weight MB/token | calls/token | kernels | achieved GB/s |
|---|---|---|---|---|---|---|
| A dense weight streaming | **4 672.4** | 61.2 % | **4 323.3** | 315 | 10 | **925.3** |
| B HC / mix / elementwise | 647.3 | 8.5 % | — | 228 | 13 | n/a (activation-bound) |
| C attention / GDN / state | 912.3 | 11.9 % | — | 132 | 11 | n/a (activation/state-bound) |
| D MoE (routed + shared + router) | 1 283.2 | 16.8 % | 718.3 (Appendix A) | 160 | 4 | 560 (≈ §2.3's 595) |
| E sampling / embed / control | 120.7 | 1.6 % | — | 35 | 6 | n/a |
| **Total serialized kernel time** | **7 635.9** | 100 % | | 870 | 43 | |

Byte cross-check against Appendix A: group A = **4 323.3 MB/token** vs the converted-BF16 set
(GDN 2023.1 + QSA 571.5 + HC 677.6 + final HC 8.4 + LM head 1017.1 = **4 297.7 MB**) — +0.6 %. The
shared-expert Q8 141.6 MB, router 42.1 MB and PLE 42.1 MB sit in groups D/E and are **not** in the
S1 conversion set, exactly as §5/S1 states.

**Re-based dense-read bandwidth: 925 GB/s** (group A only: 4 323.3 MB in 4 672.4 µs), i.e. the
882 GB/s residual of §2.2 was 5 % low but not structurally wrong. What the residual *did* hide is
the composition: of the 6 352.7 µs of non-MoE time, only 4 672 µs is weight streaming; **1 680 µs
(26 % of the dense class, 22 % of the token) is time that reads no weights at all** and will not
shrink when the bytes shrink.

**Latency-bound small-kernel floor**: 29 kernels have mean < 5 µs and together cost
**1 789.6 µs/token over 534 launches** (23 % of the token). They average 286 GB/s. Any dense
byte-reduction plan that assumes this time scales with bytes will over-credit itself.

## 4. Per-kernel table (µs/token, mean over 111 clean rounds)

Weight column = `N·K·2 × calls/token` where the geometry is present in the name.

| µs/token | calls/tok | mean µs | weight MB/tok | GB/s | grid | kernel |
|---|---|---|---|---|---|---|
| **1 583.4** | 81.0 | 19.55 | 339.74 | **214.6** | **(8,1,1)** | `bf16_gemv_kernel<Geometry<256, 8192>>` |
| 687.3 | 31.0 | 22.17 | 1 040.19 | 1 513 | (256,1,1) | `bf16_gemv_kernel<Geometry<8192, 2048>>` |
| 612.0 | 1.0 | 612.03 | 1 017.12 | **1 662** | (7760,1,1) | `bf16_gemv_kernel<Geometry<248320, 2048>>` (LM head) |
| 538.6 | 40.0 | 13.46 | 671.09 | 1 246 | (64,1,1) | `bf16_gemv_kernel<Geometry<2048, 4096>>` |
| 490.7 | 40.0 | 12.27 | — | — | (512,1,1) | `sparse_moe_d3_nine_warp_kernel<Q4Codec>` |
| 484.0 | 40.0 | 12.10 | — | — | (2048,1,1) | `sparse_moe_d4_nine_warp_kernel<Q5Codec,1>` |
| 426.8 | 10.0 | 42.68 | — | — | (4,1,1) | `reduce_selected_attention_splits_kernel<QsaShape<2048,16,2>>` |
| 373.4 | 30.0 | 12.45 | 503.32 | 1 348 | (128,1,1) | `bf16_gemv_kernel<Geometry<4096, 2048>>` |
| 369.2 | 81.0 | 4.56 | 339.74 | 920 | (256,1,1) | `bf16_gemv_kernel<Geometry<8192, 256>>` |
| 267.0 | 80.0 | 3.34 | (83.89) | — | (9,1,1) | `gate_mix_injection_decode_kernel<hc::Geometry<2048,256>>` |
| 234.0 | 78.0 | 3.00 | (81.79) | — | (4,1,1) | `combine_grouped_rmsnorm_kernel<hc::Geometry<2048,256>,1>` |
| 222.3 | 10.0 | 22.23 | 335.54 | 1 509 | (256,1,1) | `bf16_gemv_kernel<Geometry<8192, 2048>>` (second instantiation) |
| 194.7 | 40.0 | 4.87 | — | — | (1,1,1) | `sparse_moe_d2_warp_kernel` |
| 186.6 | 30.0 | 6.22 | 62.91 | 337 | (16,1,1) | `bf16_gemv_kernel<Geometry<512, 2048>>` |
| 125.5 | 10.0 | 12.55 | — | — | (2,1,64) | `selected_attention_split_fp8_kernel<QsaShape<2048,16,2>>` |
| 120.0 | 30.0 | 4.00 | — | — | (32,1,8) | `gated_delta_net::packed_batch_kernel<16,32,1>` |
| 113.8 | 40.0 | 2.85 | — | — | (257,1,1) | `sparse_moe_d1_kernel<2048>` |
| 108.0 | 30.0 | 3.60 | — | — | (32,1,1) | `project_control_gating_kernel<GdnShape<2048,16,32,128>>` |
| 81.8 | 30.0 | 2.73 | — | — | (32,1,1) | `causal_conv1d_snapshot_decode_kernel` |
| 61.9 | 10.0 | 6.19 | 5.24 | **85** | (4,1,1) | `bf16_gemv_kernel<Geometry<128, 2048>>` |
| 59.2 | 30.0 | 1.97 | — | — | (8,1,1) | `rmsnorm::rmsnorm_d128_bf16x2_kernel<3,128>` |
| 45.5 | 10.0 | 4.55 | — | — | (1,1,1) | `append_cache_fp8_kernel<QsaShape<2048,16,2>>` |
| 37.7 | 1.0 | 37.70 | 8.39 | 223 | (32,1,1) | `bf16_gemm_mma_kernel<Geometry<2048, 2048>>` (final HC) |
| 36.3 | 20.0 | 1.81 | — | — | (4,1,1) | `rmsnorm::rmsnorm_warp_bf16x2_kernel<1,128,1,256>` |
| 27.5 | 10.0 | 2.75 | — | — | (4,1,1) | `prepare_index_query_kernel` |
| 26.2 | 10.0 | 2.62 | — | — | (1,1,1) | `compress_index_groups_kernel` |
| 26.1 | 10.0 | 2.61 | — | — | (1,1,1) | `rope_fixed_kernel<2,16,2>` |
| 22.8 | 10.0 | 2.28 | — | — | (2,1,1) | `sigmoid_mul_bf16x8_kernel` |
| 19.3 | 10.0 | 1.93 | — | — | (16,1,1) | `hadamard_rows_kernel` |
| 10.0 | 1.0 | 10.01 | — | — | (4,1,1) | `gate_kernel<2048, 8192>` |
| 6.1 | 1.0 | 6.09 | — | — | (4,1,1) | `grouped_norm_kernel<2048, 8192>` |
| 5.0 / 4.7 / 3.4 / 2.2 / 2.0 | 2/2/1/1/1 | ~2.3 | (1.05 each) | — | — | HC `grouped_rmsnorm`, `combine`, `gate_mix`, `grouped_rmsnorm<…,0>`, `repeat` |
| 3.7 / 3.7 | 1/1 | ~3.7 | — | — | (20,1,1)/(485,1,1) | sampler (`…group_finalize_sample`, `…partial_topk`) |
| 3.6 | 1.0 | 3.58 | — | — | (40,1,1) | `dilated_conv_batch_kernel<8192>` (PLE) |
| ≤2.4 each | 1 | ~2 | — | — | — | `scatter_kernel<uint4>`, `embed_gather_dense_kernel`, `residual_add_bf16x8_kernel`, `expand_text_positions_kernel`, `fill_i32_kernel` |

Full machine-readable version: `nvfp4-scope-dense-ncu-q4g64-rounds.txt` (43 rows), per-kernel raw
aggregate `nvfp4-scope-dense-ncu-q4g64-dur-bykernel.tsv` (108 distinct kernels incl. prefill).

## 5. Answers to the brief's questions

**Does the 882 GB/s figure survive?** Yes as an average (925 GB/s measured on the weight-streaming
kernels alone), no as a model. The average is a mixture of one kernel at **1 662 GB/s** (LM head, at
~93 % of this card's achievable HBM rate), five kernels at 1 246–1 513 GB/s, and four kernels at
**85–337 GB/s**. The dense class already contains kernels running at near-peak, so the aggregate
1 040 GB/s target of S5 is not a hardware limit — it is a per-kernel-selection problem.

**Is the dense path bandwidth-bound or latency-bound (the E1 question)?** Both, split
approximately 73/27. 4 672 µs/token is weight streaming (bandwidth-bound, would halve with FP8 if
the FP8 kernels reach the same per-byte rates); 1 680 µs/token (groups B+C+E, plus the sub-5 µs
tails inside A) reads activations/state or is launch/occupancy-bound and is byte-independent.
E1 therefore cannot deliver the byte model's full 2.44 ms saving: the ceiling implied by this
profile is ~2.1–2.3 ms of dense saving if every converted projection's FP8 kernel matches its BF16
per-byte rate, which lands the token at ~4.2–4.5 ms (**220–240 tok/s**, i.e. right at the S1
≥ 240 gate, not comfortably above it) — **and materially less if the FP8 path inherits the bad
schedule described next**.

**Mechanism of the largest dense defect (this is the E1 diagnosis):**
`bf16_gemv_kernel<Bf16GemvGeometry<256, 8192>>` is the single most expensive kernel in decode
(1 583 µs/token, 20.7 % of the token). It reads 4.19 MB per call in 19.55 µs = **214.6 GB/s**, and
its launch grid is **8 blocks** for a batch-1 GEMV on a 170-SM card — 4.7 % SM coverage. Its sibling
`bf16_gemv_kernel<Geometry<8192, 256>>` reads the identical 4.19 MB in 4.56 µs (**920 GB/s**, grid
256 blocks) — the same byte count moved 4.3× faster with a wider grid. The `N=256, K=8192` choice
therefore under-decomposes K: no split-K, 8 blocks, so time ≈ latency of 8 resident blocks rather
than bytes/bandwidth. Same defect class, smaller amplitude: `Geometry<512,2048>` (16 blocks,
337 GB/s), `Geometry<128,2048>` (4 blocks, 85 GB/s), `gemm_mma<Geometry<2048,2048>>` (223 GB/s).
Together these four read 416 MB/token in 1 869 µs (222 GB/s); at the LM head's 1 662 GB/s they
would cost 250 µs, i.e. **1.62 ms/token of pure scheduling loss, 25 % of the token**.

**Top-3 kernels for S5 (in order):**
1. `bf16_gemv_kernel<Bf16GemvGeometry<256, 8192>>` — 1 583 µs/token, grid 8, 214 GB/s. Fix =
   split-K (the tree already has `bf16_split_k_reduce_kernel`) or an N-vectoring schedule that
   yields ≥170 blocks; target ≥1 250 GB/s → saves ~1.30 ms/token.
2. `bf16_gemv_kernel<Bf16GemvGeometry<8192, 2048>>` ×2 instantiations (91 calls/token, 909.6 µs,
   1 375 MB, 1 513 GB/s) — already good; the only headroom is fusing the paired `<8192,256>` read
   (369 µs) that re-uses the same activation, and confirming `ld.global.cg`/no re-read of the
   weights. Do not spend effort here before #1 and #3.
3. The small-geometry GEMV pair `Geometry<512,2048>` (186.6 µs, 337 GB/s) and
   `Geometry<128,2048>` (61.9 µs, 85 GB/s) plus the 29-kernel sub-5 µs floor (1 790 µs/token over
   534 launches) — fix by batching/split-K and by merging the HC group-B chain
   (`gate_mix_injection_decode_kernel` 267 µs + `combine_grouped_rmsnorm_kernel` 234 µs, 158
   launches/token) into fewer launches.

Consequence for the plan: **#1 alone (a schedule change, no artifact change) is worth ~1.3 ms/token
(~+50 tok/s on the current lane)**, which is comparable to the whole dense-FP8 lever and is not in
the §1 lever table. It should be added to S5 and can be measured independently of S1.

## 6. Environment and method notes (for the coordinator and the e0 worker)

1. **`/home` returned intermittent `ENOENT` for existing artifact files.** Between 17:19Z and
   12:32Z local the q4g64 entry file opened successfully from some invocations and not others
   (`stat`, `ls -l`, `open()` all failing with ENOENT while `listdir` still listed the name; it then
   recovered). One serve attempt died at `startup failed | inspecting artifact` for this reason.
   The run script now pre-checks readability with a retry loop before taking the flock. Worth a
   box-level look (btrfs, 98 % full, 26 G free).
2. **ncu deadlocks against CUDA-graph startup on this engine.** With `cuda_graph` on (the default,
   and the 93.0-lane configuration), ncu connected, loaded 22.5 GiB of weights, printed
   `ninfer: persistent grids sized for 170 SMs`, and then made no progress for 14 min at 0 % GPU
   utilisation (wedged at the `CUDA graphs ready` capture step). All three captures in this run used
   `--no-cuda-graph`; that is why per-kernel launch counts are visible at all.
3. **ncu only writes `--csv` output if the profiled process exits by itself.** Killing `timeout`/ncu
   discards everything (two attempts produced 155-byte CSVs). The capture completes when the target
   is shut down gracefully (`==PROF== Trying to shutdown target application`).
4. **Graphs-off caveat.** Kernel durations themselves are unaffected, but the serialized total
   (7 636 µs/token) exceeds the graph-on wall token time of 6.41 ms because graph replay overlaps
   launches. Use these numbers for per-kernel cost, bytes and GB/s, not for gap accounting; launch
   gaps in the graph-on lane stay ~0 by construction.
5. Peer warning: worker-e0 (`plan/briefs/e0-official-profile.md`) is running ncu against the
   official engine and will hit notes 2 and 3 unless it passes `--no-cuda-graph` (if the official
   binary has no such flag, its own graph mode must be disabled another way) and stops the server
   gracefully rather than killing ncu.
6. Not yet collected: `dram__bytes.sum` / `dram__bytes_read.sum` (a second lock-held pass, ~12 min).
   It would confirm the group-A byte column (already pinned arithmetically) and put byte figures on
   groups B/C. Say the word and I will run it.
