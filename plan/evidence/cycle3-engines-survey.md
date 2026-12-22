# Cycle-3 investigation B — the other-engines survey

Agent: `c3-engines` (dsv41f max), 2026-12-14. Brief: `plan/briefs/cycle3-b-engines.md`.
Scope: how vLLM, SGLang, TensorRT-LLM, llama.cpp/ik_llama.cpp, Basalt and the kernel libraries
(FlashInfer, DeepGEMM, FLA) serve the 35B-A3B hybrid-attention MoE class on consumer Blackwell,
what they publish, and which kernel structures are portable to our from-scratch CUDA engine.
**No product code was changed; no GPU run was made by this investigation.**

---

## 0. Five findings

1. **The honest 5090 comparable for our 314.9 is Basalt's 313 tok/s** — same model
   (Qwen4-35B-A3B), same NVFP4 expert format, same 32 GB RTX 5090, no speculation. We are at
   peer parity. The official's 354 is **12–13 % ahead of both** from-scratch engines.
2. **Only two 5090 cells beat our 314.9 without speculation: the official's 354 and
   NInferno's 333.9 (IQ3_XXS, fewer bytes per token).** Everything else above us is
   speculative: SGLang 328.7 (MTP) / 380.1 (DFlash2), Basalt 392 (MTP) / 445 (DFlash2),
   NInferno 536.5 (MTP3). vLLM-Moet reaches 310.8 with MTP3, below ours. The non-spec 5090
   cells are SGLang 195.2, llama.cpp 246–255 (Q4), Basalt 313, NInferno 333.9 (IQ3), official
   354; vLLM's only 5090 cell is ≈254 with MTP3 at 32.7 K input.
3. **The remaining 0.349 ms is per-class GPU work minus a launch-gap advantage.** The fresh
   cycle-3 capture (`plan/evidence/cycle3-gap-analysis.json`, C's in-progress analysis) splits
   the union gap as **QSA +0.130, GDN +0.117, MoE +0.108, HC +0.058, LM/PLE +0.005 = +0.423
   ms**; our launch/scheduler gap is **0.074 ms smaller** than the official's (3 µs vs 77 µs),
   so the token gap is 0.349. (The brief's 0.38 ms is the rounded/earlier figure.) Fusing
   launches buys little; matching per-class kernel rates buys the rest.
4. **The single largest kernel item is the MoE down.** Ours is 8.23 µs of work per call on
   CUDA-core dequant+FMA at K=512; the official's is 5.72 µs using the **NVFP4 MMA with two
   weight rows per warp** (`PackedRowPair`, `h2048_small_batch.cuh`). 2.51 µs × 40 layers =
   **0.100 ms/token** — 29 % of the whole gap. The short K=512 dot is why the FMA path loses.
5. **The QSA class is the biggest class gap** (0.130 ms): our split body + reduce is
   22.1 µs/layer, the official's split-D body + dimension merge is 9.3 µs/layer. Every peer
   uses a tensor-core sparse-attention body and a split/reduce (or in-place KV) schedule; the
   blocker in our tree is the bitwise gate, not the kernel.

---

## 1. Method and honesty rules

Sources, in order of weight:

- **Source code of the engines as served on 2026-12-14** (shallow clones of the live default
  branches): vLLM `60478174f`, SGLang `e644b3ed3`, TensorRT-LLM `e3f4be72e`,
  llama.cpp `f5b4584c7`, ik_llama.cpp `cbccaf356`, FlashInfer `c20253b42`,
  DeepGEMM `09e7d8e7e`, FLA `1f34b8648`. File paths in this document are relative to those trees.
- **The engines' own docs, issues and PRs** (URLs in §7). These carry the published 5090
  numbers; they are *claims*, not measurements I made.
- **The in-world local corpus**: Neroued's published performance pages
  (`~/qwen4/neroued-ninfer/docs/performance/`), Basalt's docs, and our own cycle-1/2/3 records.

Rules applied to the numbers:

- **Non-spec and spec are never mixed.** MTP/DFlash2/NEXTN numbers are in their own table.
- **Quantization is stated.** NVFP4, FP8, Q4_K_XL, IQ3_XXS and EXL3 do not move the same bytes.
- **Context/prompt and output length are stated** where the source states them. Decode at
  1.6 K prompt and 262 K context are not the same measurement.
- **Power is stated** where known (Basalt at 400 W). Our lane's power was not recorded in the
  cycle-2 records; the 5090 is a 575–600 W part.
- Derived numbers are marked "derived" (e.g. vLLM's 1/TPOT).
- The social-media claims (SGLang 512.1 on a 5090, 435.7 on RTX PRO 6000, 104.1 on DGX Spark)
  are labelled as claims; only the 5090 math-heavy peak was independently reproduced (553.9).

---

## 2. The honest comparable table

### 2.1 Non-speculative, 5090-class (the numbers our 314.9 should be compared with)

| Engine | Model / quant | Hardware | Decode tok/s | Conditions | Source |
|---|---|---|---:|---|---|
| **NInfer official** (Neroued) | Qwen4-35B-A3B NVFP4 | RTX 5090 32 GB | **354** | batch 1, no spec, same TEB harness, 1,616-token prompt, 200-token runs | `docs/performance.md`; `plan/latency-q4g64.md` ("both lanes speculative backend none") |
| **ours** (baristahaus/ninfer-gb10) | Qwen4-35B-A3B NVFP4 experts + FP8 dense | RTX 5090 32 GB | **314.9** | same harness and prompt | `docs/performance.md`; `plan/evidence/cycle2-stage-d-report.md` |
| **Basalt** | Qwen4-35B-A3B NVFP4 (A16 decode), int8 dense/KV | RTX 5090 @ 400 W | **313** | `--spec 0`, `--kv int8`, `--ple-io ram`, `--max-context 262144`, 1 request, `bench.sh` 2nd of 2 runs | `basalt/docs/models/qwen4-35b-a3b.md` §Speed |
| **NInferno** | Qwen4-35B-A3B IQ3_XXS | RTX 5090 | **333.9** (chats) / **338.3** (21 K long) | plain, C=1 | `Brontir/NInferno` issue #1557 |
| **llama.cpp** (omarchy recipe) | Qwen4-35B-A3B UD-Q4_K_XL | RTX 5090 desktop | **246.6** short / **209.3** 31.7 K prompt | `./tools/bench`, 262 K ctx, q8_0 KV | `omacom/omarchy-local-ai` PR #218 |
| **llama.cpp** (bloomery) | UD-Q4_K_XL | RTX 5090 | **255.47** at depth 4,096 / **180.23** at 245 K | plain decode, 1 request | `midagedev/bloomery` PR #1348 |
| **llama.cpp** (omarchy 192 K) | UD-Q4_K_XL | RTX 5090 desktop | **271** at 31.7 K prompt | warm page cache | `omacom/omarchy-local-ai` PR #244 |
| **SGLang** | Qwen4-35B-A3B NVFP4 | RTX 5090 32 GB | **195.2** | cc=1, 1,024-token outputs, `none` spec, 9 runs | `sgl-project/sglang` issue #56209 + gist |
| **NInfer official** | Qwen3.6-35B-A3B (same active-bytes class, different model) | RTX 5090 | **338.3** @7.7 K / **298.1** @64 K / **260.6** @130 K / **213.0** @260 K | no spec | `neroued-ninfer/docs/performance/qwen3.6-35b-a3b.md` |

Reading the table: the non-spec 5090 cells span **195.2 (SGLang) to 354 (official)**. Ours
(314.9) and Basalt (313) are at peer parity; the official is 12–13 % ahead of both; SGLang
and llama.cpp are 23–38 % behind on the same model class. NInferno's 333.9 is IQ3_XXS
(≈3.4 bpw), so it moves fewer bytes per token than the NVFP4 rows; it is a useful upper
reference for the class, not a like-for-like NVFP4 cell. The only vLLM 5090 cell found has
MTP3 and a 32.7 K prompt, so it is in the speculative table, not this one.

### 2.2 Speculative (what the published "500 tok/s on a 5090" numbers actually are)

| Engine | Model / quant | Drafter | Decode tok/s | Source |
|---|---|---|---:|---|
| SGLang | Qwen4 NVFP4 | NEXTN 3/1/4 (MTP) | **328.7** mean / 404.4 max | issue #56209 |
| SGLang | Qwen4 NVFP4 | DFlash2 block 8 | **380.1** mean / 553.9 math / 556.7 peak / 622.2 internal batch | issue #56209 + gist |
| SGLang (claim) | Qwen4 NVFP4 | DFlash2 | **512.1** (5090), 435.7 (RTX PRO 6000), 104.1 (DGX Spark) | social post quoted in the gist; only the 5090 math-heavy peak reproduced |
| Basalt | Qwen4 NVFP4 | MTP | **392** conversation / 529 structured / 346 prose | `docs/models/qwen4-35b-a3b.md` |
| Basalt | Qwen4 NVFP4 | DFlash2 | **445** conversation / **1,080** structured / 369 prose | same |
| NInferno | Qwen4 IQ3_XXS | MTP 3 / 4 | **536.5** chats / **647.3** long (depth 4) | issue #1557 |
| NInfer official | Qwen3.6-35B-A3B | MTP3 | **750.6** AIME, 636.5–683.3 reasoning, 465–780 by category | `qwen3.6-35b-a3b.md` |
| vLLM | Qwen4 NVFP4 | MTP3 | **≈253.8** (derived: 1/TPOT 3.940 ms; 32.7 K input, FP8 KV, 106/237 accepted) | PR #71847 |
| vLLM-Moet (EXL3 fork) | Qwen4 EXL3 5.75-d7 | MTP3 | **310.8** (1 M context, prose) | PR #674 |
| TensorFold | Qwen4 NVFP4 | DFlash2 | **≈89** (6-domain mean, 4 K prompts; the drafter did not help here) | issue #8040 |

The delta from non-spec to spec is 1.25–2.2× on every engine that has a drafter. This is the
largest published-number lever in the class, and it is **not** part of the 0.349 ms gap (both
our lane and the official run without speculation; our 35B artifact has no MTP component).

**The 5080/16 GB class.** No credible 5080 cell was found. The NVFP4 pack's experts alone are
~20 GB, so a 16 GB card needs expert offload or paged experts; the only 16 GB-class claim in
the sources is SGLang's "Paged Experts for 16 GB NVIDIA AI GPUs (102 tok/s)" in the same social
post, which was not reproduced and which SGLang marks experimental. This is a memory-placement
problem (Basalt's expert spill, llama.cpp's `--n-cpu-moe`, SGLang's paged experts), not a
decode-kernel comparison.

### 2.3 Data-center context (not 5090-class; for kernel structure only)

| Engine | Model / quant | Hardware | Decode | Source |
|---|---|---|---:|---|
| vLLM | Qwen4-35B-A3B FP8 | B300 | **514** tok/s per request, TPOT 1.91 ms, MTP3, 2.25 accepted/step | `blog.vllm.ai/blog/2026-12-04-qwen4-35b-a3b` |
| TRT-LLM | Qwen4-35B-A3B FP8 | GB300 | **1,047.95** tok/s/user low-latency peak, P90 ITL 0.954 ms, MTP3 | `NVIDIA/TensorRT-LLM` PR #23918 |
| SGLang | Qwen4-35B-A3B FP8 | B300 c64 | +2.3 % E2E from router/quant overlap | SGLang PR #55440 |
| vLLM | Qwen3.8-27B NVFP4 | RTX 5090 | (not found; vLLM's 5090 Qwen4 recipe is the 32 K cell above) | — |

---

## 3. The gap this survey is ranked against

From the cycle-3 capture (`plan/evidence/cycle3-gap-analysis.json`, 198 ours / 199 official
tokens, master `ab3f2881e` vs official `2e8058461`; **C owns the final gap map**, these are the
numbers as of this writing):

| Class | ours union ms | official union ms | gap ms | note |
|---|---:|---:|---:|---|
| QSA | 0.4834 | 0.3531 | **+0.1303** | 100.5 calls ours vs 80.4 official |
| GDN | 0.9399 | 0.8233 | **+0.1166** | `conv_control` 20.46 vs 17.12 µs × 30 |
| MoE | 0.8431 | 0.7349 | **+0.1081** | `vector_down` work 8.23 vs 5.72 µs × 40 |
| HC | 0.5541 | 0.4957 | **+0.0584** | up 4.09 vs 3.60 µs × 80 |
| LM | 0.3073 | 0.3038 | +0.0035 | 305.7 vs 302.3 µs |
| PLE | 0.0351 | 0.0333 | +0.0017 | 42 MB, ~1.2 TB/s |
| MISC+SAMPLING | 0.0098 | 0.0057 | +0.0041 | — |
| **all-kernel union** | **3.1726** | **2.7499** | **+0.4228** | |
| token span | 3.1756 | 2.8265 | **+0.3491** | our gap term 3 µs, official's 77 µs |

The inversion matters: the official's GPU work is 0.423 ms lower, but its inter-token gap is
0.074 ms higher, so the token gap is 0.349. **We already win the launch/scheduler term.** A
cycle-3 plan that only fuses launches cannot close this gap; it must raise per-class kernel
rates. (C's gap map will say whether the official's 77 µs gap is host work, profiler boundary,
or unavoidable; if it is avoidable, matching the official's kernel rates would put us near
363 tok/s, not 354.)

The biggest per-kernel deltas in the capture:

| Kernel | ours µs/call | official µs/call | calls/token | Δ ms/token |
|---|---:|---:|---:|---:|
| `selected_attention_split_fp8` + `reduce_selected_attention_splits` (QSA body+reduce) | 11.22 + 10.89 | `sparse_gqa_split_d` 6.62 + `sparse_gqa_dimension_merge` 2.64 | 10 | **+0.1285** |
| `gdn_conv_control` vs `conv_control` | 20.46 | 17.12 | 30 | **+0.1002** |
| `nvfp4_vector_down` work vs `vector_down` work | 8.23 | 5.72 | 40 | **+0.1004** |
| `nvfp4_vector_down` duration vs `vector_down` | 18.13 | 7.25 | 40 | +0.435 device, mostly overlapped wait |
| `nvfp4_vector_gate` vs `decode_vector_gate` | 11.20 | 11.69 | 40 | −0.019 (we win) |
| `router_vector` + `select_routes` vs `decode_control_shared` + `decode_select` | 2.00 + 2.58 | 3.37 + 4.33 | 40 | −0.125 (we win) |
| `hc_up_stream_mma` vs `up_stream_mma` | 4.09 | 3.60 | 80 | +0.039 |
| `hc_combine_stream_down` vs `combine_stream_down` | 4.21 | 4.05 | 78 | +0.012 |
| `fp8_a16_sliced_k_mma` (grid 32, 30 calls) vs `fp8_a16_split_k_gemv` (40 calls) | 7.81 | 6.48 | 30 (assumed GDN share) | +0.040 |
| `packed_batch` vs `recurrent_batch_update` | 2.94 | 2.75 | 30 | +0.006 |
| `prepare_decode` vs `prepare` | 3.22 | 3.66 | 10 | −0.004 |
| LM head | 305.7 | 302.3 | 1 | +0.003 |

Two things stand out: our **router+select is already 0.125 ms faster** than the official's
control+select, and our **gate is slightly faster**; the MoE gap is almost entirely the down
kernel. The QSA and GDN gaps are body/schedule gaps, not launch gaps.

---

## 4. Per-engine findings

### 4.0 The cross-engine matrix (the brief's questions 2 and 3 in one view)

| Engine | Router → select | Gate/down structure | Shared expert | Quantize placement | Overlap | Attention (QSA / GDN) |
|---|---|---|---|---|---|---|
| **vLLM** | `fused_topk` / `grouped_topk` one kernel; shared ids appended (CUDA) or scored in-kernel (AITER) | modular: permute → W1 → act+requant → W2 → unpermute; optional top-k weight+reduce in the experts or finalize | aux CUDA stream (token threshold) or MK-internal during combine | input quant in `prepare`; SiLU+per-token quant fused (`silu_mul_token_quant`) | PDL chain + CUDA graphs + DBO | FlashInfer sparse / b12x SM120; GDN FLA recurrent + chunk + ReplaySSM |
| **SGLang** | `topk.py`; routing logits can bypass into the MoE kernel (`trtllm_*_moe`, `enable_pdl`) | per backend: DeepGEMM SM120 contiguous, FlashInfer CUTLASS/TRT-LLM, SM120 NVFP4 `mxf4nvf4`; deferred finalize | `alt_stream` + `moe_finalize_shared_gate_all_reduce` (top-k + shared + gate + AR) | pre-quant on a dual stream overlapped with router/shared; in-kernel quant on SM120 | CUDA graphs (decode), dual stream, PDL | QSA indexer (MQA) + `fast_topk` + split-KV/combine + in-place KV; GDN FlashInfer + fused qkvzba+conv |
| **TRT-LLM** | one-launch front: router GEMM + top-k + tables + quant (M≤32); route front above 32 | persistent FC1→act→FC2 engine (unit scheduler, FC2 tickets); tile-8 FC2 warp-specialized | separate (MegaMoE can fuse a single shared expert) | quant in the front; FC1 epilogue quantizes the intermediate | PDL release points (`AFTER_WAIT`, `POOL_SPENT`, `END`) + CUDA graphs | QSA steady-decode metadata, incremental sequence copy, live-width truncation; GDN in-forward snapshots + cached replay |
| **llama.cpp / ik_llama.cpp** | `topk-moe.cu` (separate) | `mul_mat_id` (expert-sorted compact + tile spec) + graph fusion of gate+up+GLU; ik_llama `fused_moe_up_gate` | separate matmuls | weight-only K/IQ; activations per-32 in MMVQ/MMQ | graph exec (no PDL); `mul_mat_id` fallback cannot be graphed | QSA indexer scored with plain ops; GDN `mma` with bf16 hi/lo + fused state copies |
| **Basalt** | window-level routing; 2–8-row row-tagged windows | tensor-core expert tiles with 16-bit activations; segment-aware kernels | separate | A16 decode, FP4 prompt; NVFP4 experts/int8 dense/FP8 HC | one sync per window; graph per composition | segment-aware `gqa_decode_attn_segs` + `dec_gdn_rec_seg`; NVFP4 KV on tensor-core attention |
| **NInfer (official)** | `decode_control_shared` (router + shared gate/up + input quant) → `decode_select` (1 warp) | `decode_vector_gate` + `vector_down` (PackedRowPair MMA, 2 rows/warp; 9-warp down, 8 rows/CTA) | fused into route-0 gate blocks + down epilogue (`initial + routed + β·shared`) | input NVFP4 quant in `decode_control_shared`; A4 quant in the gate epilogue | PDL on router→select→gate→down, HC down→up, HC→GDN; CUDA graphs | QSA split-D `mma_f16` + dimension merge; GDN `conv_control` + packed recurrence; HC 2-launch |
| **FlashInfer** | `trtllm_gen_routing` (from-logits tables) | **MonoMoe**: one persistent kernel for the whole layer (E=256/N=512/K=2048, M≤8); b12x planned variants | shared-expert scale pages in MegaMoE | in-kernel activation quant (b12x / SM120) | persistent kernel + PDL | sparse paged attention (CAKE / prims-ts / b12x SM120) |
| **DeepGEMM** | `bf16_mega_gate` (router GEMM + top-k + quant) | masked grouped GEMM; MegaMoE (dispatch+experts+combine); Mega mHC | MegaMoE can fuse the shared expert | input quant in MegaGate/MegaMoE | PDL (`set_pdl`), persistent | `fp8_fp4_sparse_mqa_logits` (QSA indexer); Mega mHC persistent HC |
| **FLA** | — | — | — | — | — | GDN `chunk_gated_delta_rule` (prefill) + `fused_recurrent_gated_delta_rule` (decode) |

### 4.1 vLLM

**MoE structure.** A *modular kernel*: `prepare` (input quantize + all2all dispatch) →
`experts` (permute, W1 GEMM, activation + requant, W2 GEMM, unpermute, optional top-k
weight+reduce) → `finalize` (combine). Pointer: `docs/design/fused_moe_modular_kernel.md`,
`vllm/model_executor/layers/fused_moe/modular_kernel.py`. The experts box is pluggable:
Triton, CUTLASS FP4/FP8, FlashInfer CUTLASS, **TRT-LLM Gen (FlashInfer)**, **b12x (SM120/121)**,
Marlin, DeepGEMM, HPC, FlashInfer CuTeDSL. The matrix is in `docs/design/moe_kernel_features.md`.

**The marlin/machete lineage.** Marlin MoE is the W4A16 fused-MoE path (SM89–99, `experts/marlin_moe.py`);
Machete is a *linear* mixed-precision kernel in this tree (`kernels/linear/mixed_precision/machete.py`),
not a fused-MoE backend. For Blackwell decode the MoE lineage is Triton → CUTLASS FP4 →
TRT-LLM Gen (FlashInfer) → b12x (SM120/121).

**Router fusion.** `fused_topk` runs softmax/sigmoid + top-k in one CUDA kernel
(`ops.topk_softmax` / `ops.topk_sigmoid`); `grouped_topk` runs grouped top-k + bias + scaling +
renormalization in one kernel. The router factory takes `num_fused_shared_experts`,
`shared_expert_weight`, `has_shared_expert_gate`: on CUDA the shared experts' ids and weights
are appended to the top-k tensors (`fused_topk_bias_router.py`), so the shared expert runs as
extra expert rows instead of a separate GEMM; on ROCm AITER the shared experts are scored
inside the grouped-topk kernel. Pointers: `fused_moe/router/fused_topk_router.py`,
`grouped_topk_router.py`, `router_factory.py`.

**Shared-expert path.** `fused_moe/runner/shared_experts.py` has four orders:
`NO_OVERLAP`, `MK_INTERNAL_OVERLAPPED` (shared experts run during the combine),
`MULTI_STREAM_OVERLAPPED` (shared experts on an aux CUDA stream, gated by
`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`). It uses events, not PDL, for the aux stream.

**Quantize placement.** Input quant is in `prepare`; the activation+requant is fused into the
experts kernel (`silu_mul_token_quant.py` fuses SiLU+mul with per-token FP8 quant;
`prepare_megamoe.py` has Triton kernels for FP8 group, NVFP4 per-token and BF16 input, plus the
top-k repack; `fused_globalize_align_block_size.py` fuses globalize + align-block-size +
count/sort into one launch for DeepEP-v2). `deep_gemm_mega_moe.py` is a fused EP
dispatch+experts+combine kernel with a SwiGLU/SiTU/ReLU2 epilogue and shared-expert scale pages.

**Finalize.** `moe_fused_mul_sum.py` — one CTA per token, sums the top-k weighted expert
outputs, early-returns padding rows; `topk_weight_and_reduce.py` lets the experts kernel or the
finalize own the weight+reduce.

**Overlap.** PDL on the decode chain (blog): combine+norm signals after its own wait, down
loads weights then signals then waits, up loads weights then signals, router prefetches weights
before its wait — "three kernels resident at once". CUDA graphs; DBO (dual batch overlap).

**Attention (hybrid class).** `v1/attention/backends/b12x.py` is a paged causal decoder
backend for **SM120/121** (page 64/128, BF16 or FP8 KV, tile Q≥16, CUDA-graph-safe metadata).
`gdn_attn.py` is the GDN attention backend (metadata builder with spec staging, chunk
metadata). `mamba/gdn/qwen_gdn_linear_attn.py` uses FLA kernels: `chunk_gated_delta_rule` for
prefill, `fused_recurrent_gated_delta_rule_packed_decode` /
`fused_recurrent_gated_delta_rule_replayssm` / `fused_sigmoid_gating_delta_rule_update` for
decode, plus `fused_post_conv_prep` and `fused_gdn_decode_post_conv_mtp`. ReplaySSM
(`ops/gdn_replayssm.py`, `ops/selective_state_update_replayssm_*`) stores a checkpoint plus
(d,k,G) rows for spec decode. `ops/ssu_dispatch.py` plans the ring positions.

**Published 5090 / class numbers.** B300 514 tok/s (MTP3, TPOT 1.91 ms); 5090 NVFP4 recipe
TPOT 3.940 ms with FP8 KV (≈254 tok/s, MTP3, 32.7 K input) and **4.271 ms with NVFP4 KV** —
NVFP4 KV was *slower* on the 5090 in that test. The 5090 needs the RadixArk NVFP4 checkpoint
because the FP8 checkpoint is 39.7 GB.

**Portable.** One-launch routing + input quant (TRT-LLM Gen via FlashInfer); shared experts on
an aux stream as an alternative to our fused shared; the fused finalize; the b12x planned API;
the PDL "signal early, prefetch weights before the wait" ordering; the NVFP4-KV negative result.

### 4.2 SGLang

**MoE structure.** `moe_runner/` with backends: Triton, DeepGEMM (and `deep_gemm_sm120.py`,
which uses a contiguous scatter/gather permute on SM120 because SM120's DeepGEMM grouped GEMM
takes standard-layout activations), FlashInfer CUTLASS (and an SM120 NVFP4 path), FlashInfer
TRT-LLM, Marlin, HPC, AITER. `topk.py` has `TopKOutputFormat.BYPASSED` and `PACKED`: the router
logits can be passed **into** the MoE kernel, which does the routing itself
(`trtllm_fp8_block_scale_moe(routing_logits, routing_bias, …, routing_method_type,
enable_pdl)`); `_can_bypass_trtllm_routing` matches the native selector to the materialized
router's policy. `mega_gate.py` / `mega_moe.py` wrap DeepGEMM's MegaGate/MegaMoE.

**Shared expert + finalize (the Qwen4 path).** `moe/qwen4_decode.py` is a single-token BF16
Qwen4 MoE finalize: shared expert gate and shared experts run on `alt_stream` (or eagerly),
routed experts run with `defer_finalize=True`, then
`fused_all_reduce.push.moe_finalize_shared_gate_all_reduce(...)` applies the top-k weights,
the shared expert, the shared gate and the TP all-reduce in one kernel. It is TP4-only and
guarded on geometry, but the structure — **deferred finalize + shared gate fused into the
reduce** — is the portable part.

**Quantize placement.** Pre-quant on a dual stream overlapped with the router and shared GEMM
(PR #55440, `SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP`), and in-kernel activation quant for the
SM120 NVFP4 MTP kernel (below).

**The SM120 NVFP4 kernel (the most directly portable kernel in this survey).**
`python/sglang/kernels/jit/csrc/gemm/sm120_nvfp4_moe_mtp_mma.cuh` is a hand-written SM120
kernel: `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
with in-kernel activation quantization (`cvt.rn.satfinite.e2m1x2.f32`, `rcp.approx.ftz.f32`,
per-16 E4M3 scale), `cp.async` prefetch into shared with **144 B row padding** to avoid the
ldmatrix 8-way bank conflict, `ldmatrix.x4` loads, and a fused routing/partial epilogue. It is
shape-specialized (the MTP geometry it was written for) and dispatched by `try_nvfp4_moe` for
1–4 rows; the token-count-specialized T=1/4/16/64/1,024/wideM64/M96 variants live in
FlashInfer's `specialized_moe_nvfp4_w4a16_sm120.py`, not in this kernel. This is the exact
instruction-level recipe for an SM120 NVFP4 decode MoE.

**Attention (QSA + GDN).** `attention/qsa/` is a full QSA stack: `config.py` parses the
indexer geometry (4 query / 1 KV head, dim 128, compress ratio 4, budget 2048 → 512 block
top-k); `kernel.py` has `qsa_fast_topk` (fast_topk_v2 for 512/2048 widths, or FlashInfer
`top_k_ragged_transform` with deterministic tie-break and graph-safe ragged rows),
`average_pool_qsa_keys`, and `qwen_sparse_fa3_page_table_triton`; `mqa.py` has TileLang
MQA scoring kernels with key splits; `sparse_attn.py` has the split-KV decode
(`_sparse_gqa_decode_split` writes partial out + LSE, `_sparse_gqa_decode_combine` merges;
`sparse_gqa_decode_splitk_triton` sizes `num_splits` to fill the SMs). PR #55371 adds an
**SM120 in-place KV-pool decode**: it reads the selected KV rows directly through
`req_to_token`, dequantizes FP4 codes in registers, runs split-K online softmax + a merge
kernel, no gather and no scratch; measured +2.8 % step on an RTX PRO 6000 (SM120) and better
relative error than the gather path (0.31–0.40 % max vs 0.42–0.45 %). PR #51976 wires
FlashInfer's `QTokenKvBlockSparsePagedTSWrapper` (prims-ts) for SM100 only.

GDN: `attention/linear/gdn_backend.py` + `linear/kernels/gdn_{triton,cutedsl,flashinfer,flydsl,aiter}.py`;
`fused_qkvzba_causal_conv1d_update_contiguous` fuses the qkv/z/b/a projections, the causal
conv and the gating update into one kernel; `fused_gdn_gating` fuses the gating; packed decode
and ReplaySSM verify are supported. The 5090 recipe uses
`--linear-attn-decode-backend flashinfer` and `--qsa-indexer-dtype fp8_e4m3`.

**Published 5090.** 195.2 baseline / 328.7 MTP / 380.1 DFlash2 (issue #56209, 9 runs, cc=1);
the 5090 recipe keeps all experts on the GPU, offloads the FP8 PLE table to host RAM
(`--ple-offload-embedding`), `--mem-fraction-static 0.90`, 32 K total tokens.

**Portable.** The SM120 `mxf4nvf4` MMA kernel (in-kernel quant, 144 B padding, 2 rows/warp);
the QSA split-KV + combine and the in-place KV-pool decode; `fast_topk`/ragged top-k; the
fused qkvzba+conv+gating; the deferred finalize + shared gate; routing logits passed into the
MoE kernel.

### 4.3 TensorRT-LLM

**MoE backend matrix.** `docs/source/developer-guide/moe-perf-guide.md` lists the
implementations and their SM/quant support. For **SM120/121** the decode path is
`flashinfer.cutedsl.b12x.nvfp4` (priority 1) or `flashinfer.cutedsl.b12x.w4a16_nvfp4`
(priority 2) — i.e. **TRT-LLM on a 5090-class SM120 part runs FlashInfer's b12x CuTe-DSL fused
MoE for decode and CUTLASS NVFP4 grouped GEMM for prefill**. The tcgen05 persistent engines
below are SM100/103/107 only; their *structure* is what ports, not their MMA.

**The decode front (one launch).** `tensorrt_llm/_torch/kernels/blackwell/moe_decode_front.py`:
for M ≤ 32, 512 experts, top-10, one launch does router GEMM + top-k routing + trtllm-gen
pre-routed tables + NVFP4 quantization of the MoE input. PDL rule: before
`griddepcontrol.wait` only static data (router weights, global scale) is read and nothing
global is written; every CTA triggers after a barrier following its last global access. Above
32 tokens, `moe_route_front.py` does routing + tables + quant in one cluster launch;
`dsv4_fused_router_quant.py` does a 2-CTA tcgen05 router GEMM + sqrt-softplus top-k +
NVFP4/MXFP8 quant in one persistent launch while reading hidden states once.

**The persistent engine (one launch for FC1→act→FC2).**
`moe_persistent_engine.py`: a unit is one 128-row weight tile of a segment (≤ n_max rows of one
expert); 2I/128 FC1 units and H/128 FC2 units share one TMA ring. Each CTA takes FC1 units
round-robin, then claims FC2 units as tickets from a pool, each usable once its segment's FC1
counter is complete. One scheduler thread per CTA queues units; the weight loader, activation
loader, MMA warp and two epilogue groups read the queue in order. Call state is
double-buffered by parity (gen/done/ticket pools/segment counters); PDL release points are
`AFTER_WAIT`, `POOL_SPENT`, `END`. `moe_nvfp4_engine.py` uses block-scaled tcgen05 M128 × N
n_max × K64 over the whole K, an FC1 SwiGLU E2m1 epilogue, and `moe_lowm_fc2` for FC2;
`moe_lowm_fc2.py` is a tile-8 FC2 (M 128, N 8, K 64) with warp specialization: warp 0 streams
weights by TMA **before** the PDL wait, warp 1 activations after it, warp 2 issues the MMAs
into two TMEM accumulators, warp 3 L2-prefetches later tiles' weights, warps 4–7 scale,
convert and store; `CTAS_PER_SM = 2`.

**Fusions.** `blockscaled_contiguous_gather_grouped_gemm_act_fusion.py` (gather + grouped GEMM
+ activation), `..._finalize_fusion.py`, `..._swiglu_fusion.py`; the MegaMoE CuteDSL path fuses
dispatch/combine into the expert GEMM over a symmetric heap (threshold:
`activated_tokens_per_rank = 512` on SM100/103 NVFP4 attention-DP decode — below it the fused
path loses to overlapped dispatch/combine).

**Attention (QSA + GDN).** `attention/backends/sparse/qsa/` has steady-decode QSA metadata
preparation and CUDA-graph-friendly buffers; PR #23663 adds incremental changed-sequence copy
and live-width truncation (each with an env kill switch). GDN: `modules/fla/inforward_snapshot.py`
(L−2 in-forward state snapshots), `gdn_metadata.py`, `cached_replay.py`; the Qwen4 GB300
modeling supports BF16/FP8/NVFP4 KV and BF16/FP32 GDN state, and **block-major decode MoE when
the max decode step rows ≤ 16** (`moe_tpb_enabled`, FP8 tp4/tep4).

**Published.** GB300 AgentX low-latency peak **1,047.95 tok/s/user** at P90 ITL 0.954 ms with
MTP3 (PR #23918); mid-concurrency c=16 308.39 tok/s/user; RTX PRO 6000 is the SM120 target.
No 5090 Qwen4 number was found.

**Portable.** The one-launch front (router + top-k + tables + quant, with the "only static data
before the wait" PDL rule); the persistent FC1/FC2 unit scheduler with FC2 tickets; the tile-8
FC2 warp specialization (weights before the wait, activations after, MMA warp, L2 prefetch
warp); the gather+GEMM+activation fusion.

### 4.4 llama.cpp / ik_llama.cpp

**MoE structure.** `ggml_mul_mat_id` with `ggml/src/ggml-cuda/mmid.cu`: an `mm_ids_helper`
kernel builds, per expert, a compacted row list and a `ggml_cuda_mm_id_tile_spec` tile
schedule, then MMQ/MMVQ runs the expert matmuls. `ggml/src/ggml-cuda/fusion.cu` fuses
`MUL_MAT_ID, MUL_MAT_ID, GLU` (gate+up+GLU) and `MUL_MAT_ID, ADD_ID, MUL_MAT_ID, ADD_ID, GLU`
into one kernel when the shapes allow; it also fuses `RMS_NORM, MUL, ROPE, SET_ROWS` and the
GDN state-snapshot copies. `topk-moe.cu` is a fused top-k (softmax/sigmoid/sqrt-softplus,
groups, norm) with one warp per token. ik_llama.cpp adds `fused_moe_up_gate` (default true)
and reuses the shared expert ids across gate/up/down when `n_tokens ≤ 32`.

**Shared expert.** Separate matmuls (`ffn_up_shexp`), not fused into the routed path in
llama.cpp; ik_llama's `fused_moe_up_gate` only fuses gate+up.

**Quantize placement.** Weight-only K-quants/IQ; activations quantized per 32 in MMVQ/MMQ; no
native NVFP4 path. The Qwen4 GGUF packs are UD-Q4_K_XL / IQ3_XXS.

**Attention (Qwen4Exp).** `src/models/qwen4exp.cpp` builds the whole model as a ggml graph:
HC mix/combine are graph ops (`build_hc_mix`, `build_hc_combine`), the QSA indexer is scored
with **plain ops** ("the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it
scores with plain ops"), and the indexer cache is tracked cell-for-cell in
`llama-memory-hybrid-idx`. GDN is `ggml/src/ggml-cuda/gated_delta_net.cu` +
`gated-delta-net-mma.cu`: a bf16 **hi/lo split** matrix representation (error-compensated bf16
emulating fp32), shared-memory state, `mma` for the delta-rule chunks; `fusion.cu` fuses the
recurrent update with the state-snapshot scatter.

**CPU+GPU hybrid.** `--n-cpu-moe N` / `--cpu-moe` keep N layers' expert tensors in CPU memory;
`-ot` overrides per-tensor buffers; `--spec-draft-n-cpu-moe` for the draft. The `mul_mat_id`
fallback path synchronizes the stream, so it cannot be CUDA-graph captured (a real cost for
the offload path).

**Published 5090.** 246.6 short / 209.3 at 31.7 K (omarchy), 255.47 at 4 K / 180.23 at 245 K
(bloomery), 271 at 31.7 K (192 K recipe). All Q4_K_XL, no speculation in the "plain" rows.

**Portable.** The graph-level gate+up+GLU fusion (we already fuse gate+up+SiLU in the gate
kernel); the fused top-k structure (we already have a one-warp select); the GDN hi/lo bf16
trick is a numerics option, not a speed lever; the CPU offload is not relevant to a 32 GB
resident artifact. **llama.cpp's 255 tok/s is achieved without specialized QSA/MoE kernels**,
which shows how much of the class is graph fusion + quantized matmul, not exotic kernels.

### 4.5 Basalt (the closest peer: a from-scratch C++/CUDA engine for sm_120/121)

**What it is.** A local inference engine for Blackwell (sm_120) and GB10/RTX Spark (sm_121),
with Qwen4-35B-A3B support, expert spill to host RAM, and DFlash2/MTP drafters. It is the
closest from-scratch peer: it serves the exact model on the exact GPU and publishes a
non-spec number (NInferno, a separate engine, also does).

**Pack / quant.** NVFP4 routed experts (E2M1 + UE4M3 per 16 + FP32 per matrix, calibrated with
per-expert input statistics and GPTQ error feedback); int8 rows for the dense projections
(attention, GDN, QSA, shared expert, indexer q/k); FP8 (E4M3) rows for the hyper-connections;
IQ4_NL n-gram table; int8 or NVFP4 KV. **Decode runs the experts with 16-bit activations on
the tensor-core tiles (W4A16)**; CPU-computed experts use q8_1 (one scale per 32); prompt
reads ≥ 1,024 tokens use FP4 products. It measured W4A4 as a quality loss (KLD 0.0718 →
0.1074, top-1 93.62 → 92.08 %) and keeps A16 for decode.

**Kernel structure.** "Decode windows" of 2–8 rows (the anchor + drafts) go through the
weights in one pass; `decode_window`, `decode_batch`, `decode_kept`; row-tagged segments with
per-row positions/tokens; segment-aware shared kernels `gqa_decode_attn_segs` and
`dec_gdn_rec_seg`; graph cache keyed by composition; one sync. NVFP4 KV is Hadamard-rotated
E2M1 with E4M3 per 16 and runs on the tensor-core attention for verify/batch windows; streamed
KV uses a fused decode prelude with PDL-linked parallel resolve blocks.

**Published 5090 (400 W, int8 KV, `--ple-io ram`, 262 K context, 1 request, 2nd of 2 runs).**

| Test | no spec | MTP | DFlash2 |
|---|---:|---:|---:|
| Conversation | **313** | 392 | 445 |
| Structured | **313** | 529 | 1,080 |
| Prose | **313** | 346 | 369 |

NVFP4 KV (opt-in): conversation 540, structured 1,177, prose 403 (default drafter); deep decode
128 K/500 K/1 M 422/377/291. Cold prompt read 128 K 31.6 K tok/s.

**Portable.** The row-tagged window kernels (the path to spec decode and batch on one kernel
set); the A16-vs-A4 quality trade (a quality lever, not a speed one); the PLE-from-SSD/RAM
placement; and, most importantly, the **313 tok/s parity datapoint** that frames our 314.9.

### 4.6 NInfer (the official) — the reference structure

The official is the bar and the direct blueprint. Its decode structure from the fresh capture
and the source:

| Stage | Kernel | Grid × block | µs/call | What it does |
|---|---|---|---:|---|
| router+shared+quant | `decode_control_shared` (`h2048_shared.cu`) | 154 × 160 | 3.37 | BF16 control dot (256 experts) interleaved with FP8-A16 shared gate/up rows (one row per warp, pairs of gate/up per group), input NVFP4 quant in block 0; triggers dependents at entry |
| select | `decode_select` | 1 × 32 | 4.33 (2.96 wait + 1.37 work) | PDL wait, one warp selects top-k with fixed indices |
| routed gate | `decode_vector_gate` (`h2048_small_batch.cuh`) | 510 × 256 | 11.69 | `PackedRowPair` NVFP4 MMA, 2 rows per warp, shared rows fused into route-0 blocks, A4 quant in the epilogue |
| routed down | `vector_down` (`h2048_small_batch.cuh`) | 256 × 288 | 7.25 (1.53 wait + 5.72 work) | 9 warps (8 compute + 1 shared), 8 rows per CTA, `PackedRowPair` NVFP4 MMA, writes `initial + routed + β·shared` |
| QSA body | `sparse_gqa_split_d` (`rtx5090/split_d.cuh`) | grid 2×32, block 128 | 6.62 | tensor-core split-D (`mma_f16`, `ldmatrix`), online softmax, split over the selection |
| QSA merge | `sparse_gqa_dimension_merge` | 64 × 128 | 2.64 | merges the D/split partials |
| QSA prepare | `prepare_kernel` | 6 × 128 | 3.66 | page-table/selection prepare |
| QSA indexer | `indexer_select_all` / `indexer_idle` | 1 × 256 / 1 × 1 | 1.07 / 0.51 | indexer scoring and idle rows |
| GDN input | `conv_control_kernel` | 768 × 256 | 17.12 | FP8 qkv/z + causal conv + state publish + a/b control dot + g/beta gating, one SIMT kernel |
| GDN recurrence | `recurrent_batch_update` | grid 32×8, block 32 | 2.75 | packed recurrence |
| GDN projection | `fp8_a16_split_k_gemv` | 512 × 512 | 6.48 | split-K FP8 GEMV |
| HC | `combine_stream_down` / `up_stream_mma` | 170 × 256 / 256 × 256 | 4.05 / 3.60 | two-launch HC block, PDL |

Its docs (`docs/performance/qwen3.6-35b-a3b.md`, `qwen3.8-flash-next.md`) publish 338.3 tok/s
no-spec on a 5090 for the Qwen3.6-35B class, and 70.0 tok/s MTP3 on GB10 for the 125B class;
the Qwen4 35B number is our measured 354.

**Portable.** The official's own kernels are the most direct port targets (they are in our
fork's family tree): the `PackedRowPair` MMA down, the split-D QSA body + dimension merge, the
`decode_control_shared` router+shared+quant fusion, the 9-warp down with a shared warp.

### 4.7 Kernel libraries

**FlashInfer.**

- **MonoMoe** (`docs/design_docs/monomoe_kernel.md`, `flashinfer/fused_moe/monomoe.py`) is the
  single most relevant kernel design in the survey: **one persistent kernel per MoE layer**,
  routing → up (+SiLU+requant) → down → weighted combine, for **E=256, N=512, K=2048, M ≤ 8,
  block-FP8, SM90**. The design doc gives the whole recipe: 128 blocks × 384 threads (12 warps: 8 calc
  warps, 4 prefetch warps — warp 8 lane 0 is the TMA launcher), one block per SM, phase role changes, no grid barriers,
  sentinel-in-data handoff between up and down (per-expert granularity), arrival-flag handoff
  to the writeback, double-buffered by launch parity, deferred epilogue, inter-expert TMA
  lookahead, routing tables built by one warp. This is the exact geometry of our model and the
  best blueprint for a monokernel; the MMA is WGMMA (SM90), so the SM120 port replaces it with
  `mma.sync...mxf4nvf4` (as SGLang's SM120 kernel does).
- **b12x** (`flashinfer/b12x_blockscaled.py`, `flashinfer/fused_moe/specialized_moe_nvfp4_w4a16_sm120.py`,
  vLLM's `fused_moe/b12x.py`) is the SM120/121 NVFP4/W4A16 path: a *planned* API
  (`plan_execution(num_tokens, topk, …)`, `bind`, `run`), token-count-specialized variants
  (T=1, 4, 16, 64, 1,024, wideM64/M96), per-variant workspaces, and a cross-backend
  "shootout" autotuner. The specialized W4A16 kernel consumes the checkpoint layout in place
  (no repack): `w1 uint8 [E, I, H/2]`, `w1_scale e4m3 [E, I, H/16]` row-major unswizzled,
  `w1_alpha fp32 [E]`.
- **trtllm-gen routing** (`fused_moe/trtllm_gen_routing.py`) produces the top-k ids/weights plus
  the permutation/bookkeeping tensors the fused MoE kernels consume, in one launch, from raw
  logits; `fused_routing_dsv3.py` is the grouped top-k + bias variant (SM100/103/107 for the
  Cake path, SM120/121 for the default path).

**DeepGEMM.** `README.md` and the kernel tree: `m_grouped_fp8/fp4_gemm_nt_masked` (masked
grouped GEMM for decode MoE), `bf16_mega_gate` (router GEMM + top-k + quant, one persistent
launch), `sm100_mega_mhc_inference.cuh` (**persistent HyperConnection**: mix, down, norm, up,
injection in one launch, TMA-native layouts, split barriers, "norm receives one arrival only
after X1 stores and statistics are committed"), `fp8_fp4_sparse_mqa_logits` (QSA indexer),
`set_pdl`. SM90/SM100 only; the structures port, the tcgen05 MMA does not.

**FLA.** `fla/ops/gated_delta_rule/fused_recurrent.py` is the reference GDN decode kernel
(one program per (V-block, KV head); state `[BK, BV]` in registers/shared, per-token q/k/v/g/β
loop, online update), and `chunk.py` is the prefill kernel. vLLM and SGLang both use this
family.

---

## 5. The portable kernel-idea list, ranked by relevance to the 0.349 ms gap

The rank is the measured class gap (C's capture) × the portability of the idea. "Expected" is
the class-gap share the idea can plausibly address, not a measured result.

| # | Idea | Target (measured gap) | Engines / pointers | Expected | Port cost | Numerics risk |
|---|---|---|---|---|---|---|
| 1 | **QSA tensor-core split-D body + dimension merge** (or split-KV + combine, or in-place KV-pool decode) | QSA **0.130 ms**; body 11.22→6.62, reduce 10.89→2.64 µs/layer | official `sparse_gqa/split_d.cuh` + `merge.cuh`; SGLang `attention/qsa/sparse_attn.py` + PR #55371; vLLM FlashInfer sparse/b12x attention; TRT-LLM QSA steady-decode | 0.10–0.13 ms | M | reduction order changes; official ships it at 91.3; our D3 draw was 90.3 (p=0.0136) → needs the ≥12-trial protocol |
| 2 | **MoE down on the NVFP4 MMA** (2 rows/warp, 8-row CTA, dedicated shared warp) | MoE **0.108 ms**; down work 8.23→5.72 µs × 40 = **0.100 ms** | official `PackedRowPair` + `vector_down` (`h2048_small_batch.cuh`); TRT-LLM `moe_lowm_fc2` (tile-8 FC2); SGLang SM120 `sm120_nvfp4_moe_mtp_mma.cuh`; vLLM cutlass/b12x; Basalt tensor-core tiles | 0.08–0.10 ms | M | down accumulation order changes (MMA vs float FMA); the official's own kernel is the proof it meets the bar |
| 3 | **GDN input block + projection** (fused qkvzba + conv + gating; packed/split-K GEMV) | GDN **0.117 ms**; `conv_control` 20.46→17.12 × 30 = 0.100; projection 7.81→6.48 × 30 = 0.040 | SGLang `fused_qkvzba_causal_conv1d_update_contiguous`, `fused_gdn_gating`; vLLM `fused_post_conv_prep`, `fused_recurrent_gated_delta_rule_packed_decode`; FlashInfer GDN; official `conv_control_kernel` | 0.05–0.10 ms | M | conv/gating boundaries; diff the official's `conv_control` against ours first (same grid/block, 3.34 µs apart) |
| 4 | **HC up/combine persistent or better-scheduled** | HC **0.058 ms**; up 4.09→3.60 × 80 = 0.039; combine 4.21→4.05 × 78 = 0.012 | DeepGEMM `sm100_mega_mhc_inference.cuh` (persistent HC, TMA-native, split barriers); vLLM PDL chain ("up loads weights, signals, waits"); official `up_stream_mma` | 0.03–0.05 ms | M–H | mix/norm boundary; the official's up is the same kernel family, so the gap is schedule/tile, not algebra |
| 5 | **One-launch router + select (+ input quant)** | MoE front; our router+select is already 4.58 vs official 7.70 µs, so the standalone value is small; removes the select's 0.92 µs wait and is a prerequisite for #6 | TRT-LLM `moe_decode_front.py`, `moe_route_front.py`, `dsv4_fused_router_quant.py`; FlashInfer `trtllm_gen_routing.py`; SGLang `topk.py` bypassed/packed; MonoMoe Phase 1/2 | 0.01–0.02 ms | M | selection order/tie-break must be preserved (official ties break to the lower expert index) |
| 6 | **Monolithic/persistent MoE kernel** (routing → up → act+quant → down → combine, one launch) | MoE **0.108 ms** + the in-chain waits (device sum 1.36 vs union 0.84) | FlashInfer MonoMoe design doc (E=256/N=512/K=2048/BS≤8); TRT-LLM `moe_persistent_engine.py`; SGLang `mega_moe.py`; vLLM AMD `--monokernel` (−22 %/decode step at C=1 on MI350X) | 0.08–0.15 ms | H | whole-chain accumulation order; pair with #2; the vLLM AMD monokernel's −22 % is the value signal |
| 7 | **Shared-expert placement / deferred finalize** | small; our down already writes `initial + routed + β·shared`; the peer structure moves shared to an aux stream and the top-k reduce to a finalize | SGLang `qwen4_decode.py` (`moe_finalize_shared_gate_all_reduce`); vLLM `moe_fused_mul_sum.py`, `topk_weight_and_reduce.py`, `shared_experts.py`; TRT-LLM `..._finalize_fusion.py` | 0.00–0.02 ms | S–M | shared path's BF16 boundaries; only worth it if the down is restructured (#2/#6) |
| 8 | **QSA indexer/prepare: incremental metadata + live-width launch** | part of QSA 0.130; our prepare is already 3.22 vs 3.66 µs, so the value is in the body (#1), not the prepare | TRT-LLM QSA steady-decode (incremental changed-sequence copy, live-width truncation); SGLang `qsa_fast_topk` / `top_k_ragged_transform` | 0.00–0.01 ms | S | deterministic ties; graph-safe ragged top-k |
| 9 | **W4A16 vs W4A4 activation format** | no speed gain (Basalt 313 vs ours 314.9); a quality lever (Basalt W4A4 KLD 0.0718→0.1074, top-1 −1.5 pts) | Basalt `docs/precision/qwen4-35b-a3b.md`; vLLM/SGLang NVFP4 W4A4 | 0 speed | S | quality improves; bytes unchanged (weights dominate) |
| 10 | **Spec-decode window kernels** (row-tagged 2–8-row windows; DFlash2/MTP) | not in the 0.349 ms gap; the largest published-number lever (1.25–2.2×) | Basalt `docs/architecture/batching.md` (`decode_window`, `gqa_decode_attn_segs`, `dec_gdn_rec_seg`); SGLang DFlash2; vLLM MTP graph (#58449); NInferno MTP depth | 1.25–2.2× | H (artifact + kernels) | new numerics; the 35B artifact has no MTP component |
| 11 | **KV format / indexer cache** (NVFP4 KV, FP8 indexer) | low for the gap; long-context/memory lever | vLLM NVFP4 KV (slower on 5090: TPOT 4.271 vs 3.940 ms); SGLang `--qsa-indexer-dtype fp8_e4m3`; Basalt `--kv nvfp4` | 0 for 1.6 K decode | S–M | NVFP4 KV is quality-visible (+0.004–0.008 KLD in Basalt) |
| 12 | **Load-time weight packing / pre-swizzle / planned variants** | enabler, no direct per-token gain | SGLang ExpertPack; vLLM b12x prepared plans; TRT-LLM weight prep; FlashInfer `prepare_weights` | 0 | S | none (load-time) |

### 5.1 Why #1 (QSA) is the top lever

Our QSA class is 0.483 ms vs the official's 0.353. The per-layer arithmetic:

- ours: `selected_attention_split_fp8` 11.22 + `reduce_selected_attention_splits` 10.89 =
  **22.11 µs/layer**;
- official: `sparse_gqa_split_d` 6.62 + `sparse_gqa_dimension_merge` 2.64 = **9.26 µs/layer**;
- difference 12.85 µs × 10 QSA layers = **0.1285 ms/token** — 37 % of the token gap.

The official's body is tensor-core (`mma_f16`, `ldmatrix_x2`, online softmax) and its merge is
4.1× faster than our reduce (2.64 vs 10.89 µs). The portable structures are in three places:
the official's `split_d.cuh` + `merge.cuh` (direct port), SGLang's split-KV + combine and
in-place KV-pool decode (the SM120 variant is the closest to our 5090), and vLLM's
FlashInfer sparse/b12x attention. The blocker is our **bitwise gate**: the official ships a
different reduction order and scores 91.3; our D3 parallel merge drew 90.3 (p = 0.0136) and
was rejected. The cycle-3 plan should decide explicitly whether the QSA body is gated by
bitwise equality (then it cannot move) or by the statistical score gate with the
pre-registered ≥12-trials-per-lane protocol (then it can). The peers' evidence — the official
ships split/merge, SGLang's in-place decode is *more* accurate than the gather path — says the
reduction-order change is not inherently a quality loss.

### 5.2 Why #2 (the down) is the top MoE lever

The down kernel is a short-K dot: K = 512 (intermediate), 8 experts, 2,048 output rows. Our
`nvfp4_vector_down` (grid 512 × 256, `Rows=4`, 8 warps) dequantizes NVFP4 codes to float and
does 16 FP32 FMAs per lane group, then a warp reduce. The official's `vector_down` (grid
256 × 288, `Rows=8`, 9 warps) uses `PackedRowPair`: each lane quad supplies a disjoint K64
segment, the eight diagonal MMA outputs are the partial dots of **two weight rows** with one
activation, then a 3-step `shfl_xor` (4, 9, 18) reduce. The MMA instruction is already in our tree (`common::mma_nvfp4_e4m3`, used by the
multi-token grouped path); the token-1 vector down does not use it. The difference is the
tiling and the short-K reduction. The measured effect is 8.23 → 5.72 µs of work
(740 → 1,049 GB/s), 0.100 ms/token.
The same structure is what TRT-LLM's tile-8 FC2, SGLang's SM120 `mxf4nvf4` kernel, vLLM's
CUTLASS/b12x FC2 and Basalt's tensor-core tiles all use. The numerics change is the down's
accumulation order; the official's own kernel is the proof it meets the bar.

### 5.3 Why #3 (GDN) is the sleeper

The GDN class gap (0.117 ms) was previously believed to be ~0.034 ms ("official parity is
1.14 µs × 30"). The fresh capture says the `conv_control` kernel is **3.34 µs/call** slower
(20.46 vs 17.12, same 768 × 256 grid) and the projection GEMV is 1.33 µs slower (7.81 vs
6.48), i.e. 0.100 + 0.040 ms. The earlier occupancy experiment (4 CTAs/SM, 92→64 registers)
changed the isolated block time but not the in-model time, so the lever is not occupancy. The
peer structures: SGLang's `fused_qkvzba_causal_conv1d_update_contiguous` fuses the four
projections + conv + gating into one kernel (ours already fuses qkv/z + conv + a/b control, so
the difference is the schedule/body); vLLM's `fused_post_conv_prep` and packed recurrent decode;
FlashInfer's GDN decode. The first step is a direct diff of the official's `conv_control_kernel`
against ours (they are the same fusion on the same grid) to find the 3.34 µs.

### 5.4 Why #6 (monokernel) has the highest ceiling

The MoE chain's device sum is 1.36 ms but its union is 0.84 ms: 0.52 ms of the device time is
dependency wait inside the kernels. A monokernel does not remove the dependency; it removes
the **global intermediate** and lets the down of expert *e* start when expert *e*'s up rows are
published (MonoMoe's sentinel handoff), instead of after the whole gate grid. The value signal
is vLLM's AMD `--monokernel`: **−22 % per decode step at concurrency 1** on MI350X, with the
same "persistent launch for small decode steps" structure. The cost is high (the whole chain in
one kernel, per-expert scheduling, workspace/parity state) and the numerics are the whole
chain's order. The lower-cost path is #2 first (the down alone is 0.100 ms), then #6.

### 5.5 What does not port

- **Framework plumbing**: vLLM's modular prepare/finalize, SGLang's token dispatcher, TRT-LLM's
  all2all/EP communication, DeepEP, MegaMoE's symmetric-heap dispatch. Our engine is
  single-GPU; only the kernel-side ideas (quantize placement, tables, finalize) matter.
- **tcgen05 / WGMMA code**: TRT-LLM's persistent engines and DeepGEMM's Mega kernels are
  SM90/SM100. SM120 (RTX 50) uses `mma.sync...mxf4nvf4.block_scale` (SGLang's SM120 kernel is
  the concrete example); the *schedules* port, the MMA fragments do not.
- **Triton/CuTeDSL implementations**: vLLM's Triton kernels, FlashInfer's CuTe-DSL kernels,
  SGLang's TileLang MQA. The structures port; the code is a reference, not a drop-in.
- **ROCm/AITER paths**: vLLM's AITER topk/shared fusion, SGLang's AITER FlyDSL kernels,
  vLLM's AMD monokernel. The AMD monokernel is a *value signal* for #6, not a kernel to port.
- **Spec-decode artifacts**: MTP/DFlash2 drafters are model components, not kernels; the
  row-tagged window kernels (Basalt) are the kernel side of that lever.
- **Serving-layer features**: prefix caching, radix trees, paged experts, KV offload, PLE
  host-memory placement. Relevant to the product, not to the 0.349 ms decode gap.

---

## 6. Cross-cutting findings

1. **Tensor cores for the decode MoE are universal.** Official `PackedRowPair` NVFP4 MMA,
   TRT-LLM tcgen05 / tile-8 FC2, SGLang SM120 `mxf4nvf4`, vLLM CUTLASS/trtllm/b12x, Basalt
   tensor-core tiles, FlashInfer b12x. Our decode path's gate uses MMA for the multi-token
   case but the **token-1 vector down is CUDA-core**; that is the single clearest structural
   difference from every peer.
2. **The bitwise gate is stricter than the peers' quality gate.** The official ships a
   split-D + merge QSA and a different down accumulation order and scores 91.3; SGLang's
   in-place QSA is *more* accurate than the gather path. Our cycle-2 protocol requires
   bit-identical outputs for kernel changes and a ≥12-trial score campaign for numerics-visible
   ones. The QSA/down/HC levers are all numerics-visible; the cycle-3 plan must budget the
   statistical gate or the top three levers cannot land.
3. **The launch-gap inversion.** We are already 0.074 ms better than the official on the
   inter-token gap. Further launch fusion (CUDA graphs, PDL, one-launch fronts) has little
   headroom; the gap is per-class kernel work. This is the opposite of the cycle-1/2 intuition
   and should be stated in the cycle-3 plan.
4. **The spec-decode elephant.** Every peer's headline 5090 number is speculative (SGLang
   380, Basalt 445, NInferno 647, official 750 on the Qwen3.6 class). The 0.349 ms gap is
   non-spec; closing it gets us to 354, but the published-number competition is at 1.25–2.2×
   that. The 35B artifact's missing MTP/DFlash component is the largest strategic gap, not a
   kernel gap.
5. **The A16/A4 trade.** Basalt keeps 16-bit activations for decode because W4A4 costs ~0.036
   KLD and 1.5 top-1 points; NInfer (official and ours) uses A4 and still scores ≥ 91.3.
   A4 is not buying speed on this model (Basalt 313 at A16 ≈ ours 314.9 at A4); it is a
   quality/speed trade, not a free win.
6. **Routed scaling lives in the router output, not a separate epilogue.** vLLM's
   `grouped_topk` takes `routed_scaling_factor`; SGLang's top-k config carries it into the
   MoE kernel; TRT-LLM's route front writes the scaled BF16 weights. Qwen4-35B-A3B has no
   routed scaling factor in its config, so the official's `decode_select` writes the
   renormalized softmax coefficients only (and the shared gate `sigmoid(scores[E])`); the
   structure matters for DeepSeek-style peers, not as a lever on this model.
7. **Negative results worth not repeating.** vLLM measured NVFP4 KV *slower* than FP8 KV on
   the 5090 (TPOT 4.271 vs 3.940 ms); TRT-LLM's fused MegaMoE loses below 512 activated
   tokens/rank; llama.cpp's `mul_mat_id` fallback cannot be graph-captured; SGLang's
   `main` rejects FP8 QSA on SM120 before PR #55371 (an enablement bug, not a kernel idea).

---

## 7. Pointers

### vLLM (tree `60478174f`)

- `docs/design/fused_moe_modular_kernel.md`; `docs/design/moe_kernel_features.md`;
  `docs/features/quantization/b12x.md`
- `vllm/model_executor/layers/fused_moe/{modular_kernel.py,fused_moe.py,b12x.py,moe_align_block_size.py,moe_fused_mul_sum.py,topk_weight_and_reduce.py,silu_mul_token_quant.py,fused_globalize_align_block_size.py,deep_gemm_mega_moe.py,prepare_megamoe.py}`
- `.../fused_moe/router/{fused_topk_router.py,grouped_topk_router.py,router_factory.py}`
- `.../fused_moe/runner/shared_experts.py`
- `.../fused_moe/experts/{trtllm_nvfp4_moe.py,cutlass_moe.py,marlin_moe.py,flashinfer_b12x_moe.py}`
- `vllm/v1/attention/backends/{b12x.py,gdn_attn.py,linear_attn.py}`
- `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`;
  `.../mamba/ops/{gdn_replayssm.py,ssu_dispatch.py,causal_conv1d.py}`
- Blog: <https://blog.vllm.ai/blog/2026-12-04-qwen4-35b-a3b>; recipe:
  <https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B>
- PRs: #58449 (MTP draft steps in one graph), #66792 (sampling masks split across programs),
  #71847 (Qwen4 NVFP4 on one 5090), #72244 (5090 verify, 498 K), #56177 (shared GPU expert
  pool for NVFP4 Marlin)

### SGLang (tree `e644b3ed3`)

- `python/sglang/srt/layers/moe/moe_runner/{runner.py,deep_gemm.py,deep_gemm_sm120.py,flashinfer_cutlass.py,flashinfer_trtllm.py,triton.py,marlin.py,hpc_ops.py}`
- `python/sglang/srt/layers/moe/{topk.py,qwen4_decode.py,mega_gate.py,mega_moe.py,expert_pack.py}`
- `python/sglang/kernels/jit/csrc/gemm/sm120_nvfp4_moe_mtp_mma.cuh` (SM120 `mxf4nvf4` kernel)
- `python/sglang/srt/layers/attention/qsa/{config.py,kernel.py,sparse_attn.py,mqa.py,qsa_indexer.py,fused_kv.py}`
- `python/sglang/srt/layers/attention/linear/gdn_backend.py`;
  `.../linear/kernels/gdn_{triton,cutedsl,flashinfer,flydsl}.py`;
  `.../attention/hybrid_linear_attn_backend.py`
- Docs: `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`;
  `docs/src/snippets/configs/Qwen/qwen4.jsx`
- Issue #56209 (5090 NVFP4 baseline/MTP/DFlash2, 195.2/328.7/380.1) and its gist
  <https://gist.github.com/instax-dutta/e5674d88ac1e9d2a7783233f68aa26f0>
- PRs: #55182 (Qwen4 day-0), #55371 (SM120 in-place QSA KV pool, +2.8 % step), #55440
  (router/quant overlap, +2.3 % E2E at c64), #51976 (prims-ts sparse decode)

### TensorRT-LLM (tree `e3f4be72e`)

- `docs/source/developer-guide/moe-perf-guide.md` (backend matrix; SM120/121 =
  `flashinfer.cutedsl.b12x.nvfp4` decode + CUTLASS NVFP4 prefill)
- `tensorrt_llm/_torch/kernels/blackwell/{moe_decode_front.py,moe_route_front.py,moe_persistent_engine.py,moe_nvfp4_engine.py,moe_lowm_fc2.py,moe_router_gemm.py}`
- `tensorrt_llm/_torch/moe/kernels/blackwell/{blockscaled_contiguous_gather_grouped_gemm_act_fusion.py,blockscaled_contiguous_grouped_gemm_finalize_fusion.py,blockscaled_contiguous_grouped_gemm_swiglu_fusion.py,dsv4_fused_router_quant.py}`
- `cpp/tensorrt_llm/kernels/moe/cutlass/` (TMA warp-specialized launchers, fp4/fp8 mixed
  input), `cpp/tensorrt_llm/kernels/moe/cuteDsl/`,
  `cpp/tensorrt_llm/kernels/moe/communication/` (megaMoePrepare, alltoall, allreduce fusion),
  `cpp/tensorrt_llm/kernels/marlin/marlin_nvfp4_moe_gemm.cu`,
  `cpp/tensorrt_llm/kernels/llama4MinLatencyKernels/llama4MinLatencyMoEOp.cu`
- PRs: #23389 (Qwen4-35B-A3B modeling v2 on GB300), #23663 (Qwen3.8-Flash-Next NVFP4
  Blackwell MoE + QSA/GDN runtime), #23918 (GB300 P/D, 1,047.95 tok/s/user), #23714
  (deep_gemm GroupedWithOffset scheduler)

### llama.cpp / ik_llama.cpp (trees `f5b4584c7` / `cbccaf356`)

- `ggml/src/ggml-cuda/{mmid.cu,mmid.cuh,fusion.cu,topk-moe.cu,gated_delta_net.cu,gated-delta-net-mma.cu}`
- `src/models/qwen4exp.cpp`; `src/llama-memory-hybrid-idx.cpp`; `common/arg.cpp`
  (`--n-cpu-moe`, `-ot`)
- ik_llama.cpp: `src/llama-build-context.cpp` (`fused_moe_up_gate`, shared ids, `n_tokens ≤ 32`)

### Basalt

- `docs/models/qwen4-35b-a3b.md` (313/392/445; A16 decode; PLE SSD/RAM; KV formats)
- `docs/precision/qwen4-35b-a3b.md` (W4A4 vs A16 KLD)
- `docs/architecture/batching.md` (row-tagged windows, `decode_window`/`decode_batch`,
  `gqa_decode_attn_segs`, `dec_gdn_rec_seg`)
- PRs: `jesdga95/basalt` #2511 (VMM KV COW); `goodmai/basalt` #1333 (zero-copy MoE expert
  slab offload); `sybil-solutions/local-ai-registry` #674 (EXL3 vLLM-Moet 310.8)

### NInfer (official)

- `docs/performance/qwen3.6-35b-a3b.md` (5090 no-spec 338.3/298.1/260.6/213.0; MTP3
  750.6/636.5/683.3; corpus 649.8; saturation 642.5)
- `docs/performance/qwen3.8-flash-next.md` (GB10 MTP0 28.4 / MTP3 70.0 tok/s; dual Spark)
- `src/ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_shared.cu`
  (`decode_control_shared`, `decode_select`)
- `.../rtx5090/h2048_small_batch.cuh` (`PackedRowPair`, `vector_gate`, `vector_down`)
- `.../rtx5090/h2048_activation.cuh` (fused SiLU·up → NVFP4 quant)
- `src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/{split_d.cuh,merge.cuh,launch.cu}`
- Our records: `docs/performance.md`; `plan/nvfp4-scope.md`;
  `plan/evidence/cycle3-gap-analysis.json`; `plan/evidence/cycle2-stage-d-report.md`

### Source URLs for the numbers table

- SGLang 5090 cells: <https://github.com/sgl-project/sglang/issues/56209>;
  report <https://gist.github.com/instax-dutta/e5674d88ac1e9d2a7783233f68aa26f0>
- vLLM 5090 cell: <https://github.com/vllm-project/vllm/pull/71847> (and #72244)
- Basalt 5090 cells: <https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md>
- NInferno 5090 cells: <https://github.com/Brontir/NInferno/issues/1557>
- llama.cpp 5090 cells: <https://github.com/omacom/omarchy-local-ai/pull/218>,
  <https://github.com/midagedev/bloomery/pull/1348>,
  <https://github.com/omacom/omarchy-local-ai/pull/244>
- TensorFold 5090 cell: <https://github.com/ashhart/TensorFold/issues/8040>
- vLLM-Moet EXL3 5090 cell: <https://github.com/sybil-solutions/local-ai-registry/pull/674>
- vLLM B300 cell: <https://blog.vllm.ai/blog/2026-12-04-qwen4-35b-a3b>
- TRT-LLM GB300 cell: <https://github.com/NVIDIA/TensorRT-LLM/pull/23918>
- Official 5090 cells: `~/qwen4/neroued-ninfer/docs/performance/qwen3.6-35b-a3b.md`,
  `qwen3.8-flash-next.md`; our 314.9 and the official 354: `docs/performance.md`,
  `plan/latency-q4g64.md`, `plan/nvfp4-scope.md`
- Model config: <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json>
- SGLang Qwen4 recipe: <https://github.com/sgl-project/sglang/blob/main/docs/src/snippets/configs/Qwen/qwen4.jsx>
- vLLM Qwen4 recipe: <https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B>

### Kernel libraries

- FlashInfer: `docs/design_docs/monomoe_kernel.md`;
  `flashinfer/fused_moe/{monomoe.py,specialized_moe_nvfp4_w4a16_sm120.py,trtllm_gen_routing.py,fused_routing_dsv3.py,api.py}`;
  `docs/design_docs/flashinfer_moe_api.md`; `flashinfer/b12x_blockscaled.py`
- DeepGEMM: `README.md`; `deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh`,
  `sm100_mega_mhc_inference.cuh`; `deep_gemm/__init__.py` (`m_grouped_*_masked`,
  `fp8_fp4_sparse_mqa_logits`, `mega_mhc`, `bf16_mega_gate`, `set_pdl`)
- FLA: `fla/ops/gated_delta_rule/{fused_recurrent.py,chunk.py}`

---

## 8. What I did not verify / open questions

1. **I did not run any other engine.** All numbers are the engines' published or user-reported
   figures. The 5090 cells differ in prompt length, output length, quantization, KV dtype,
   power and measurement harness; they are a class comparison, not a controlled A/B.
2. **C's gap capture is in progress.** The per-class numbers in §3 are from
   `cycle3-gap-analysis.json` as of 2026-12-14; C owns the final decomposition and may re-map
   kernels between classes (e.g. the 40-call `fp8_a16_split_k_gemv` in the official could be
   GDN + QSA projections). The rankings use the class gaps, which are robust to that mapping.
3. **The official's 77 µs inter-token gap is unexplained.** If it is host work (sampling,
   grammar, PLE gather) that our engine does inside the union, then matching the official's
   kernel rates would over-deliver (≈363 tok/s). C's gap map should resolve this.
4. **No 5090 TRT-LLM number exists** in the sources found; TRT-LLM's SM120 path is FlashInfer
   b12x, so its 5090 behaviour should be inferred from b12x, not from the tcgen05 engines.
5. **The vLLM 5090 number is not non-spec.** It is TPOT with MTP3 at 32.7 K input; a clean
   non-spec vLLM 5090 cell was not found.
6. **The official's down-kernel rate claim needs a source check.** Our earlier note said the
   official's 5.72 µs was "a bf16 fma dot"; the current official source's `PackedRowPair` uses
   `mma_nvfp4_e4m3`. The 5.72 µs is consistent with the MMA path. If the official's binary is
   older than the source, the structure may differ; C's capture is from the official binary
   `2e8058461`, and the source at that revision should be checked before porting.
7. **The QSA merge numerics.** The official's split-D + merge scores 91.3; our D3 draw was
   90.3. Whether the difference is the merge tree, the gate handling, or score churn is not
   settled; it needs the ≥12-trial protocol, not another 3-trial draw.
