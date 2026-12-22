# KERNEL REVIEW — Qwen4-35B-A3B Flash-Next kernel set (master `09117ba7d`)
> **CORRECTION (2026-12-17):** this review ran on the dsv41.tf4 weights (a fleet endpoint), NOT the 1214 snapshot — the endpoint was still serving TF4 when this agent ran. The findings stand as a dsv41f-family review (the anchors are checkable); the 1214-specific review re-runs when the twoFive install serves it.


Reviewer: DSv41F 1214, model line `PI_PROVIDER=dsv41.tf29`, `PI_MODEL=DeepSeek-V4.1-Flash-EXL3`,
`PI_REASONING_LEVEL=max`. Date 2026-12-17.

Corpus read: worktree `~/qwen4/ninfer-gb10/wt-krev` at `09117ba7d` (detached HEAD; `git rev-parse`
= `09117ba7dfe77907e24dd6e90b698d599ebeeff8`). Read whole: `docs/designs/qwen4-on-q38fn.md`,
`docs/performance.md`, `plan/evidence/cycle5-basalt-study.md`, `cycle5-prefill-report.md` +
`-metrics.md`, `cycle5-toolrow-report.md`, `cycle5-tr2-report.md`, the cycle-4 stage-2/2c reports,
and the kernel source named below. No product code changed; no GPU run; no push or merge.

The tool-row/tr2 branches (`f95bdbaee`, `7eaef2dbd`) are **not** in master `09117ba7d`. Where a
finding is already fixed on a branch, it is labelled **pending branch** and the merge hazard is
called out.

---

## 0. Bottom line

The decode chain is in good shape. The MoE decode chain is near official parity (GPU-busy union
0.743 ms vs 0.731 ms; down 5.83 vs 5.72 µs), the GDN `conv_control` body is at the reference's rate
inside its PDL acquire, and the QSA decode prepare/projection fusion is bitwise and close to the
official's class time. The rejected-lever ledger is respected below.

The real problems are four:

1. **The residual prefill non-determinism is almost certainly the cuBLAS PLE route** — the only
   non-deterministic-by-contract kernel left in the prefill path, and the env probe was not a clean
   test because `Bf16GemmContext` overrides the workspace with `cublasSetWorkspace(nullptr, 0)` and
   never disables atomics. Fixing it is small and would unblock every future bitwise prefill gate.
2. **The HC down→up PDL edge uses the bare `cudaGridDependencySynchronize()`** — the exact form
   `core/pdl.cuh` says can return without an acquire and race the producer's L2 flush. The 7200-run
   stress is evidence of low incidence, not of a safe memory model.
3. **Master still ships two correctness/performance class boundaries**: the extent-zero constrained
   round (134 tok/s tool row; branch has 382–437) and the MoE decode/verify class boundary plus the
   width-8 shared-expert cliff. The tr2 branch closes the MoE boundary but is based on pre-cycle-5
   master and its policy diff would revert the cycle-5 non-atomic down product if merged naively.
4. **The remaining prefill gap is unpriced, and two concrete prefill wastes dominate the long-context
   path**: QSA selection workspace is `O(chunk × max_context)` (~4.1 GB at 15,616 × 262,144, which
   also caps the auto-fit chunk), and the prefill score kernel uses only 4 of the 16 MMA query rows
   (4× redundant key loads and MMA). The first is bitwise-preserving; the second can also be made
   bitwise-preserving.

Ranked list below. Impact × confidence is the ranking key; "derived" means my arithmetic from the
code/measured numbers, not a new measurement.

---

## 1. Ranked findings

| # | Axis | Finding | Anchor | Value / impact | Conf. |
|---|---|---|---|---|---|
| 1 | correctness | Residual prefill non-determinism: cuBLAS PLE BF16 projections at layer 1 | `src/ops/linear/bf16/bf16_cublas.cpp:25-31,49-52`; `src/ops/linear/projection/linear.cpp:246-263`; `src/ops/launcher/flash_next_ple.cu:374-375`; `src/models/qwen4_35b_a3b/impl/load_plan.cpp:375,379,547`; `text_context_impl.h:1463-1464` | Makes prefill run-to-run and chunk bitwise (if sole source); blocks every future bitwise prefill gate; removes the 18–25 % rel-L2 noise | **H** |
| 2 | correctness / perf | Extent-zero constrained round still on master | `program_impl.h:13187-13195`, `13226-13236`; `dflash_impl.h:367-414` | Tool-row class 134 tok/s vs 382–437 on `feat/cycle5-toolrow` (`f95bdbaee`/`7eaef2dbd`); Basalt 688 | **H** |
| 3 | correctness / perf / merge | MoE decode↔verify class boundary and width-8 cliff on master; tr2 closes it but conflicts with cycle 5 | `nvfp4_h2048_policy.h:32,37-41,47-52`; `route.cu:195-226`; `shared.cu:107-122,126-162,220-227`; `bf16_dispatch.cpp:51-53`; `hyperconnection.cu:674-680,784-791` | k=0 transparency residual; k=5→7 width-8 cliff +3.3 ms (+1.66 ms/row); tr2 n=24 TEB PASS and op bitwise, but naive merge reverts cycle-5 down product and drops PDL | **H** |
| 4 | correctness | HC down→up bare PDL acquire is unsafe by the tree's own memory model | `src/ops/linear/projection/fp8/fp8_hc_stream.cuh:266,300-308`; `src/core/pdl.cuh:44-54`; `fp8_flash_next.cu:218-225` | Silent stale-read race on a timing edge; restoring fence costs 0.83 % decode (0.0264 ms/token) | **H** |
| 5 | memory / prefill | QSA prefill selection workspace is `O(chunk × max_context)`: ~4.1 GB at 15,616 × 262,144; budget-caps auto-fit | `flash_next_qsa.cu:1414-1441,1926-1932`; `layouts_impl.h:367,473,489,628`; `startup.cpp:353-397` | ~4.1 GB reserved and ~3.96 GB written at the last 253K chunk; caps chunk size and KV budget; windowing is bitwise-preserving | **H** |
| 6 | prefill perf | QSA prefill score kernel wastes 12 of 16 MMA query rows | `flash_next_qsa.cu:253-291,335-388,1942-1952` | 4× redundant key loads and MMA per token; at 253K prompt score ≈640 TFLOP/chunk vs MoE ≈258 TFLOP (derived); 4-token packing is bitwise-preserving | **H** |
| 7 | spec-decode perf | DFlash2 draft head projects all 248,320 rows to logits then runs a 5-block `column_topk`; no fused `linear_topk` profile for 248320×2048 | `dflash2_impl.h:172-180`; `column_topk.cu:46-99,130-135`; `linear/topk/dispatch.cpp:8-20`; `workspace.h:15-18` | ~509 MB FP8 head read per round + 2.5–3.5 MB logits + underfilled top-k (5–7 CTAs, thread-0 serial merge); fused/draft-vocab route saves ~0.3–0.5 ms/round (derived, cf. Basalt S6) | **H** |
| 8 | spec-decode perf | DFlash2 round is one graph with host synchronize; PLE host mailbox is on the critical path; no draft/verify overlap | `dflash_impl.h:367-495`; `program_impl.h:13272-13286`; `text_context_impl.h:1427-1437`; `ple_stage.cpp:94-128`; `flash_next_ple_stage.cu:67-84` | Fixed round cost 6.3 ms vs Basalt 4.03 ms; PLE mailbox and sync account for a large part (Basalt S2/P5); split graph + deferred commit + emit-in-shadow | **M–H** |
| 9 | correctness / contract | Remaining decode↔verify kernel-class boundaries: QSA `query_gate` GEMV vs sliced-K, QSA split count 64 vs 32, HC fused vs unfused, PLE value 2048×2048 | `flash_next_qsa.cu:1465-1479,1583-1596,1132-1139`; `hyperconnection.cu:674-680,784-791`; `bf16_dispatch.cpp:48-51` | k=0 transparency cannot be exact; unconstrained first divergence 13–125 tokens (tr2 report §2.2) | **H** |
| 10 | spec-decode perf | DFlash2 draft MLP Q8 SwiGLU uses a 64-token MMA tile for 6–8 tokens | `linear/swiglu/q8/shapes/n12288_k2048.cu:9-10`; `dflash2_impl.h:154-159`; compare `n34816_k5120.cu:18-46` | 8–10.7× wasted MMA/activation staging for 5 layers per round; port the small-T sliced-K ladder (derived ~0.1–0.2 ms/round) | **H** |
| 11 | prefill perf / evidence | Remaining 2.4× prefill gap is unpriced; 5090 MoE prefill launch ignores tuning/cache/deeper stages; 35B dense FP8 is A16-only widened BF16 MMA | `rtx5090/launch.cu:26-47`; `compute.cuh:34-46`; `fp8_a16_mma.cuh:109-124,185-190`; `fp8_shapes` 35B files e.g. `n8192_k2048.cu:20,23`; `dense_fp8.py:1-30` | 8K total ≈46 TFLOP in 0.519 s ≈89 TFLOPS vs official ≈214 TFLOPS (derived); no kernel-level prefill profile exists | **M** |
| 12 | correctness / contract | DFlash2 width-8 cliff: shared-expert switch at `tokens < 8` is the only MoE class switch between verify widths 6 and 8; causal sliding window also special-cases `tokens == 8` | `nvfp4_h2048_policy.h:40-41`; `shared.cu:107-122,126-162,220-227`; `sliding_window/plan.cpp:78-82` | k=5→7 verify cliff +3.3 ms/round; tr2 moves shared to Vector through 16 | **M–H** |
| 13 | spec-decode correctness | B>1 DFlash2 draft proposal loses acceptance; verify/PLE are lane-correct at B=2 | `dflash2_impl.h:67-165,192-199`; `cycle4-stage2c-report.md §7` | B=2 unconstrained lane-2 A 0.192/0.465 vs solo 1.333/2.316; TEB is B=1 so hidden; no battery coverage | **M** |
| 14 | structure / capture | Graph-capture and diagnostic traps; missing `end_round` on DFlash error path; 5 s spin deadline | `flash_next_qsa.cu:1658-1691,1697-1710,1864-1884,2069-2123`; `hyperconnection.cu:423-490,623,747`; `dflash2_impl.h:185-191`; `program_impl.h:13342-13352` vs `13129-13140`; `flash_next_ple_stage.cu:67-84`; `text_context_impl.h:1430` | Diagnostics can invalidate capture or bake env topology; worker stays active after failed DFlash round; 5 s GPU stall on stalled host | **H** |
| 15 | prefill perf (minor) | DFlash2 prefill context append projects every chunk column then slices last 2,048; PLE prefill gather is synchronous on the submit thread; QSA append/compress are two launches | `dflash_impl.h:133-160`; `text_prefill_impl.h:22-30`; `text_context_impl.h:1743-1756`; `flash_next_qsa.cu:1723-1760` | 3.9–7.6× wasted feature/context projection per prefill chunk with DFlash2; PLE gather blocks submit; append+compress fusion saves one launch/layer | **M** |
| 16 | structure debt | Hardcoded geometries/magic constants, duplicate kernels, test gaps | `nvfp4_h2048_policy.h:25,40`; `flash_next_qsa.cu:62-68,1117-1150`; `flash_next_gdn.cu:35-60`; `config.h:132,145`; `startup.cpp:358-361`; `test_block_scaled_h2048.cpp:420-470`; see §5 | Drift risk (tr2 conflict is the first bite); new 27B/122B variants need many edits; key paths lack bitwise tests | **H** |

---

## 2. Correctness risks in detail

### 2.1 The residual prefill non-determinism is the cuBLAS PLE route (finding 1)

What the evidence says: two fresh processes at the same chunk differ by ~18–25 % rel-L2 in logits;
the same happens at 2K prompts; the atomic MoE down removal did not remove it; the h2048 MoE op is
graph-bitwise; `CUBLAS_WORKSPACE_CONFIG=:4096:8` did not fix it. The ordinary decode captures also
differ because prefill state (KV/GDN/PLE) carries into decode.

Code audit of the prefill path found exactly one kernel family with no bitwise-reproducibility
contract: cuBLAS.

- The 35B speed artifact has BF16 PLE projections at **layer 1 only**:
  `src/models/qwen4_35b_a3b/impl/load_plan.cpp:375` (`key_proj` 8192×2048 BF16),
  `:379` (`value_proj` 2048×2048 BF16), `:547` (`target.has_ple = layer == 1`).
- Prefill calls `Variant::flash_next_ple(..., bf16_gemm_)` at
  `src/models/qwen3_8_flash_next/impl/runtime/text_context_impl.h:1463-1464`, and the op calls
  `linear(embedding, weights.key_projection, key, stream, bf16_gemm)` and the same for `value` at
  `src/ops/launcher/flash_next_ple.cu:374-375`.
- `linear()` routes any BF16 weight with `tokens >= 49` to the vendor backend:
  `src/ops/linear/projection/linear.cpp:246-263`, threshold `include/ninfer/ops/linear.h:17`.
  Every prefill chunk is ≥128 tokens (alignment in `config.h:142`), so both PLE GEMMs run on
  cuBLAS on every chunk.
- `src/ops/linear/bf16/bf16_cublas.cpp:25-31` creates the handle with `CUBLAS_TENSOR_OP_MATH` and
  calls **`cublasSetWorkspace(handle, nullptr, 0)`**, then `:49-52` calls `cublasGemmEx` with
  `CUBLAS_GEMM_DEFAULT_TENSOR_OP`. It never calls `cublasSetAtomicsMode(CUBLAS_ATOMICS_NOT_ALLOWED)`.
  The env probe was therefore not a clean determinism test: the explicit workspace override and
  default algorithm/atomics policy remain. cuBLAS does not promise bitwise reproducibility for
  default GEMM algorithms.

All other prefill kernels I read have fixed reduction trees and no atomics on the output path:
QSA prefill scoring/selection (`flash_next_qsa.cu`), GDN chunked recurrence (`prepare.cu`,
`recurrence.cu`), HC FP8 mix (`hyperconnection.cu`, `fp8_hc_stream.cuh`), PLE gate/norm/conv
(`flash_next_ple.cu`), MoE grouped MMA + combine (`compute.cuh`, `output.cuh`; oracle 104/104
graph-bitwise), dense FP8 A16 MMA (`fp8_a16_mma.cuh`), RMSNorm/rope/elementwise. Routing and
grouping use atomics only for slot placement/histogram sums; output is invariant to the placement
and the routing kernels are deterministic.

**Recommendation.** Pass `nullptr` for `bf16_gemm` in the PLE path (or remove the vendor route for
these two shapes). Both shapes are already registered deterministic BF16 kernels:
`NINFER_BF16_MMA(8192, 2048)` and `NINFER_BF16_MMA(2048, 2048)` in
`src/ops/linear/bf16/flash_next/bf16_gemm_mma.cu` (and `bf16_dispatch.cpp:47-55` sends
`t > 16` to `launch_bf16_mma`). Alternatively, if cuBLAS must stay, set
`cublasSetAtomicsMode(CUBLAS_ATOMICS_NOT_ALLOWED)`, stop overriding the workspace, and re-run the
two-process probe. The decisive test is a two-process bitwise run after removing the vendor route;
if a residual remains, the next probe is to dump layer-1 hidden/PLE outputs across two runs and
bisect the first differing kernel.

Impact: correctness/evidence blocker; removes the 18–25 % noise and lets the chunk-bitwise gate be
evaluated. Performance impact of the fix is small: PLE runs once per chunk; key 8192×2048 is
~524 GFLOP at 15,616 tokens (derived), a few ms in a ~1 s chunk.

### 2.2 HC down→up bare PDL acquire (finding 4)

`hc_up_stream_mma_kernel` is the consumer of the HC down grid. Its default template is
`Fence = false` (`src/ops/linear/projection/fp8/fp8_hc_stream.cuh:266`), and its acquire is the
bare call at `:304`:

```cpp
cudaGridDependencySynchronize();
if constexpr (Fence) { if (tid == 0) __threadfence(); }
__syncthreads();
```

`src/core/pdl.cuh:44-54` states the problem explicitly: `griddepcontrol.wait` blocks only while the
producer is still in flight; when the producer completed before the consumer reaches the wait, the
wait returns without an acquire and the consumer's first reads race the producer's L2 flush. The
tree's own safe helper `pdl::wait_for_dependencies()` adds `__threadfence()` for exactly this case.
The HC down producer is short (170 CTAs, ~4 µs) and the up consumer stages weights before waiting;
the "producer already finished" timing is not exotic.

The Stage-D stress (`plan/evidence/cycle2d-hc-up-race-results.txt`, 7200 runs across two producer
shapes and the hoisted-acquire control) found 0 mismatches, which lowers the observed incidence but
does not repair the memory-model hole. The shipped comment at `fp8_flash_next.cu:218-221` says the
fence costs 0.31 µs per call (Stage-D lever 0.0264 ms/token = 0.83 % decode).

**Recommendation.** Ship `Fence = true` (or use `pdl::wait_for_dependencies()`) for the HC up edge.
Accept the ~0.83 % decode cost unless a memory-model argument proves the bare wait sufficient on
sm_120a/121a; do not rely on stress alone. Audit the other PDL acquires in the tree for the same
pattern: the MoE vector gate/down (`compute.cuh:466-468,514-516`) and GDN `conv_control`
(`flash_next_gdn_conv.cuh:160-162`) use a per-CTA fence (thread 0 waits + `__threadfence()` +
barrier) rather than a bare wait; that form is the accepted Stage-2/3 pattern but is not the same
as `pdl::wait_for_dependencies()` (per-thread fence). Consolidating all acquires behind one helper
would reduce the chance of another bare-wait regression.

### 2.3 Extent-zero constrained round still on master (finding 2)

`ProgramImplCore::decode_dflash_batch` forces constrained rows to extent zero in two places:

- `src/models/qwen3_8_flash_next/impl/runtime/program_impl.h:13187-13195`
- `:13226-13236` (`proposal_extents = extent`, `target_valid_columns = extent + 1`)

A constrained row therefore still launches the full width-(k+1) graph (draft proposal, verify,
PLE stage, egress) but commits one token. That is the measured 134 tok/s tool-row class (cycle-4
reconciliation §3; cycle-5 toolrow report §1). The fix is already implemented on
`feat/cycle5-toolrow` (`f95bdbaee`, re-gated at `7eaef2dbd`): the row proposes at normal width, the
Engine builds per-column grammar masks from the live draft prefix, and the Program re-runs the
accept for constrained rows only (`refine_masked_dflash_round`, `fill_round_masks`). That branch
measured 382–384 tok/s on TEB and 437.2 on the 8-prompt tool shape, with the constrained 48-token
stream bitwise identical and the n=24 TEB gate passing (`92.087` vs base `92.107`, Δ −0.020,
CI [−0.848, +0.808]).

Master `09117ba7d` does not contain that branch. The branch was cut from `2b4da5d90`, so it must be
rebased onto master (cycle-5 prefill changed `text_context_impl.h`, `diagnostics.h`, `startup.cpp`
and MoE kernels; the toolrow branch touches `program_impl.h`, `engine_core.h`, `program.h`,
`api_impl.h`, `round_state.h`, `speculative_accept.h`, accept kernels). Merge order matters: land
toolrow (after rebase) before tr2, and rebase tr2 on top.

### 2.4 MoE class boundaries and the width-8 cliff (findings 3 and 12)

Master policy (`src/ops/moe/nvfp4_h2048_policy.h`):

- `.vector = tokens == 1` (`:32`): width-1 decode is W4A16 vector; width-2..128 verify is grouped
  A4 (`grouped_mma`). This is the k=0 transparency residual (cycle-4 stage-2c §4).
- `.shared_algorithm = tokens < 8 ? Vector : Mma` (`:40-41`): width 1..7 uses the vector shared
  expert; width 8+ uses `shared_mma`.
- Router: `Vector` at `tokens == 1`, `Mma` at `>=47`, `TokenTile` in between (`:47-52`).
- Select: `tokens == 1` uses the fixed-indices bitonic sort with `SelectAcquire::PerCta`
  (`src/ops/moe/kernels/cuda/routing/route.cu:218-226`); verify uses the insertion path with
  `PerThread`.
- BF16 linear: `t == 1` goes to the decode GEMV before the small-T path
  (`src/ops/linear/bf16/flash_next/bf16_dispatch.cpp:51-53`); the 2048×2048 PLE value projection
  keeps its own `t == 1 ? decode : mma` special case (`:51`).
- HC decode: `tokens == 1` FP8 down/up takes the two-launch fused block
  (`src/ops/launcher/hyperconnection.cu:674-680` for mix, `:784-791` for combine_mix); verify uses
  the unfused `combine_grouped_rmsnorm_kernel` + `launch_fp8_hc_down_silu` + linear up. The fused
  block's own comments admit the projection accumulation order differs from the unfused route
  (`fp8_hc_stream.cuh:1-30`).

The **width-8 cliff** (k=5→7 round 7.44 → 10.75 ms, +1.66 ms/row) lands exactly on the only MoE
class switch between verify width 6 and width 8: the shared expert changes from Vector to Mma at
`tokens == 8`. `shared_mma` is a poor fit for 8 tokens: grid 16 gate + 32 down CTAs of 128 threads,
a 32-token tile (`shared.cu:220-227`), and a **synchronous** weight-load loop inside each K
iteration (`shared.cu:107-122`, called at `:161`), so 40 layers pay sequential global-load latency
at low occupancy. The other candidate, `causal_sliding_window_attention`'s special
`tokens == 8 && batch == 1` narrow-key plan (`src/ops/softmax_attention/sliding_window/plan.cpp:80-82`),
is a real topology change but is much smaller in FLOP/byte terms. The tr2 branch moves the shared
expert to Vector for `tokens <= 16`, which removes this cliff; measure the shared-expert time at
tokens 6 and 8 to confirm the attribution.

The tr2 branch (`7eaef2dbd`) sets `.vector = tokens <= 16`, `.shared_algorithm = tokens <= 16 ?
Vector : Mma`, router `TokenTile` for `tokens < 47`, one select path at every width, and extends the
BF16 small-T exact path to T=1. It measured router/layer-0 MoE bitwise between width 1 and width 6,
constrained 48-token stream bitwise, TEB n=24 `92.087` vs `92.107` (Δ −0.020, CI includes 0), and
tool-row speed 476.7 / 404.8 tok/s. Two hazards:

1. **Merge conflict with cycle 5.** tr2 was cut from `2b4da5d90`. Its `nvfp4_h2048_policy.h` diff
   sets `.atomic_output = tokens >= 128` and removes `.bf16_pairs` — merging that file as-is
   reverts cycle-5's deterministic non-atomic down product and breaks the 1.18× op gain / graph
   bitwise oracle. Rebase and resolve the policy to keep **both**: `.vector = tokens <= 16`,
   `.atomic_output = false`, `.bf16_pairs = tokens > 128`, `.shared_algorithm = tokens <= 16 ?
   Vector : Mma`, router TokenTile for `tokens < 47`. Re-run the h2048 oracle (it now must pass
   with the combined policy at all widths) and the prefill op A/B.
2. **Non-spec decode cost.** tr2's report records CLI non-spec decode 307.4 tok/s, ~5 % below the
   ~325 lane, because T=1 no longer uses the fixed-indices select (the comment at `route.cu:218-222`
   measured 3.69 → 1.66 µs/call) and the BF16 small-T T=1 path replaces GEMV. tr2 also sets
   `.programmatic = false` (`nvfp4_h2048_policy.h` diff), dropping the router→select PDL edge.
   The PerThread acquire in `select_routes` is safe with `programmatic = true`; restore the edge
   and measure before accepting the full 5 % cost. The score gate is the priority, but the 336
   tok/s target is not helped by an unmeasured PDL removal.

### 2.5 Remaining decode↔verify class boundaries (finding 9)

Even after tr2, the following classes differ between width-1 decode and multi-column verify, so the
k=0 transparency contract cannot be exact and the unconstrained stream diverges (tr2 report §2.2:
first diff 13–125 tokens):

- **QSA `query_gate`**: T=1 FP8 takes `launch_fp8_query_gate_decode` (GEMV) at
  `flash_next_qsa.cu:1465-1474`; T>1 takes `linear()` FP8 sliced-K MMA at `:1477-1478` (and the
  fused decode projection set is gated on `tokens == 1`, `:1583-1596`). The narrow projections
  (key/value/index_query/index_key) share the sliced-K schedule at T=1 and T>1, so they are
  bitwise; query_gate is the odd one out.
- **QSA decode attention split count**: `decode_attention_splits()` (`flash_next_qsa.cu:1132-1139`)
  returns 64 for tokens=1 (base programs 2) and 32 for tokens=2..8 (base programs 4..16). The
  split-reduce kernel sums splits serially in split order (`:1290-1340`), so column 0 of a width-6
  verify is a different reduction tree from a width-1 decode.
- **HC fused vs unfused**: T=1 fused two-launch block vs T>1 unfused path; comments say only the
  two projection accumulations change order, but that is enough to move a BF16 boundary.
- **PLE value projection**: 2048×2048 keeps `t == 1 ? launch_bf16_decode : launch_bf16_mma`
  (`bf16_dispatch.cpp:51`); tr2 fixes the flash-next key projection but explicitly leaves this
  special case. Add a small-T instantiation for 2048×2048 (T=1 included) or route both through
  the same MMA path if the PLE transform must be bitwise across widths.

Recommendation: decide the contract. If bitwise decode/verify transparency is required, close the
cheap boundaries first (PLE value small-T; QSA query_gate T=1 sliced-K; QSA split count fixed for
T<=16) and treat HC fused vs unfused as the expensive one (the fused block saved 1.031 → 0.627 ms
HC class; reverting it costs far more than the transparency gain). If the statistical contract is
accepted (current TEB protocol), document these four boundaries as the exact residual list so a
future k=0 failure is not re-litigated.

### 2.6 B>1 DFlash2 draft acceptance collapse (finding 13)

Cycle-4 stage-2c §7 records that at B=2 the verify is lane-symmetric and PLE staging is per-lane
correct, but the unconstrained second lane's acceptance collapses (A 0.192/0.465 vs solo
1.333/2.316). The TEB campaign is B=1, so this is invisible to the score gate, and the battery has
no B>1 draft-acceptance case. The draft path to inspect is `dflash2_impl.h:67-165` (dynamic-conv
branches, `linear_split`, `causal_sliding_window_attention` with `state_destinations`) and
`candidate_selector_path` (`candidate_path/launch.cu` lattice route for steps >4). Concrete probe:
dump the draft proposal at B=2 and compare lane 2 against the same request run solo; then compare
each layer's prepared/K/V/attention/MLP against a B=1 reference. This is a correctness/test gap,
not a shipped B=1 failure.

### 2.7 Graph-capture and diagnostic traps (finding 14)

- `flash_next_qsa.cu` has maintainer dump blocks at `:1658-1691`, `:1697-1710`, `:1864-1884`,
  `:2069-2087`, `:2090-2105`, `:2107-2123` that call `cudaMemcpyAsync` and
  `cudaStreamSynchronize` without checking `cudaStreamIsCapturing`. If `NINFER_MTP_DUMP` is set and
  the parity window is armed during capture, capture is invalidated. `diagnostics.h:35-44` shows the
  right pattern (explicitly throw when capturing).
- `dflash2_impl.h:185-191` reads `NINFER_DFLASH2_BYPASS` inside the captured round and enqueues a
  `cudaMemsetAsync`; the captured graph topology therefore depends on the host env at capture time,
  and toggling the env before replay silently has no effect. Gate it off during capture or make it
  a compile-time diagnostic.
- `decode_dflash_batch`'s catch block (`program_impl.h:13342-13352`) does not call
  `ple_gather_stage->end_round()`, unlike the MTP catch (`:13129-13140`, line `:13137`). After a
  failed DFlash submit, the gather thread stays active and polls the mailbox every 5 µs until the
  next `begin_round()` or destructor. Add `end_round()` to the DFlash catch.
- `flash_next_ple_stage.cu:67-84` spins on the GPU for up to `5 s` (`text_context_impl.h:1430`).
  The deadline avoids a hang, but a stalled host blocks the stream for 5 s and then the layer copies
  stale staging before `check()` throws. Consider a much shorter deadline or an event-based wait;
  the late flag is checked only after the round's device synchronize.

---

## 3. Missed optimizations

### 3.1 QSA prefill selection workspace is `O(chunk × max_context)` (finding 5)

`qsa_workspace_capacity_bytes` (`flash_next_qsa.cu:1414-1441`) sizes:

- `selection = tokens * (groups * 4 + 512 * 4) + hierarchy`, with
  `groups = ceil(max_context / 4)`.
- At `tokens = 15,616`, `max_context = 262,144`: `groups = 65,536`;
  `selection = 15,616 * (262,144 + 2,048) = 4,125,622,272 B ≈ 4.13 GB` (derived). Plus BF16
  workspace `15,616 * 27,264 * 2 ≈ 0.85 GB` and indices `15,616 * 2,051 * 4 ≈ 0.13 GB`:
  total ≈ **5.1 GB** reserved per QSA workspace.
- At runtime the scores tensor is `workspace.alloc(DType::FP32, {score_stride, tokens})`
  (`:1932`) with `score_stride = envelope.max_visible_keys / 4` for prefill (`:1926-1928`). On the
  last chunk of a 253K prompt (`visible ≈ 253,390`, `group_extent ≈ 63,347`), scores alone are
  `15,616 * 63,347 * 4 ≈ 3.96 GB` (derived).
- `layouts_impl.h:367,473,489,628` sizes the workspace with `plan.capacity` (max context), and the
  auto-fit binary search (`startup.cpp:363-372`) prices the planner's minimum reservation against
  the post-weights budget. The QSA workspace is therefore a direct cap on the auto-fit chunk and on
  the KV budget; the 15,616 result in the cycle-5 metrics (`auto_fit: 15616` in the jsonl) is
  consistent with a budget-bound chunk.

**Recommendation.** Window the score/select stages over query tokens (e.g. 256- or 512-token
windows; selection is independent per token) or stream group tiles. Score/selection per token is
unchanged, so this is bitwise-preserving. At 15,616 tokens a 256-token window reduces the score slab
from ~3.96 GB to ~65 MB (63,347 × 256 × 4), allowing a larger auto-fit chunk and freeing ~4 GB of
budget at 262K context. Also consider whether `selection` should use `min(tokens, window)` in the
capacity formula.

### 3.2 QSA prefill score kernel wastes 12 of 16 MMA rows (finding 6)

`score_groups_mma_kernel` (`flash_next_qsa.cu:253-391`) is launched as
`dim3(score_blocks, tokens)` (`:1942-1952`), one token per `blockIdx.y`. Inside:

- `kScoreRows = 16`, `kScoreColumns = 64`, block 64 threads (2 warps);
- the query load loop (`:277-288`) loads rows `0..3` only (`row < kIndexHeads`) and zeroes rows
  `4..15`;
- the epilogue (`:369-388`) uses only `accumulator[nt][0..1]` and sums rows `gid < 4` via
  `shfl_down` 4 and 8; rows 4–15 of the 16×8 MMA are discarded.

So each token block pays 16 rows of MMA and 16 rows of query staging for 4 live rows, and each
block loads its own 64-group key tiles. Packing **4 query tokens × 4 index heads** into the 16 MMA
rows and sharing each key tile across those 4 tokens cuts blocks by 4×, key loads by 4× and MMA by
4×. The per-token head-sum order can be kept identical (rows 0–3, 4–7, 8–11, 12–15 summed with the
same shfl tree), so the scores are bitwise identical. Grid becomes
`dim3(score_blocks, ceil(tokens/4))`; query staging loads 16 rows of 4 tokens instead of 16 rows of
1 token.

Derived value: at 253K prompt, `group_extent ≈ 63,347` groups, `ceil(63347/64) = 990` key tiles per
token; each tile is `16 * 64 * 128 * 2 = 262,144` FLOP (only 65,536 useful), so
`15,616 * 990 * 262,144 ≈ 4.05 TFLOP` per QSA layer, ×10 layers ≈ **40 TFLOP per 15.6K-token chunk**
and ≈640 TFLOP for the 253K prompt. At the measured 20 s prefill that is ~32 TFLOPS average for the
score kernel, versus ~12.9 TFLOPS for the MoE (derived). At 8K prompt the score kernel is much
smaller (~0.65 TFLOP total), so this is primarily a 16K/32K/253K lever, with a smaller 8K gain.
The 4× packing should cut the score term close to 4× (minus staging overhead); the exact end-to-end
gain needs a profile (finding 11).

### 3.3 DFlash2 draft head and `column_topk` (finding 7)

`dflash2_impl.h:172-180` allocates BF16 logits `{248320, mask_columns}` and calls
`ops::linear(proposal_hidden, output_head, logits)` then `ops::column_topk`. Two corrections to the
record:

- The artifact's `lm_head.weight` is **FP8 row-scaled**, not BF16: `tools/convert/qwen4_35b_a3b/dense_fp8.py:22-30,112-116`
  includes `lm_head.weight` in the re-encoded set and keeps its Use `A16Only`; the conversion json
  reports `lm_head.weight` `relative_rms_error = 0.0264`. `model.cpp:518` binds it natively, so the
  draft head reads ~**508.6 MB** of FP8 codes + scales per round, not 1.0 GB BF16. The comment at
  `dflash2_impl.h:174` ("BF16 draft head") is wrong.
- There is no fused `linear_topk` profile for 248320×2048: `src/ops/linear/topk/dispatch.cpp:8-20`
  hard-codes `kLinearTopKHidden = 5120` and only Q8Full/Fp8Full/Q4Mapped; the 35B head is 2048 and
  the op throws. The fallback materializes 248,320×5 BF16 logits (2.48 MB) and runs
  `column_topk_kernel` (`column_topk.cu:46-99`) with **one 256-thread block per column** (5 blocks
  for k=5, 7 for k=7 on 170 SMs), where thread 0 serially merges 32×16 = 512 candidates.

**Recommendation.** Add an FP8 `linear_topk` profile for 248320×2048 (or generalize
`kLinearTopKHidden` to 2048 and add the 2048×5120 producer shape) and route the draft head through
it; this removes the logits materialization and the underfilled `column_topk`. For a larger win,
adopt the Basalt S6 direction: a Q8/int8 top-16 screen or a draft vocabulary map so the draft head
reads a fraction of the 248,320 rows. The artifact change for a draft vocabulary is the long pole;
the fused FP8 top-k is a kernel-only change.

### 3.4 DFlash2 round structure and PLE mailbox (finding 8)

`dflash_decode_batch_body` (`dflash_impl.h:367-495`) captures one graph that runs:
`prepare_ragged_prefix → append_context → propose_dflash2 → speculative_prepare_verify_ids →
target verify → egress D2H`. The Program then waits on `device.synchronize()`
(`program_impl.h:13272-13286`). There is no overlap between the drafter context commit, the target
verify, and token emit; the Basalt study (§2.3, §3.2) prices this at ~0.4 ms/round plus the fixed
round structure gap (ours 6.3 ms fixed vs their 4.03 ms). The PLE host mailbox is on the critical
path: `flash_next_ple_publish_ids` (`dflash_impl.h:429-433`) publishes verify ids, the target
verify's layer 1 calls `flash_next_ple_wait_staged` (`text_context_impl.h:1427-1435`) which spins
on a host thread's answer (`ple_stage.cpp:94-128`), then copies the staged rows H2D. The host thread
has only the layers before layer 1 to gather; the spin kernel blocks the stream if it is late.

**Recommendation (larger project, ordered by risk):**
1. Split the round graph: draft/append graph → host reads the draft window → PLE gather starts on a
   host thread while the target verify graph launches, or run the PLE gather for verify ids from a
   host-visible copy after the draft pass. This overlaps the PLE latency with at least the early
   verify layers and removes the in-graph spin.
2. Defer the target state/KV commit to a second stream behind the draft (Basalt S2/S3); the ledger
   already commits by count (`dflash_context_frontier = base_E`), so the state-image fork is the
   main work.
3. Emit accepted tokens in the draft's shadow (needs the egress split).
4. Per-width graphs (Basalt S1) and the measured adaptive width (S5) after the above; note the
   width-8 cliff fix (finding 12) should land before widening.

### 3.5 DFlash2 draft MLP Q8 SwiGLU 64-token tile (finding 10)

`dflash2_impl.h:154-159` calls `ops::linear_swiglu(prepared_flat, weight.mlp_gate_up, ...)` on
Q8_G32_FP16 shape 12288×2048 with `columns = width * batch` (5–8 for B=1, up to 56 for B=8).
`select_q8_swiglu_n12288_k2048` (`src/ops/linear/swiglu/q8/shapes/n12288_k2048.cu:9-10`) returns
`Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>` for **all** tokens ≤64: BlockTokens=64, so a 6-token
draft computes 64 token columns (10.7× waste) and stages 64 columns of activations. The sibling
`n34816_k5120.cu:18-46` already has a small-T sliced-K ladder (`Q8A16SlicedKMmaSchedule` with
capacities 8,16,24,32,40) using `Q8SwiGluPairedRows` + `Q8SwiGluDirectEpilogue`. Port that ladder
to 12288×2048 (e.g., capacities 8/16/24/32/40) and measure the draft round and acceptance. Derived
value: 5 layers × 12288×2048×2×64 ≈ 16.1 GFLOP per round vs ~0.3 GFLOP useful at width 6; the weight
read (133 MB) is unchanged, so the saving is compute/staging latency, likely ~0.1–0.2 ms/round.

### 3.6 Prefill remaining gap is unpriced; 5090 MoE launch and A16 dense route (finding 11)

Cycle-5 measured 15,458 tok/s at 8K vs official 37,346 (2.4×), but the evidence contains no
per-kernel prefill profile. The only op-level A/B is the MoE down product (1.01–1.18×). From the
code and token counts, the 8K prompt is roughly:

- MoE routed: ~403 GFLOP/layer ×40 ≈ 16.1 TFLOP;
- dense FP8 projections (GDN qkv/z/out, QSA q/k/v/o/index, HC down/up, PLE): ~30 TFLOP;
- attention/GDN recurrence: ~3.5 TFLOP;
- total ≈46 TFLOP in 0.519 s ≈ **89 TFLOPS average** (derived), versus the official's 215 ms ≈
  **214 TFLOPS**. Chunk shape alone cannot close a 2.4× compute-rate gap.

Two concrete code-level candidates:

1. **5090 h2048 MoE prefill launch ignores the tuning/cache surface.** `rtx5090/launch.cu:26-47`
   instantiates `grouped_mma<Columns, Gate, Atomic>` with the defaults
   `Stages = 2, KStep = 128, Eviction = 0, CachedExpertMajor = true`
   (`compute.cuh:34-46`) and does not read `plan.nvfp4` (`pipeline`, `cache`, `down_row_window`) or
   pass cache hints; `dgx_spark/launch.cu` wires the `Nvfp4Tuning`/cache policies. For prefill
   gate/up, Columns=128 uses 2 blocks/SM (`min_blocks=2`) and a 2-stage cp.async pipeline with
   default caching. Test deeper stages (3–4 stages fit in ~72 KB shared), streaming weight cache
   hints, and TMA staging for the 128-column gate tile; measure with a prefill chunk, not the
   decode shape. `queued_ctas_per_sm = 6` (`nvfp4_h2048_policy.h:42`) queues 6 CTAs/SM while only
   2/3 are resident, so the persistent grid-stride loop may be over-subscribed.
2. **35B dense FP8 shapes are A16-only.** `fp8_a16_mma_kernel` (`fp8_a16_mma.cuh:109-124`) widens
   E4M3 weights to BF16 in shared on every K tile and runs `mma_bf16` (`:185-190`), so the dense
   projections use BF16 tensor throughput and double the shared weight footprint. Every 35B shape
   file sets `uses_a8 = false` and `a8 = nullptr` (e.g. `n8192_k2048.cu:20,23`,
   `n2048_k4096.cu`, `n8192_k256.cu`, `n248320_k2048.cu:14,17`). The artifact's FP8 recipe grants
   `AllowA8` to the non-head projections (`tools/convert/qwen4_35b_a3b/dense_fp8.py:20-27,112-116`;
   conversion json `allow_a8_uses = 302`), so an A8 route is compatible with the artifact's declared
   uses but would quantize activations — a numerics-visible change that needs the statistical TEB
   gate. Before building it, profile one 8K and one 32K prefill chunk to see whether dense FP8
   projections or MoE gate/up is the larger term.

### 3.7 Smaller prefill wins (finding 15)

- **DFlash2 prefill context projection waste.** `append_context_impl` (`dflash_impl.h:133-160`)
  computes `project_and_norm` over all `columns = width * batch` and then slices the last
  `Config::local_capacity` (2,048) for the local ring (`:154-159`). DFlash2 has `layers = 5`,
  `local_layers = 5`, so no full-context layers need the prefix. On a 15,616-token chunk this
  projects 7.6× more columns than used; the prefill sink (`text_prefill_impl.h:22-30`) calls it for
  every chunk, and each earlier chunk's ring content is overwritten by later chunks. Slice
  features/positions to the last 2,048 positions before `project_and_norm` when
  `replace_local_window` and all layers are local; for multi-chunk prefill, skip context append on
  non-final chunks (or append only the last 2,048 of the final chunk). This is a low-to-medium
  prefill EV (derived ~0.5–1 % at 8K; more on long prompts) but is a clear waste.
- **PLE prefill host gather.** `text_context_impl.h:1743-1756` gathers the chunk's PLE rows into a
  `std::vector` on the submit thread and copies H2D before `run_layers`; on an 8K prompt that is
  ~33 MB of file-backed table reads (16 heads × 128 BF16 × 8,016 tokens) that cannot overlap the
  previous chunk's compute. A double-buffered host prefetch for the next chunk (or the Basalt P5
  row cache/prefetch) hides it. Note the ordinary decode PLE in-graph gather is a **rejected lever**
  (reverted at −0.22 %); do not re-propose that without new evidence — this is the prefill chunk
  path only.
- **QSA prefill append + compress fusion.** `flash_next_qsa.cu:1723-1760` launches
  `append_cache_fp8_kernel<<<tokens,64>>>` and then `compress_index_groups_kernel<<<tokens,128>>>`.
  A block per 4-token group could write the raw index keys and, after a block barrier, pool and
  compress the group in shared/registers without the second launch or the raw-page read-back. The
  pooled sum order (members 0..3) can be kept identical. Small win (one launch and a few MB per QSA
  layer), but cheap.

---

## 4. What is fine (do not re-open without new evidence)

- **MoE decode chain** (`nvfp4_vector_gate` / `nvfp4_vector_down` in `compute.cuh:420-585`,
  router/select PDL edges): chain GPU-busy union 742.79 µs/token vs official 731 µs; down
  5.83 vs 5.72 µs/call; shared Q8 fused into route-0 gate/down; all three PDL edges shipped and
  measured. The rejected-lever ledger's "dedicated shared warp" and "overlap depth" entries stand
  (the down is HBM-bound at ~740 GB/s; no deeper edge exists). Do not re-propose.
- **GDN decode `conv_control`** (`flash_next_gdn_conv.cuh`): body at the reference rate within the
  PDL acquire; the 4-CTA occupancy variant was measured and reverted; the class gap is mostly the
  PDL wait double-count plus ~0.03 ms of work, and official parity is worth +1.08 % < the +1.5 %
  gate. Leave the body alone; keep the acquire form consistent with §2.2.
- **QSA decode prepare and projection fusion** (`prepare_decode.cuh:290-404`,
  `flash_next_qsa.cu:1583-1596`): the fused prepare is bitwise the individual launches (7→1
  launches), the fused four narrow projections are bitwise (0/9856 words), and the projection union
  is 14.37 µs/layer vs the official's 13.75 (the 13.75 bar was priced at the official's body and is
  not reached by the bitwise-preserving route). The QSA attention core port (S2) is a NO-GO on the
  score gate (90.59 vs 92.11 at n=12) and the parallel merge (D3) is a NO-GO; any reduction-order
  change needs the pre-registered ≥12-trial protocol. Do not retry without new evidence.
- **HC decode fused block** (`fp8_hc_stream.cuh`, `fp8_flash_next.cu`): down is within 0.03 µs/block
  of official; up is 0.48 µs/block slower (4.00 vs 3.52), residual measured as weight-stream
  latency. Combine/norm/injection expressions are preserved. Only the bare-acquire issue (§2.2)
  needs action.
- **Prefill MoE down rewrite** (`compute.cuh:330-349`, `output.cuh:11-35`, `workspace.h:33-38`,
  `nvfp4_h2048_policy.h:37-38`): correct and deterministic; the h2048 oracle is 104/104 with graph
  replay bitwise at 128/1024/4096 tokens; op-level 1.18× at 16K, end-to-end +0.6–2.5 %; TEB delta
  0.0. It is not bitwise against the old atomic epilogue (documented tolerance). Keep it. One
  documentation fix: `output.cuh:15-17` says "the combine reads one contiguous window per output
  element"; the eight assignment rows for one `(token,row)` are strided by `kHidden`, while the
  coalescing comes from consecutive threads reading consecutive rows within each assignment. The
  code is right; the comment is misleading for future layout changes. The pair-row workspace is
  `32 KB/token` (`workspace.h:37-38`), so the 65,536 all-slice window would need ~2.1 GB at full
  width; the auto-fit budget sees this via `routed_swiglu_workspace_capacity_bytes`. If a larger
  prefill chunk is wanted, this workspace and the QSA workspace (§3.1) are the two memory terms to
  shrink.
- **QSA selection tie-breaking**: `select_top_groups_kernel` (`flash_next_qsa.cu:399-490`) now
  compacts deterministically with a fixed two-pass threshold order (score desc, group id asc); the
  hierarchical route uses unique order keys (`:505-590`); the radix indexer select
  (`qsa/indexer/select.cuh:57-135`) sums histogram atomics deterministically and breaks ties by
  unique key. No issue found.
- **PLE gather mailbox protocol** (`flash_next_ple_stage.cu:21-84`, `ple_stage.cpp:94-128`):
  system-scope release/acquire with monotonic sequence counters, cache-line-separated mailbox, and
  pinned staging. The protocol is correct; the issues are critical-path overlap (§3.4) and the
  missing `end_round()` on the DFlash error path (§2.7).

---

## 5. Structure debt and test gaps

1. **Hardcoded geometry and magic constants.** Examples:
   - `src/ops/moe/kernels/cuda/block_scaled/h2048_i512_e256_k8/launch.h:9` (2048/512/256/8);
   - `src/ops/moe/nvfp4_h2048_policy.h:25,28-42` (`kGroupedRouterFirst=47`, columns ladder,
     shared boundary, `queued_ctas_per_sm=6`);
   - `src/ops/softmax_attention/qsa/flash_next_qsa.cu:62-68` (`kHeadDim=256`, `kIndexDim=128`,
     `kTopGroups=512`, `kRatio=4`, `kOutputWidth=2051`), `:1117-1150` split heuristics;
   - `src/ops/linear_attention/flash_next_gdn.cu:35-60` (`Gdn125B`, `Gdn35B` closed set);
   - `src/models/qwen4_35b_a3b/impl/config.h:132,142,145` (`block_size=8`,
     `kPrefillChunkAlignment=128`, `kMaximumDFlash2DraftTokens=7`);
   - `src/runtime/engine/flash_next/startup.cpp:358-361` (`kAutoChunkMax=65536`,
     `kResidentChunkMax=16384`);
   - `src/ops/linear/projection/fp8/fp8_hc_stream.cuh:59` (fused HC block only 2048/256);
   - `src/ops/linear/swiglu/q8/shapes/n12288_k2048.cu:9-25` (token ladders written per shape).

   Adding Qwen4-27B dense and 122B+ MoE will touch all of these; each new geometry currently means
   new shape files, new dispatch entries, new workspace capacity branches and new launch tables.
   The family runtime already parameterizes `TextConfig`, but the leaves are closed sets. Prefer
   registering geometry + schedule tables in one place per op where the schedule is generic.

2. **Duplicate kernels / drift risk.**
   - `block_scaled/nvfp4/compute.cuh` (generic 2560), `h2048.../nvfp4/compute.cuh`,
     `h4096_i2048_e288_k8/nvfp4/compute.cuh` are copies of the same mainloop with different
     constants/policies; the cycle-5 down rewrite had to touch both `rtx5090` and `dgx_spark`
     launchers and two MoE dispatch layers.
   - `flash_next_qsa.cu` and `qsa/indexer/*` (and `qsa/prepare/*` vs `prepare_decode.cuh`) contain
     two selection/scoring stacks; the 35B path uses `flash_next_qsa.cu`'s own score/select kernels,
     while the `qsa_indexer` op is used by `qwen4_exp` and the 125B path. The tie-breaking and
     deterministic-compaction lessons had to be fixed in both places.
   - GDN recurrence has five implementations (direct, batch, packed, record, fold, plus the chunked
     prefill); their comments repeatedly assert bitwise equality across paths, but the tr2/cycle-4
     residuals show how fragile that is.
   - HC has `fp8_hc_stream.cuh`, `rtx5090/small.cuh`, `vector.cuh`, and the unfused launcher path.
   - PLE has host-side `gather_ple`/`PleNf4Table` and device-side `ops/ple/lookup.cu`; only the host
     path is used by the 35B speed lane.
   This is the main reason a branch cut before cycle 5 (tr2) silently conflicts with the new
   policy: the policy is spread across several files.

3. **Test gaps.**
   - `tests/ops/moe/test_block_scaled_h2048.cpp:420-470` (`graph_bitwise_cases`) tests only
     `routed_swiglu` (fixed routes). The `complete` cases (`:289`) exercise
     `topk_softmax_swiglu_moe` and routing, but compare against the oracle with tolerance, not
     bitwise across replays; routing/grouping permutation invariance at prefill widths is argued,
     not directly tested in graph-bitwise mode.
   - No battery test for the prefill run-to-run bitwise property (the cycle-5 finding is documented
     but the test cannot exist until finding 1 is fixed).
   - No test for the decode↔verify k=0 transparency residual or the QSA split-count difference;
     the constrained 48-token probe lives on the toolrow branch, not in the battery.
   - No B>1 DFlash2 draft-acceptance test (finding 13).
   - No in-repo stress for the PDL acquire edges; the HC stress exists only as
     `plan/evidence/cycle2d-hc-up-race-results.txt` and a harness outside the tree. If the HC edge
     is fenced, add a small deterministic stress test for all PDL edges.
   - No prefill kernel profile/evidence; the 2.4× gap is end-to-end only.

4. **Comment/doc corrections found while reading.**
   - `dflash2_impl.h:174`: "BF16 draft head" — the artifact head is FP8 row-scaled (see §3.3).
   - `output.cuh:15-17`: "contiguous window per output element" — see §4.
   - `flash_next_work.h` accounting constants are 125B-shaped (`moe()` uses
     `expert = 3 * 2560 * 640`, `qsa()` defaults `hidden=2560`, `query_size=6144`); the 35B passes
     explicit qsa args in some calls but `moe()` is fixed. Performance-trace work numbers for 35B
     will be wrong; either parameterize or stop using them for 35B decisions.

---

## 6. Suggested order of work

1. **Fix finding 1 first** (disable the cuBLAS route for PLE key/value, rerun the two-process
   bitwise probe). If the probe is clean, record the chunk-bitwise gate and delete the "open
   residual nondeterminism" defect; if not, dump layer-1 PLE/hidden across two runs to bisect.
2. **Fix finding 4** (fence the HC up acquire; re-measure decode). Audit all PDL acquires behind one
   helper.
3. **Land toolrow (rebased) and tr2 (rebased on toolrow + cycle 5)**; resolve
   `nvfp4_h2048_policy.h` by combining vector/shared<=16 with `atomic_output=false`,
   `bf16_pairs=tokens>128`; restore the router→select PDL edge and measure the non-spec decode cost.
4. **Window the QSA prefill score/select workspace and pack 4 tokens per score block** (findings
   5 and 6; both bitwise-preserving). Measure one 8K, 32K and 253K chunk before/after; then re-run
   the auto-fit chunk sweep.
5. **Profile one 8K and one 32K prefill chunk** to attribute the remaining 2.4× gap before touching
   the 5090 MoE launch or starting an A8 dense route (finding 11). Then test the cheap 5090 MoE
   tuning (stages/cache hints) and the DFlash2 draft head/MLP small-T changes (findings 7, 10).
6. **DFlash2 round overlap** (finding 8) as the next spec-rate project after the head/MLP wins; keep
   the PLE mailbox out of the critical path and split the commit/emit shadow.
7. **Close the cheap decode↔verify boundaries** (PLE value T=1 small-T, QSA query_gate T=1
   sliced-K, QSA split count for T≤16) or explicitly document them as the statistical-contract
   residual (finding 9). Add B>1 draft and routing graph-bitwise tests (finding 13, §5).
