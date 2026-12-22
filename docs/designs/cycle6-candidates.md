# Cycle-6 candidates — the open items from the 1214 kernel review

**Status:** future work — not scheduled. This page is the ledger of open items only.

The 1214 kernel review of the Qwen4-35B-A3B Flash-Next kernel set
(`plan/evidence/kernel-review-dsv41tf4.md`, master `09117ba7d`, 2026-12-16) produced 16 ranked
findings plus a structure-debt section (counted as 17 findings in the status log). Cycle 5
landed, refuted or priced most of them. This page records the disposition of each and the
items still open, so cycle 6 starts from the ledger instead of re-deriving it. Do not re-open
the review's §4 "what is fine" list without new evidence.

## Closed in cycle 5

| Review finding | Disposition | Evidence |
|---|---|---|
| #1 — the residual prefill non-determinism (the cuBLAS PLE BF16 projections) | **Done**, plus two further sources the review did not name: the PLE `reduce_sum` shared-broadcast race (barriered) and an all-padding QSA selection tile whose rescale could round off 1.0 (now an exact identity). Prefill logits are bitwise run-to-run AND across chunk shapes — a first for the program | `feat/cycle5-prefill2` `918fbeda1`, merged in `a4acbcf5a`; `plan/evidence/cycle5-prefill2-metrics.md` §2 |
| #2 — the extent-zero constrained round on master | **Done.** A constrained row is no longer planned at extent zero; the round proposes at full width and the Program re-runs the accept for the constrained rows with per-column grammar masks | `feat/cycle5-toolrow` `f95bdbaee`; tool rows 136.0 → 476.7 tok/s (TEB workload 406.2); `plan/evidence/cycle5-toolrow-report.md` |
| #3 — the MoE decode↔verify class boundary and the width-8 cliff | **Done.** One W4A16 vector class at `tokens <= 16`, the TokenTile router, one select path; router scores 0/1028 differing, layer-0 MoE output bitwise between widths 1 and 6; the constrained 48-token stream is bitwise. The merge hazard the review warned about materialized — the policy header was lost in the cycle-5 merge — and was restored in `22844bc49` | `feat/cycle5-toolrow` `7eaef2dbd`; `plan/evidence/cycle5-tr2-report.md` §2 |
| #4 — the HC down→up bare PDL acquire | **Refuted.** The bare `cudaGridDependencySynchronize()` is the acquire (`ACQBULK` on sm_120a); 21,165 perturbed stress runs, 0 stale reads, positive control failing 824/1,125. The finding's premise traced to an incorrect comment in `src/core/pdl.cuh`, not to the contract | `plan/evidence/cycle5-fence-verify.md`; the rebuttal is a row in the performance record's rejected-lever ledger |
| #5 — the QSA prefill workspace is `O(chunk × max_context)` (~4.1 GB, budget-caps auto-fit) | **Done.** Selection in 256-token windows, attention in 1,024-token chunks; the 35B QSA slab is 0.673 GiB at 253K (geometry-neutral maximum 0.930 GiB), total GPU workspace 6.14 → 1.86 GiB, and the auto-fit now reaches the 16,384 resident-expert ceiling (was 15,616) | `918fbeda1`; `plan/evidence/cycle5-prefill2-metrics.md` §3 |
| #6 — the prefill score kernel wastes 12 of 16 MMA rows | **Done.** Four query tokens per 16-row block, bitwise, 2.83× per 253K window and 2.79× over the whole 253K prompt (1.75× at 32K, ~1.3× at 8K) | `918fbeda1`; `plan/evidence/cycle5-prefill2-metrics.md` §4 |
| #12 — the DFlash2 width-8 cliff | **Done with #3** — the shared-expert class switch at `tokens < 8` is gone; the vector path and the Vector shared algorithm now hold through 16 tokens | `7eaef2dbd`; `plan/evidence/cycle5-tr2-report.md` §2 |

## Landed but not shipped: the round stage

Findings #7 and #10 were implemented on `feat/cycle5-round2` (never merged):

- **#7 — the DFlash2 draft head + `column_topk`**: a fused FP8 `linear_topk` producer (the
  sliced ladder for columns ≤ 24, an MMA producer for 25..128), bitwise to the separate route.
  The probe priced the item at **~0.82 ms/round** — 2.5× the review's 0.3–0.5 ms estimate; the
  entire loss was the underfilled 5-CTA `column_topk` (838 µs), not the head GEMM (307 µs,
  already at bandwidth).
- **#10 — the draft MLP Q8 SwiGLU 64-token tile**: a small-token ladder, bitwise per token.
  The review's derived 0.1–0.2 ms was honestly re-priced at **~17 µs** — the 25 MB/layer
  weight read dominates any tile.
- The **#8 error-path fix** (a failed DFlash submit now ends the PLE gather round) is also on
  the branch, with a new contract test (`tests/ops/dflash_head_contract.cu`).

Together: round span 7427 → 6520–6601 µs, CLI k=5 391.6 → 444.3 tok/s, serve plain
485.5 → 555.8, ids and accept counters bitwise 8/8. The pre-registered TEB hardmode seed-42
gate **failed the delta criterion** — stage 91.687 (sd 1.400) vs base 92.849 (sd 1.278),
Δ −1.162, Welch 95% CI [−1.941, −0.383], p = 0.0043 — so the branch is a NO-SHIP recorded in
the rejected-lever ledger. **Score-cliff warning for any candidate below:** the spec-path
score at our operating point has now failed twice (the round stage; the tool-row
non-interleaved control block, 90.545 vs 92.067), while the non-spec prefill path's gate was
clean (Δ +0.721, CI strictly positive). Any spec-path rate work must clear a pre-registered
TEB delta gate, not just the mean bar. Evidence: `plan/evidence/cycle5-round-report.md`.

## Open for cycle 6

| # | Item | Anchor | Note |
|---|---|---|---|
| #8 | The round's split-graph / deferred-commit / emit-in-shadow restructure | `dflash_impl.h` round body; `program_impl.h` | **Probe-refuted, do not re-propose as an optimization**: the in-graph PLE wait spin's median is 1.3–65 µs (p90 ≤ 136 µs, already hidden behind verify layer 0), the post-sync host tail is 21–31 µs, and draft→verify is a true data dependency. The remaining fixed cost is structural: the verify body (~5.6 ms at width 6) and the verify's own full-vocabulary head GEMM (308 µs, at bandwidth). The round fixed-cost gate (≤ 5.0 ms) closes honestly at ~5.6 ms only if the W4A4 verify class (the Basalt S4 lever) is ever re-priced |
| #9 | The remaining decode↔verify class boundaries: QSA `query_gate` GEMV vs sliced-K, QSA split count 64 vs 32, HC fused vs unfused, the PLE value 2048×2048 | `flash_next_qsa.cu:1465-1479,1583-1596,1132-1139`; `hyperconnection.cu`; `bf16_dispatch.cpp:48-51` | The tr2 closure proved the method (op-level bitwise, then a clean n=24 gate). The unconstrained 8-prompt stream still diverges at 13–125 tokens from the non-MoE classes; `jsonl_products` differs by one token. Closing these retires the last k=0 transparency residual |
| #11 | The remaining ~2.4× prefill gap is unpriced: 5090 MoE prefill launch tuning, the A16-only dense route, per-token kernel efficiency | `rtx5090/launch.cu:26-47`; `compute.cuh:34-46`; `fp8_a16_mma.cuh` | The 8K anchor sits at 14.8k vs the official's 37.3k after the cycle-5 mechanisms; the chunk shape and the atomics are closed. No kernel-level prefill profile exists yet — profile first |
| #13 | B>1 DFlash2 draft acceptance collapse (verify/PLE are lane-correct at B=2) | `dflash2_impl.h:67-165,192-199` | B=2 unconstrained lane-2 A 0.192/0.465 vs solo 1.333/2.316; TEB is B=1 so the gates hide it; no battery coverage. Re-test before claiming |
| #14 | Graph-capture and diagnostic traps: `NINFER_DFLASH2_BYPASS` read inside the captured round, a `cudaMemsetAsync` enqueued in capture, diagnostics that can invalidate capture, the 5 s spin deadline | `dflash2_impl.h:185-191`; `flash_next_qsa.cu:1658-1691,2069-2123`; `hyperconnection.cu:423-490`; `text_context_impl.h:1430` | Correctness-adjacent cleanup; the missing `end_round()` half of this finding ships with the round branch |
| #15 | DFlash2 prefill context append projects every chunk column then slices the last 2,048 (3.9–7.6× waste); the PLE prefill gather is synchronous on the submit thread; QSA append/compress are two launches | `dflash_impl.h:133-160`; `text_prefill_impl.h:22-30`; `text_context_impl.h:1743-1756`; `flash_next_qsa.cu:1723-1760` | Priced M; matters most on the long-context lane the cycle-5 ladder now serves |
| #16 | Structure debt: hardcoded geometries and magic constants, duplicate kernels, missing bitwise tests | `nvfp4_h2048_policy.h:25,40`; `flash_next_qsa.cu:62-68,1117-1150`; review §5 | The tr2 merge conflict was the first bite; the 1214 test-review added concrete instances (N1, N2, N4 below). An exhaustiveness test over the dispatch tables would have caught the 48×2560 and N1 traps |

### The 1214 test-review's new items (all small, code-verified)

From `plan/evidence/cycle5-1214-test.md` §2.3 (Test B, the review-behavior baseline):

- **N1** — a dead `14336x5120` dense-route clause plus a wrong MMA comment
  (`bf16_gemm_mma.cu:90-99` claims the shape registers; it does not). Latent trap only: the
  projection BF16 dispatch intercepts both shapes today. Low impact, high confidence.
- **N2** — the BF16 dispatch knowledge is split across five tables with dead entry points
  (`flash_next::select_bf16_launch`/`bf16_dispatch` have no in-tree callers and diverge in
  policy semantics); no exhaustiveness test asserts every `flash_next_problem` shape has a
  small-T launcher and every dense-route shape has an MMA instantiation. Structure debt under
  #16; the highest-value cleanup of the five.
- **N3** — the DFlash2 selector codebooks are fully materialized to BF16 at load while the
  selector reads only the candidate rows: about **114 MiB of avoidable device memory**
  (derived, not measured) plus a 127.1M-element host decode at load. On-the-fly Q8 row
  dequant would avoid both.
- **N4** — `DFlashConfig` and `DFlash2Config` duplicate the draft geometry; they coincide for
  both variants today, and any future edit must keep the two structs in sync. De-duplicate.
- **N5** — the draft-head capacity query models the 248,320×2048 head as `QType::BF16` while
  the artifact head is FP8 row-scaled. Benign today (both routes return 0 workspace) but the
  model is wrong.

### Docs-only follow-ups carried from the fence verification

Two source comments state the wrong memory model and should be corrected in the next pass
that touches those files: `src/core/pdl.cuh:44-54` (the visibility guarantee is not tied to
the blocking path) and `src/ops/linear/projection/fp8/fp8_hc_stream.cuh:300-303` (every
thread executes the bare wait; only the `Fence=true` `__threadfence()` is thread-0-only).
No behavior change is implied by either.
