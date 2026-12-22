# The Ninfer-GB10 Refactor Proposal

**Status (2026-12-22):** phases 1 and 2 are merged (2026-12-19, 2026-12-20); phases 3–5 are future work, not scheduled. Evidence base: swarm 24-agent review at master `02038601c` (worktree `wt-refactor`), merged into three digests — `digest-code.md` (static analysis, sources A1–A8), `digest-history.md` (history/hygiene axis, A1–A8), `digest-landscape.md` (peer landscape L1–L8). All LOC are `wc -l` raw lines unless stated. Repo denominators: `src/` ≈ 294.9k LOC (A1/A4/A5 agree within 1%); tests+bench ≈ 130.4k; whole tree ≈ 434.7k–490.5k depending on count (A7/L5).

**Cross-digest note:** the three digests independently surfaced overlapping findings (legacy-engine retirement, model-pair collapse, dead-file inventories, the GLM5next lane). This document is the DEDUPED merge: each finding appears once, with the strongest evidence and the widest honest LOC range. Where two digests' numbers differ, both bounds are shown.

---

## 1. Executive summary — the verdict on 30%

**The 30% target (~88.5k of `src/`, ~130–147k of all sources) is NOT reachable by a refactor pass.** All three digests converge on this independently (code digest Axis 4: "not reachable by refactoring"; history digest: "30% is not a refactor pass"; landscape digest §0: "30% in one pass is not landscape-supported"). The blockers are structural and named:

1. **Per-geometry/per-quant tuning that the score gates are fitted on** (moe block-scaled families, linear threshold rows and schedule aliases, attention policies). 47/33/17/11/3584/65536 are measured numbers, not boilerplate (code digest M1, A1 §5; A3 §6; A2 §5). Landscape F14: "template collapse of kernel families across architectures: no peer does it."
2. **Two live engine generations** (A5/C12, history C1) — the legacy generation is ~9,000 LOC but removable only after both legacy models migrate.
3. **Registered formats and models with real consumers** (FP8 block-scaled lane, GLM bring-up, `FP8_E4M3FN_BLOCK128X128_BF16` has official producers — landscape F16: do not delete without a reachability proof).
4. **The test tree is the gate, not fat** (A7). Our 23% test share (tests only; 29.7% incl. bench — see 3.10) is the lineage norm (igorls 27%, giveen 26%); "cut the test sprawl" as deletion is explicitly rejected by the landscape (F14).

**What IS achievable, honestly staged:**

| Horizon | LOC | Basis |
|---|---|---|
| **Bankable now** (zero-negotiation dead deletions, one commit) | **≈11.7k (11,657–11,717) ≈ 4.0% of src/** | Sum of Tier-0 rows 0.1–0.10 — every item verified zero-caller (the digest's "~13.3k" label is a +2k jump, not rounding; see §2 Tier-0) |
| **Sum of all-in per-scope ceilings** (`src/` only, lossless) | **≈28,501 all-in ≈ 9.7% of src/** (row sum 11,911–28,501 = 4.0–9.7%) | Derived from the §5 A1–A6 maxima: 3,331+3,200+12,570+5,350+3,300+750 = 28,501; A4 cross-check: `src/ops` would need to shed 60–70k to hit 30% |
| **Multi-cycle defensible band** (Phases 1–5, pre-30%, tree terms) | **~60–80k ≈ 12–16% of tree** | Landscape F15 (L5); this is NOT one cycle — see next row |
| **One-cycle defensible band** (Phases 1–3, tree terms) | **≈27.5–30.7k ≈ 5.6–7.1% of tree; ≈9.3–10.4% of src/** | Sum of corrected Phase 1–3 (§4); the "one cycle = ~15%" framing was an overpromise — the 60–80k band's largest components (restored generation, test dedup) are Phase-5 items |
| **30%** | **30% of tree = 130,416 on the 434,720 base / 147,146 on the 490,485 base (≈130–147k)** | **ONLY multi-cycle (2–4), and ONLY conditional on all four of:** (a) legacy-engine retirement (~9k, gated on qwen3_5+qwen4_exp migration); (b) model-pair/family collapse (−25k…−65k, HIGHEST risk); (c) convert-package recipe-core rewrite (3–5k, a rewrite not a refactor); (d) test/bench dedup with golden baselines (−20k…−65k, the single biggest lever — and the only way to reach 30% per L1/L5) |

**Recommended band for the next cycle: ≈5.6–7.1% of tree one-cycle (Phases 1–3 ≈ 27.5–30.7k), with a per-cycle deletion quota.** The ~60–80k ≈ 12–16% band is multi-cycle (Phases 1–5, pre-30%), not a single cycle. If the coordinator requires a single number for `src/` alone in one cycle: **≈4.0% bankable (≈11.7k), ≈9.7% as the lossless all-in ceiling (≈28.5k)**. Per-area honest targets: moe 21–26%, linear 25% lossless / 17% one-cycle, models ~4% (1.2–5.2%), runtime 1–8%, serve 2.4–5.1% (360–750 of 14,721), tests ~5k, tools/docs 4.7–15% (3,809–12,196 of 81,273).

**Honesty clause (demanded by the brief):** reaching 30% *without* losing the per-geometry tuning the score gates depend on is impossible within a refactor pass. Every route to 30% runs through either deleting tuned kernels, deleting a live registered model, deleting the gates (tests), or a 2–4-cycle migration program. We say so plainly.

---

## 2. The consolidation map — ranked by LOC-per-risk

Each item: **claim → evidence (digest + finding id) → LOC delta → risk (what breaks) → gate.** "Risk none" items are verified zero-caller deletions. Net LOC = removable lines; test-side edits are priced separately (M5: never count deleted test lines as savings).

### Tier 0 — zero-risk, do first (the "no negotiation" batch)

| # | Item | Evidence | LOC | Risk (what breaks) | Gate |
|---|---|---|---:|---|---|
| 0.1 | **Dead files in `src/ops/linear` + `src/ops/launcher`**: `q5/`,`q6/` shadow copies (28 files, 2,784), `bf16/` master-generation island (12 files, 1,620; two files byte-identical to live twins), 21 launcher duplicates (760: 8 `.cu` 546 + headers incl. `rmsnorm.h`, `sampling.h`, `sigmoid_gate_mul.h`, `silu_and_mul.h`, `embed_gather.h`), `common/vector_output.cuh` (3), `mxfp8/mxfp8_kernels.h` (29). Keep the four live `*_rowsplit_storage.cuh` (121+95). Census note: the itemized subsets here sum to 4,436 linear + 760 launcher = 5,196, while history D2 counts 4,540 across 42 linear headers (≈104 unitemized) and code D1 counts 63 files/5,300 (4,540+760); the digest also lists 11 launcher `.cu` while the resolved-conflict note kills 8 (546). Reconcile the file census against `git rm` list before the deletion commit. Origin: pre-restructure restores `8f9001435`/`c994f7ba2` re-added pre-`7ee639991` ancestors; the live twins carry the later tuning (`cp_async_zfill`, `bf16_predicated_rows`, `split_end`) — **deleting the copies loses no tuning**. Repoint 2 wrapper includes (`attn_input_proj.cpp:5`, `gdn_input_proj_exl3.cpp:6`). | code D1 (A3 §2, cross A8 R1); history D2 (A3, 4,540 headers) | **~5,300–5,980** (incl. dead launches/instances, 0.2) | none — closure self-referential; only diff hunks vs live are the `common::` prefix | build + full `ctest`; `check_duplicate_kernels.py` |
| 0.2 | **Dead entry points in linear kernels**: 39 `launch_*`/`select_*` with no caller, 19 instance tags referenced only by them, 5 fully orphan tags (`q8_instances::GemvR4W1K16384`, 4 `fp8_instances` tags); 25 compiled bodies ~105 lines. | code D2 (A3 §3) | **~185** + 19 instantiations out of the binary | none | build + per-format linear suites |
| 0.3 | **Dead BF16 dispatch wrappers + unreachable clause**: `flash_next::select_bf16_launch`/`bf16_dispatch` (`bf16/flash_next/bf16_dispatch.cpp:66,77`) zero callers (1214-N2 still open); `n == 14336` clause unreachable (throws at `:44` before `:52`); duplicate `{2560,6144}` row in `projection/bf16/bf16_dispatch.cpp` `kShapes` (`:66` dead under first-match). | code D3; history D6 | **~25–45** | none — 6 tables implement one dispatch; merge is item 3.4 | 7 projection format tests |
| 0.4 | **A8 remainder: 12 dead `ops/kernel/*.cuh` (1,616) + 3 dead launcher `.h` (65)**. (The 8 dead launcher `.cu` 546 are already inside 0.1 — counted once here.) | code A8 R1 remainder; history D2 | **~1,681** | none | build + `ctest -L ops` + duplicate-kernel census |
| 0.5 | **`apps/load-probe`**: self-described "TEMPORARY cycle-4 Stage-1 load probe (unmerged, never shipped)", built unconditionally (`apps/CMakeLists.txt:1`); only tree references to the two `export/` mirrors from apps. | code D5 (A6, A8 R2 agree) | **129–137 + 10 CMake lines** | none | build |
| 0.6 | **Orphan bench TUs**: `flash_next_moe_bench.cu` (760), `flash_next_fp8_small_t_bench.cu` (318), `flash_next_hc_bench.cu` (266) — registrations silently dropped in the 10-17 `benchmarks.cmake` reorg; `tools/gb10/moe_microbench.sh:37` builds a nonexistent target; cited in docs. Decision: delete (−1,344) or re-register (+3 lines) — **delete**, fix doc/script refs. | code D8 (A7 §3.2); history D5a | **1,344** | none (never compiled) | build; fix the `check_docs.py` `.cu` hole that let them rot |
| 0.7 | **Dead public API / superseded recipes**: `HostKVAllocationRecipe` + `plan_after_releases` + `apply_recipe` (superseded by `can_allocate_after_suballocation_releases`); `ContextMachineCostModel::transfer_batches_ns`, `reserve_device_kv_page_bundle`, `DeviceKVPagePool::page_handle`, `Binder::tier_*`, `generic_context_machine_cost_model`; `qsa/geometry.h:28 is_registered_kv_heads` (4); `format_kv_capacity_mode` + `kv_capacity_mode_name` (6); `dump_exchange_epochs`, `N_D`. | code D7 (A5 R2/R3, A2 §10.2, A6, A8 R7) | **~260–270** | none | build + battery |
| 0.8 | **Dead models files (certain subset)**: `qwen3_5/program/round_buffers.h` (320, zero includers, 80.6% stale mirror of live `round_state.h`; orphaned when `71cdd6158` deleted the `.cpp` but kept the `.h`) + `qwen3_5/program/context.h` (210, 7 of 14 includes point at nonexistent files) + dead `frontend_sources.cmake` (targets nonexistent `ninfer_model_runtime`). | code D4 R1; history D3 | **530–542** | none | configure + battery |
| 0.9 | **GB10 campaign harness one-shots**: 11 unreferenced files (875 of 6,514 total) — delete now, archive the rest only if the field campaign is declared closed. Plus `docs/maintainer/build-system.md` names two nonexistent targets and denies the one recursive glob; 26 doc path references resolve to nothing. Beads debris (130). `bench/fixtures/qwen3_8_flash_next_context.ids` 1.3 MB orphan fixture. `tools/bench/` dead entry points (864). | code D11 (A8 R4/R5); history D5b/c; quick-wins list | **~1,900** (875 + 864 + 130 + 26 + doc fixes) | none | build; doc-link check |
| 0.10 | **`ops/common/rowsplit_mma{,_grouped}.cuh` (417)**: the pre-`common::` copy of `kernels/rowsplit/*`; both live — delete one, repoint 3 includes. | code C15 (A3 §5.4) | **417** | low | build + linear suites |

**Tier-0 total: ≈11.7k verified (11,657–11,717, sum of rows 0.1–0.10). The code digest's own free-deletion list sums to 11,331 and its "~13.3k" label is a +2k jump, not rounding — the remaining ~898 of its A8 remainder is unitemized, so 13.3k is dropped unless itemized line by line. Gate for the whole batch: build + full `ctest` + one guard fix — `tools/check_docs.py` (`check_source_ownership`, def :350, the `rglob` at :354 — history M1's ":24" is the docstring line) globs `.cpp` only and cannot see orphan `.cu`/`.h`; extending it to `.cu/.h/.cuh` (~5 lines) plus a ~40-line `check_unregistered_sources.py` makes this class non-recurring** (history M1: three measured guard blind spots, each with a demonstrated master escape; **CI never builds or tests anything — guards-only**). Institutionalize same-day deletion: "unifications that don't delete their ancestors the same day are the dead-code factory" (history T6 — the tree only ever adds; tests+bench grew 8.4× in 6 months).

### Tier 1 — low risk, one cycle

| # | Item | Evidence | LOC | Risk | Gate |
|---|---|---|---:|---|---|
| 1.1 | **Selector boilerplate → one table per linear family**: 152 selector files / 6,172 lines, of which ~1,952 measured boilerplate; the 1,387 threshold rows and schedule aliases are tuning data that survive. Plus 4 dispatch idioms + 5 refusal strings → one `resolve_shape` helper (~60) + one table type (~120). **The NEW exhaustiveness test (~60 lines) must land first and will fail on ~16 uncovered rows today** (q4 3, q5 1, q8 1, fp8 10, nvfp4 2, bf16 4). | code C7 (A3 §5.1) | **~1,950–2,600** | M — coverage gaps are real | NEW exhaustiveness test + per-format suites |
| 1.2 | **Test/bench consolidation (cheap tier)**: shared assertion header (`tests/support/expect.h` — `check` ×44, `require` ×43, `rejects` ×23 copies) ~1,000; `op_measurement.cuh` migration for 40 hand-parsing benches ~1,400 (±300); `cases_bank.cpp` ×4 ~200. | code C13 T2/T3/T6 (A7 §4.1); history C7 | **~2,600–2,900** | low–M | build 77 bench targets + `--help` exit-0 smoke first + 251 battery |
| 1.3 | **Wire adapters + causal_score**: 3 serve adapters re-implement JSON scaffolding (`require_object` ×3, `optional_int` ×4, parallel tool lowering) → `serve/wire_json.{h,cpp}` + shared tool core ~250–350; `causal_score_core.h` legacy(214) vs flash(164) → one template ~120–150. **Do NOT touch the 4 observability modules** (metrics/request_log v31/gpu_telemetry/operational_log — measurement contracts parsed by score gates). | history C6 (A6, A5) | **~370–500** | low | existing ~4,944 serve test LOC + perplexity bitwise logits |
| 1.4 | **Cross-cutting helper dedup**: `checked_add/checked_mul/align_up` ×8 files (~130) → `core/checked_arithmetic.h`; paged-KV validation trio copied in 2 TUs **already drifted** (`device_kv_page_pool.cpp` omits `kv_plane_rows_per_page` — fixing the drift is a behavior fix, not just dedup); `dispatch_tokens<1..16>` ×2 (~40); host+kernel geometry constants ×5 families (~60); the four `GroupedPlan::spread/direct_*` fields identical in all six policy files → constexpr. | code C15 (A5 R4, A2 §3.6/3.7, A3) | **~250–300** | low | build + battery |
| 1.5 | **MoE shape-policy table** for both families + fold q4_q5→q4_q6 — the seam where the 52–128 `adaptive` drift lives (complete op `tokens<=51/52` vs routed-only `<=128`; router TokenTile→MMA at 33 vs 47 tokens). | code C2 (A1 F2/B1); history C4 H2; T5a | **300–430** | low–M | 185+292+104 moe cases + ep |
| 1.6 | **Conversion-pair consolidation** `tools/convert/{qwen3_8…,qwen4_35b…}` → shared `artifact_rewrite.py` core. | code top-10 #10 (A8 R3); history C8 | **800–1,300** | M | `pytest tests/convert` + real re-encode report diff |

### Tier 2 — medium risk, same cycle, sequenced after Tier 1

| # | Item | Evidence | LOC | Risk | Gate |
|---|---|---|---:|---|---|
| 2.1 | **Block-scaled family ×3 → one templated `compute.cuh` + tables**: 5,731–5,741 lines / 35 files; similarity 0.55–0.95; the h4096 copy already drifted (hardcoded k_step=128/stages=2, missing all cycle-5 levers, `dgx_spark/launch.cu` never reads `plan.nvfp4.*`); grouping kernels copied verbatim ×3. **Tuning numbers must NOT be unified** (47/33/17/11 are measured). | code C1 (A1 F1, three passes agree); history C4 H3/H4 | **~2,400–3,000** | M — carries 35B decode/verify numerics | moe block_scaled/h2048/clamped suites + SASS diff + TEB n=24 |
| 2.2 | **`dense/causal_cache` 5-dtype host glue → `CausalKvTraits<Storage>`**: 2,004 LOC; the pattern exists in-tree (`causal/mxfp8_tiled_mma.cuh`, one kernel over a `Values` codec). | code C4 (A2 §3.1); history C3 | **~1,300 (400–600 by history)** | M | causal suite (5 formats × 3 geometries × widths × graph replay) + key-span test + NEW bitwise decode A/B; **T1 precondition: add the 12/2 geometry to the oracle matrix first (zero LOC) — today it has no numeric oracle and a refactor could pass CI while breaking a TP2 rank** |
| 2.3 | **`VariantPackage<Variant, ModelId>`**: `qwen3_8_flash_next_125b_a6b` (2,685) vs `qwen4_35b_a3b` (3,004): 12/12 identical paths, 1,996 measured matched lines; `package.h` differs in ONE string after normalization. Urgency: `docs/designs/qwen4-on-q38fn.md` plans two more variants, each a fresh ~2,800-line copy today. The two `variant.cpp.o` = 5.02 MiB = 33% of the model target's object code. Plus `shard_rules` third copy (~150) and `startup.cpp:466-489` literal tuple table (registry seam, M3). | code C10 (A4 C1) + M3 (A4 S2) | **~1,900** | M | **NEW 35B load-plan test — no C++ unit test exists today (only 2 orphan pytest files, 748 lines)** + load_plan/shard-rules/real-artifact |
| 2.4 | **q4/q5/q6 `QuantTraits` collapse in linear**: launch plumbing (~500; diff q4↔q5 = 9 hunks) + kernel bodies (~1,750+150; q5↔q6 66% shared, priced from diffs, not a prototype). | code C8 (A3 §5.5/5.6) | **~2,400** | M→H | per-format bitwise + decode-rate/TEB |
| 2.5 | **fp8/k8v4 grouped kernel pair → one codec-parameterized mainloop**: 537/545 lines, template_launch 0.94, `InverseRotation` arg exists. Guard-level differences are real — NOT strict copies. Do not fold int8 (0.41) or nvfp4 (aggressive only). | code C5 (A2 §3.2/§10.6) | **~610** | M–H | fp8/k8v4 cases + NEW SASS/register diff |
| 2.6 | **Test fixture merges**: `ep_fixture.cpp` vs `clamped_ep_fixture.cpp` (85% identical) ~350; `test_block_scaled` pair ~350 (keep oracles independent — A1's M ~900 incl. fixtures vs A7's 350; take the conservative bound). | code C13 T4/T5 | **~350–700** | M (HIGH if merged naively) | 104 block_scaled_h2048 cases |
| 2.7 | **Serve SSE pipeline ×3 → `run_sse_stream<Encoder, Runner>`**: chat 157 non-blank streaming lines, 105 verbatim in anthropic's, 91 in responses'. **Prerequisite: zero tests cover any `handle_*` — the ~150-line stub-driven driver test must land first (ADDS LOC).** Error-path behavior differs wire-visibly (`"internal_error"` vs `"server_error"` on 500s, 24 hand-built sites) — **coordinator decision needed** on whether to unify. | code C14 (A6 items 2–19) | **~230–355 + aggregate ~75** | med-high | NEW driver test + serve suite |
| 2.8 | **PLE merge**: `launcher/flash_next_ple.cu` (777) vs `src/ops/ple` (1,071), disjoint code. `flash_next_ple_stage.cu` (mailbox) has no twin and survives — in-graph PLE gather was a *rejected lever* (314.3 vs 315.0 tok/s). | code C9 (A3 §5.3) | **~600** | H | PLE suites + TEB |

### Tier 3 — high risk / conditional — separate cycles, coordinator decision each

| # | Item | Evidence | LOC | Risk | Gate |
|---|---|---|---:|---|---|
| 3.1 | **HC unification**: launcher side 1,808 vs restructured `gated_residual/` ≈4,547 — same math, different contract concepts; 29 call sites in 3 model dirs, 6 on the CUDA-Graph capture path. | code C9 (A3 §5.2) | **~1,500 net** | H — a full cycle | TEB + bitwise on capture path |
| 3.2 | **Frontend fork → `common/qwen/frontend`**: `impl/frontend/frontend.cpp` 1,924 with 1,384 matched; diverged BOTH ways (streaming-channel SM only in flash-next; `codepoint_bytes`/`suffix_prefix` only in common; a third tool-contract copy). `chat_template.cpp` 6% identical — do not merge mechanically. | code C11 (A4 C3); history C5a (600–870) | **~600–1,400** | H — user-facing prompt/tool/stop surface | `test_chat_template`, `test_qwen4_oracle`, `test_tool_call_parser`, `test_tool_constraints`, `test_tool_streaming` + artifact-gated `test_frontend` |
| 3.3 | **`disk_kv_cache` quarantine**: 2,155 + 671 test, compiled into `ninfer_core`, only referencer is its own test; header admits "nothing here is wired yet"; landed as a deliberate staged capy-flash port. **Not dead — a deferred feature.** Quarantine behind an off-by-default option, wire it, or drop it; if kept, exclude from LOC credit (honesty note). | code D6 (A5 R1); history D4 | **0–2,825** (decision-dependent) | low tech / med strategic | none exists today — decision first |
| 3.4 | **GLM5next lane park**: `h4096_i2048_e288_k8/**` (1,573) + `swiglu/` (914) + `topk_sigmoid_*` (258) + 2 h4096 dispatch (62) + clamp branches + decls + cmake = **2,899 src LOC (22.1% of moe)** with no production caller — a port landed ahead of its model (checklist F3/F4/R1/E3/E4 unticked; no `src/models/glm5next`). **PARK, do not delete** — it is a staged port, "unwired by construction." Coordinator decision. | history D1/H1; code D9 | **2,899 (+2,351 spark-gated test lines) if retired** | low in-tree / high if the port is wanted | none in-tree; decision |
| 3.5 | **QSA: seam, not removal**: fused monolith (2,397, 16 kernels, 2 registered geometries) vs decomposed `qsa/*` (4,000). Freeze the monolith at its 2 geometries (static_assert-pinned); share only selection/score primitives (~250–350); **no bitwise gate exists on the shipping lane's sparse selection order — write the order test first**. Delete 6 `NINFER_MTP_DUMP` getenv blocks (~135, graph-capture trap). | code C6 (A2 §3.3); history C2 | **~250–350 + 135** | M–H | NEW selection-order test first |
| 3.6 | **Engine-common extraction**: two generations share 916 measured verbatim lines (lower bound); `runtime/engine/common/` realistic 600–1,000. **The two `ResourceManager`s are NOT copies** (3% overlap, different contracts). Full merge (2,700–4,000): do not book. Prerequisite: flash_next engine has NO host unit test (54 headers / 16,904 LOC untested) — the ~350-line scheduler/record test ADDS LOC first. | code C12 (A5); history C1 (context) | **600–1,000** | M | NEW host test first |
| 3.7 | **Legacy engine generation retirement (~9,000)**: `engine.cpp` dispatches 9 cores across legacy (`ninfer::runtime`, serves qwen3_5+qwen4_exp) vs `flashnext_runtime`; parallel pairs (`engine_core.h` 641 vs 3,038; `resource_manager.h` 1,685 vs 3,728; `scheduler.h` 272/439). **Removable only after BOTH legacy models migrate to `EngineCore<Instance>`; the `is_flash_next_instance_v` branches are the seam; do not bank until the last migration.** | history C1 (A5 F2) | **~9,000** | high | per-model bitwise/score gates |
| 3.8 | **Model-pair / family collapse** (the structural 30%): `qwen3_8_flash_next` 39,094 + `qwen4_exp` 16,757 + 2 thin packages 5,665 = 61,516 LOC for what peers ship as one shape-parameterized path (quench6k `qwen_shape.cuh` two shape structs; Basalt `shape.hpp` 48 lines / 3 shapes / `static_assert(kShapeCount==3)`; llama.cpp 197 architectures at 288 lines each). −25k…−30k (L5) up to −45k…−65k v2-anchored (L1). **Answer first: which implementation do our gates actually exercise?** | landscape F4/F5; code C10 context | **−25k…−65k** | HIGHEST on the map — score gates are per-geometry; Basalt keeps `shape_is_flash()` escape hatches | bitwise-parity per shape (TRT-LLM #24187 precedent: −1,291 LOC, zero behavior change). **Overlap with 2.3 — see the overlap ledger.** |
| 3.9 | **Restored op generation retirement**: 186 files / 24,524 LOC survive from the `8f9001435` restore that upstream/igorls/giveen never carried; pure-duplicate subdirs 10,629. **The flagship model rides on it** (`qwen4_35b_a3b/impl/variant.h` includes the restored headers) — a migration of the served path, not a cleanup. Migrate family-by-family (igorls wave pattern). **Overlap with 0.1 (same restore origin) — see the overlap ledger before combining totals.** | landscape F1; history D2 (origin) | **−24,524 (−10,629 pure dup)** | H (served path) | per-family parity + served-path smoke + TEB per wave |
| 3.10 | **Test/bench dedup with golden baselines**: tests+bench = 130.4k of 439.4k (29.7%). The only route to 30% per L1/L5 — but it must be **dedup, not deletion** (our share is the lineage norm). llama.cpp's transplantable pattern: per-device fusion-count golden baselines (`arch,mode,label,count` CSV + nmse gate, a 384-line file doing a category of tests' job) + data-driven case tables. Also: wire the 34 pytest files / 7,604 lines that run under NO gate before consolidating anything; 2.3k spark-gated test lines never run in any recorded battery. | landscape F8/F14; history T2/T3/C7 | **−20k…−65k (tree terms)** | high — tests are the gates | golden baseline rows keep the signal; no per-shape test deletion without a baseline row. **Overlap with 1.2 — see the overlap ledger.** |
| 3.11 | **Convert recipe-core rewrite**: 14,109 LOC of per-model packages; full data-driven recipe core is a rewrite, not a refactor. | history C8 (A8) | **3,000–5,000** | M | `pytest tests/convert` + re-encode diff |

**Overlap ledger (disjointness not yet proven — subtract from any combined total):**

- **3.9 vs 0.1:** both descend from the same restores `8f9001435`/`c994f7ba2` (landscape F1 = code D1 = history D2). The 186 surviving files plausibly include the linear shadow copies, launcher duplicates and dead kernel headers already banked in Phase 1 (~6.9k); the cumulative table adds 3.9's full 24,524 on top of Phase 1. Treat up to ~5–9k of the Phase-5 path as potentially double-booked until a path-level disjointness proof exists.
- **3.8 vs 2.3:** if L5's −25k…−30k for the model pair already prices out the two thin packages (5,665 incl.), 2.3's ~1,900 (banked in Phase 3) is double-booked in Phase 5: subtract ~1.9–5.7k from any combined total.
- **3.10 vs 1.2:** 1.2's cheap-tier test/bench consolidation (2,600–2,900, banked in Phase 2) is a subset of 3.10's −20k…−65k: subtract ~2.6–2.9k from any combined total.

### Negative results — do NOT hunt here (verified)

No orphan `__global__` in `src/ops/moe` or `softmax_attention` (all 12 entry points / 25 kernels referenced). `src/serve`: all 47 files reachable. `include/`: zero dead headers; `ops/attention_geometry.h` is test-only (move, don't delete). `src/artifact` clean. Zero dead cmake/presets. No header-level orphans in runtime/core after `e9aa25782`. Looks-dead-but-live: `tools/generate_jinja_unicode.py`, `contract/timing.h`, `launcher/{vision_pos_embed,gdn_gating}.cu` (foreach-basename build), the flash_next bench trio *if* re-registered. Also: the `FP8_E4M3FN_BLOCK128X128_BF16` and `NF4_G16_E4M3FN` formats have official producers — no deletion without a reachability proof (landscape F16).

---

## 3. The modularization seams

**S1. The MoE seam that matters (code M1).** Today a new geometry costs ≈1,500 lines + an `Implementation` enum + `Plan`/`Storage` + validator branch + dispatch branch + `select_plan` + cmake. The GLM bring-up paid exactly this (1,635 lines + a 4th of everything). Target: one table row + one `select_plan` (~30 lines). Merge the two `Implementation` enums (`moe_cuda::ExpertImplementation` 3 values, `moe_routed::Implementation` 4). **Warning: rtx5090 launchers are stale subsets of the shared `Plan`** (`Nvfp4Pipeline`, `bf16_pairs` silently ignored on 5090) — after any table merge a dgx_spark knob would be silently dropped; wire or record the 7 spark-only knobs (history T4.4).

**S2. The model-landing seam.** Adding a third Variant needs no family-runtime edit (geometry generalization done; zero 2560/10240 literals in `qwen3_8_flash_next/impl`) — but the package copies the 12-file scaffold (~1,000 LOC dup) and nothing checks its `config.h` vs literals. With S3 + item 2.3, "a new model lands in N files, M lines, without copying a directory" (landscape F5's target statement). The variant registry is a type list edited in 5 places outside `src/models` + a literal tuple table in `startup.cpp:466-489` (third copy of config constants; `kAutoChunkMax=65536` magic) → dispatch on `Package::detail::TextConfig` (~30 LOC + the seam).

**S3. Geometry as data, not constants.** Geometry knowledge lives in **seven places, two of which disagree** (latent mis-dispatch): `operands.cpp:42-122` validators (de-facto registry), complete-op `dispatch.cpp:8-22` (no `hidden` test), `routed_swiglu/cuda/dispatch.cpp:9-29`, `route.cu:232`, `topk_softmax_route/entry.cpp:10`, three `launch.h` constant blocks, CPU dispatch, `block_scaled/shared.cu:354,371`. Concrete trap: an h4096/2048/288/8 clamped profile **passes** `validate_moe_profile` then the h2048 policy → kernels run `kHidden=2048` on a 4096-wide profile. Copy the in-tree exemplars: `kernels/causal/geometry.h kCausalHeadCounts[]` and `kernels/context_query/` (960 lines, one body, 3 `ContextPolicy` ops — the model for attention). Landscape F11 adds an external cost: the drafter gate compares 14 fields against compile-time constexprs and never reads `dflash_config`'s tap field — read geometry from artifact metadata and fail closed (tintero/Strata both converged on this).

**S4. Layering violations to close** (code M2): `fp8_flash_next.{h,cu}` includes launcher-private `hyperconnection_math.cuh` (move, 73 lines, 5 includers); `flash_next_work.h` hardcodes 125B/35B geometry in the ops layer (89 lines, 5 includers); `std::atomic<int> ninfer_mtp_phase` defined between includes in `launcher/hyperconnection.cu:11`, extern'd by QSA + flash_next_moe; `rmsnorm_pack_tail.h` launcher→normalization; **18 non-contract `#include "runtime/…"` sites in models** (qwen3_5 5, qwen4_exp 12, qwen3_8_flash_next 0 — the family is already clean). Peer doctrine to adopt verbatim: v2's AGENTS.md (landscape F9) — one compile-time platform boundary, `supports_*()` probes banned, one authority per constraint, no compat shims.

**S5. `runtime/contract/` (906 lines)** — the only seam both engine generations share; it is the extraction axis for item 3.6 and the eventual legacy-engine retirement path.

**S6. `program_impl.h` — 13,662 lines / 730–748 KB, largest file in the tree, compiled twice, most-churned.** The 13 `*_impl.h` fragments (20,690 lines) are not headers (no `#pragma once`, included once from `instantiate.h`). Split along the responsibilities the other 12 fragments already use (prefill/decode/dflash/graph/layouts). **0 LOC — state it plainly so the 30% math never counts it** (history M3). Landscape F12: peers keep monoliths and extract at the leaf; role-splitting COSTS LOC (~+547 on Basalt's own numbers) — a review/compile-time win, not an LOC win. `include/ninfer/types.h` (1,058 lines, 106 commits) is the other god-header; `src/core/tp2/` is campaign debris (rename at next touch).

**S7. Guard infrastructure** (history M1): extend `check_docs.py` to `.cu/.h/.cuh`; a static `__global__` name census in `check_duplicate_kernels.py`; `check_unregistered_sources.py` reachability guard; make manifest and `foreach`-basename CMake style agree; adopt Basalt-style one-afternoon CI guards (`check_file_lines.py`, model-layering, ISA isolation — all with `.allow` files). **And: CI currently never builds or tests anything.** Also fix `check_docs.py`'s scan and reconcile the `basic_sources.cmake` stale comment. Landscape F7's switch ledger (entries carry `where: file→text` so an entry cannot outlive its code) is the config-table counterpart.

**Seams that already work — copy these** (code M6): `kernels/context_query/` for attention; `kernels/causal/geometry.h` for geometry tables; `runtime/contract/` for engine sharing; `launcher/gdn_gating.cu` + wrapper for the launcher/wrapper split. Capability resolution: pick ONE clean design — llama.cpp's one-time placement probe at context init, or v2's fail-at-construction; we currently do neither (landscape F10).

---

## 4. The phased plan

**Phase 0 (guard fix, lands WITH phase 1, ~50 LOC added):** extend `check_docs.py` to `.cu/.h/.cuh`; add `check_unregistered_sources.py`; fix `build-system.md` phantom targets; reconcile `basic_sources.cmake` comment. Rationale: every phase-1 item survived because of these blind spots (history M1).

**Phase 1 — the zero-negotiation batch (one commit, ≈11.7k = 11,657–11,717, sum of Tier-0 rows):** Tier 0 items 0.1–0.10. Gate: build + full `ctest` (251 battery) + `check_duplicate_kernels.py` + doc-link check. No behavior change anywhere; every file verified zero-caller. Institutionalize: "code nothing uses is deleted in its own commit" (landscape F3 — peer deletion practice is small, named, and continuous; the backlog is ours, not theirs).

**Phase 2 — low-risk consolidation (rest of cycle 1, ≈6.3–8.0k net, sum of Tier-1 rows 1.1–1.6 = 6,280–8,030):** Tier 1 items 1.1–1.6, sequenced: exhaustiveness test → selector tables; assertion header → bench migration; wire/causal-score; helper dedup; shape-policy table (kills the 52–128 and 33/47 drifts); convert pair. Gate: NEW exhaustiveness test, `--help` smoke, 251 battery, convert pytest.

**Phase 3 — medium-risk consolidation (cycle 1–2, ≈9.6–10.9k net, sum of Tier-2 rows 2.1–2.8 = 9,565–10,940; 8.7–10.2k at 2.2's history low):** Tier 2 items 2.1–2.8, sequenced so prerequisites land first: 35B load-plan test (2.3), 12/2 oracle-matrix row (2.2), serve driver test (2.7), T1 order test (3.5's cheaper half). Gate per item as listed; SASS/register diffs for kernel merges; bitwise decode A/B for causal.

**Phase 4 — the conditional tranches (cycles 2–4, coordinator decision each; ≈6.0–10.1k from rows 3.1–3.6 when all land):** 3.3 disk-KV decision; 3.4 GLM lane decision; 3.1 HC; 3.2 frontend; 3.5 QSA seam; 3.6 engine-common (after its host test). Each is an own-cycle item with its own gate; none is booked in the 30% arithmetic until its precondition lands.

**Phase 5 — the 30% program (cycles 3–6, only if the coordinator commits):** 3.7 legacy-engine retirement (after qwen3_5+qwen4_exp migrate), 3.8 model-pair collapse, 3.9 restored-generation retirement (waves), 3.10 test/bench dedup with golden baselines, 3.11 convert rewrite. Sequencing doctrine: waves, not big-bang (igorls pattern); retire a binary before deleting its body (Strata G10); expect churn ≈ savings in cycle 1, payback in cycle 2 (landscape F15 — upstream's own family campaign made the tree +8% in flight).

**Per-phase deletion quota** (Basalt playbook, L2): a fixed LOC quota per cycle, tracked in a switch ledger; unifications that don't delete their ancestors the same day are the dead-code factory (history T6).

---

## 5. The total LOC arithmetic vs the 30% target

Per-scope honest numbers (30% of scope vs achievable), from code digest Axis 4, cross-checked against history + landscape:

| Scope | LOC | 30% of scope | Achievable (low–high) | % | Notes |
|---|---:|---:|---|---:|---|
| A1 moe | 13,008 | 3,902 | **2,795–3,331** (Path A) | 21–26% | 30% NOT reachable: needs dropping the FP8 lane (1,551) or GLM bring-up (2,870) — both must stay |
| A2 softmax_attention | 17,424 | 5,227 | **1,108–3,200** | 6.4–18% | swing = the grouped_mma codec merge (~930); 30% only by deleting documented `--kv-dtype` options |
| A3 linear+launcher | 49,110 | 14,733 | Tier A **5,980 (12.2%)**; A+B **8,540 (17.4%)**; all-in **12,570 (25.6%)** | ≤25.6% | 30% needs deleting tuning data (1,387 threshold rows + ~2,650 schedule aliases) |
| A4 models | 102,637 | 30,791 | **1,253 → 3,753 → 5,350** | 1.2–5.2% | 30% = deleting a live registered model; the rewrite route (3.8/3.9) is a project, not cleanup |
| A5 runtime/core/artifact | 42,197 | 12,659 | **~415 → ~1,100 → 2,900–3,300** (w/ disk-KV quarantine) | 1–8% | ceiling 14–16% incl. engine merge; 30% unreachable — code is live + tested |
| A6 serve+apps | 14,721 | 4,416 | **~360 → 750 net** | ≤5.1% | 44% is protocol adapters, 19% observability w/ schema-v31 consumers |
| A7 tests+bench | 142,206 | — | **~5,084 (3.6%)** in-cycle | — | tests are the gates, not the arithmetic; 30% = deleting the gates (3.10 is dedup, multi-cycle) |
| A8 include/tools/docs/build | 81,273 | 24,382 | **3,809 → 5,109 → 9,748 → 12,196** | 5–15% | docs have no line-level duplication; amputation required beyond 15% |
| **src/ total** | **≈294,866** | **≈88,460** | **≈11,911–28,501** | **4.0–9.7%** | sum of the A1–A6 achievable column (2,795+1,108+5,980+1,253+415+360 low; 3,331+3,200+12,570+5,350+3,300+750 high); the all-in ceiling ≈28,500 = 9.7% of 294,866 |
| **Tree total** | **≈434,720–490,485** | **≈130,400–147,146** | **≈27,500–30,700 defensible in one cycle (Phases 1–3); ≈60,000–80,000 multi-cycle (Phases 1–5)** | **one-cycle ≈5.6–7.1%; multi-cycle ≈12–16%** | landscape F15 convergent band; % of tree stated against the 434,720–490,485 range |

**Cumulative through the phases (re-derived from the item rows; tree % given against the 434,720–490,485 base range — low % on 490,485, high % on 434,720):**

| Milestone | Cumulative LOC | Cumulative % |
|---|---:|---:|
| Phase 1 (zero-negotiation batch) | ≈11,657–11,717 | ≈2.4–2.7% tree / ≈4.0% of src |
| + Phase 2 (low-risk, 6,280–8,030) | ≈18,000–19,700 | ≈3.7–4.5% tree / ≈6.1–6.7% of src |
| + Phase 3 (medium-risk, 9,565–10,940; 8.7–10.2k at 2.2's history low) | ≈27,500–30,700 | ≈5.6–7.1% tree / ≈9.3–10.4% of src (the lossless ceiling) |
| + Phase 4 (conditional tranches, +6.0–10.1k) | ≈33,500–40,800 | ≈6.8–9.4% tree / ≈11.4–13.9% of src |
| + Phase 5 in full (incl. model collapse at midpoint + test dedup at midpoint, gross of the §2 overlap ledger) | ≈130,000–147,000 | **30% — 130,416 of the 434,720 tree count; 147,146 of the 490,485 count — only here, only multi-cycle** |

**The verdict in one sentence:** 30% is reachable only as a 2–4-cycle program conditional on legacy-engine retirement (~9k), model-pair/family collapse (−25k…−65k), the convert recipe-core rewrite (3–5k), and test/bench dedup with golden baselines (−20k…−65k) — the honest refactor-pass number is **≈4.0% of `src/` bankable now (≈11.7k)**, a **≈9.7% lossless all-in ceiling (≈28.5k)**, and **≈5.6–7.1% of tree in one cycle (Phases 1–3 ≈ 27.5–30.7k)** — with ~60–80k ≈ 12–16% of tree defensible only across Phases 1–5, and any attempt to hit 30% faster necessarily deletes the per-geometry tuning the score gates are fitted on.

---

## 6. Peer-adoption appendix

### Adopt (with LOC impact)

| Pattern | Source | LOC impact | Note |
|---|---|---|---|
| **Per-shape instantiation idiom** (`_body.inc` + `#define Q4_SHAPE` + `static_assert(kShapeCount==N)`) | Basalt `shape.hpp` (48 lines, 3 shapes); quench6k `qwen_shape.cuh` | kills source duplication, not compiled code; enables 3.8 | the escape hatch `shape_is_flash()` shows some paths stay per-shape |
| **Fusion-count golden baselines** (`tests/fusion/<BACKEND>.csv` + nmse gate) | llama.cpp §7 | a 384-line file does a category of our tests' job; prerequisite for any test dedup (3.10) | data-driven case tables too (~24k enumerated cases from one generator) |
| **AGENTS.md layering doctrine** (5 layers, platform boundary private to L1, `supports_*()` banned, one authority per constraint, no compat shims, no white-box mirror tests, bit-exactness banned as acceptance) | upstream v2 | ~0 (interface cost: v2's `include/` doubled) | **quote it rather than inventing our own rules**; our two known violations are exactly its two forbidden leaks |
| **Switch ledger** (entries carry `status/owner/retire_after/retired_in`, `where: file→text`, CI `--check`) | Strata settings register | 1–3k with config-table codegen (F7) | honest cost: status/owner maintenance; after 11,854 commits only 15 switches retired — **instrumented ledgers still do not delete** |
| **Retire a binary before deleting its body** | Strata one-engine move (G10) | sequencing doctrine for mirrors/duplicate entry points | capability word holds migration; packaging guard; saved configs keep running |
| **Waves, not big-bang** (one family per PR) | igorls | n/a (process) | upstream's own 51-commit family campaign made the tree +8% in flight |
| **Tap-as-contract** (drafter reads declared tap, fail-closed) | llama.cpp #33695 / RadixArk #15 | small (config field + select + refuse-unknown); ~2× model-file fallback code budgeted (F10) | our 1.21× spec ratio vs peers' 1.27–1.65× is consistent with the wrong tap; acceptance 29→51% precedent |
| **Cheap numerics gate**: forced-token KL vs exact path over ~10⁴ positions, 95% interval + top-1 agreement + greedy byte-identity hard gate + `VERIFY_DECODE_MATH` control arm | peer spec-decode gating (L3 G6) | ~new test LOC; an order of magnitude cheaper than 12-trial TEB and specific to numerics changes | use for phase-3 kernel merges before spending TEB trials |
| **Quantized drafter** (Q4_0 pack 405.4 → 222.7 MB, "same drafts and same text") | tintero G2 | halves our 419.9 MB drafter; score-invisible | BF16 drafter slower than Q8 |
| **Draft policy, not draft width** (`--draft-conf`, cost-aware window: +2.1–3.8% 5090 / +4.7% GB10) | Strata G4 | new capability, score-neutral by construction | we have no `SpeculativeLengthPolicy` |
| **"New model = config + NumPy oracle + parity harness + fixture"** | tintero `tools/loyal_reference.py` (+1,044 + fixture 1,578) | template for 3.8's parity gate | Qwen3.5 ran inside the Qwen4 engine as a dense configuration |
| **Fast CPU tests as the release pre-gate** | quench6k `ci/check-fast.sh` | process | CI currently builds and tests nothing |
| **Config-table codegen** (`data/flags.toml` + gen.py --check in lint) | Basalt §5.2 | 1–3k | one generated table is the industry pattern (vLLM/TRT-LLM/SGLang all keep explicit tables — the fix is generation/testing, not deletion) |
| **One scale-tensor authority** | ggml #28898 | if NVFP4/FP8 scale handling keeps growing per-kernel | weight→scale map folded into epilogues; backends reject until supported |
| **Staging header for unstable APIs + throw-don't-assert loader doctrine + one layer owns each hparam check** | llama.cpp §7 | process | `src/llama-ext.h` pattern |
| **File-length CI guard** | Basalt (1,000-line cap, 97→5 files) | net COST (role-splitting +547 LOC measured) — review/compile-time win only | classify vendored/exceptions; applies to S6 |

### Reject (with reasons)

| Pattern | Reason |
|---|---|
| **Adopting upstream v2 as a merge/re-land** | 1,489 commits we carry that upstream doesn't; 2.7% path overlap (57/2,136 files); v2 re-implemented our campaign kernels (adoption discards our tuned kernels); no CI/docs/perf numbers; glm5next+inkling2 absent; single author, 11 days old. **Adopt its doctrine, not its tree.** |
| **Template collapse of kernel families across architectures** | No peer does it; per-arch bodies are how new cards arrive (Strata +28,174 in 3 days; tintero new sm_89 kernel). Our per-geometry tuning is what the score gates are fitted on. |
| **"Cut the test sprawl" as deletion** | Parity tests per kernel are mandatory in the peer that does this best (Basalt); our 23% test share is the lineage norm (igorls 27%, giveen 26%). Dedup + golden baselines instead. |
| **Kernel libraries as runtime dependencies** (FlashInfer/FLA/DeepGEMM/ThunderKittens) | Python+torch+Triton stacks (we have neither); DeepGEMM `main` SM90/100 only; ThunderKittens stale, tcgen05-only; numerics contracts not bitwise ("not a bitwise-equivalent rounding contract"; QSA FP8-KV PV-in-FP16 staging — the exact staging that cost us 1.5 TEB points); no PDL in library kernels (FlashInfer GDN projection 9.1–9.2 µs vs our fused 2.1–2.8 µs); closed geometries. **The single candidate probe** (QSA attention-core substitution, −3k…−3.9k, HIGH) is landscape item 9, BF16-KV first, graph-capturable, ≥12-trial TEB. |
| **Community medians as a pass bar** | Basalt's table is a spread (quartiles 421/473/569, 2.5× tolerance) — import the paired-refresh method, not the numbers. |
| **Peer rates as our targets** | Different artifacts/quants/harnesses (peers' 5090 spec quants 13.4–16.6 GB vs our 33.35 GB payload) — compare ratios. Our non-spec 325.1 and prefill 15.5k remain published-class leaders. |
| **Sliced-Q8 K-group staging / PDL combine-as-dependent** | Same classes our rejected-lever ledger already closed. |
| **New model directory for anything on HF** | Every pack/quant/drafter is `qwen4_moe` + `DFlash2DraftModel`; the pair duplication is self-inflicted. |

### Watch list (re-check next cycle)

1. Does `refactor/architecture-v2` merge; does v2 publish tok/s or land glm5next/inkling2?
2. SGLang #56196/#55960/#58344 (SM120 stack re-prices our speculative lead within a cycle); vLLM #71847/#72110/#75337.
3. igorls PRs #81–#104 — prior negative results on our exact kernels/card class; scan before spending a cycle.
4. Basalt v0.8.1; `gdn_commit_lazy`/PLE side-branch numbers.
5. HF: RadixArk PR #15 merge; any second drafter geometry; kenwaylabs FP8-attention packs.
6. FlashInfer `b12x` GDN/QSA/`mtp_feedback` contracts; DeepGEMM `nv_dev` SM120 promotion; FlashQLA SM121 status.
7. The `--ngram-table` reference-recipe interface is absent from our tree (smallest new-capability candidate, cheapest quality experiment — our NF4 table never A/B'd). The reference lane is stale after the 1207 MTP rebuild — re-cut and record source revisions in conversion records.
8. The `.ninfer` container is public with third-party producers (container_version 3, multi-volume contract exercised externally) — any reader/writer refactor has an external compatibility surface.

---

*End of proposal. No code was changed in producing this document.*
