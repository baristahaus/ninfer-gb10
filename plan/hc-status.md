# HyperConnection at 2048/256 — status

Branch `w/hc`, commits `f7aa1f2c9` (launcher) and `af6088fb0` (h2048 gated-residual mix leaves).
Worktree clean. Hardware/toolchain for all runs below: RTX 5090 (`sm_120a`), CUDA 13.4, build tree
`build/w-ops` (Release, Ninja).

## What changed

The HyperConnection routes no longer hardcode the Qwen3.8 Flash-Next 125B-A6B shape.

`f7aa1f2c9` — `src/ops/launcher/hyperconnection.cu`, `hyperconnection_math.cuh`,
`src/ops/linear/projection/fp8/fp8_flash_next.{h,cu}`, `include/ninfer/ops/hyperconnection.h`:

- Geometry is a value at the boundary and a type inside: `Shape{hidden, rank}` and
  `Geometry<Hidden, Rank>`, instantiated as `Hc2560 = <2560, 320>` (Flash-Next 125B-A6B) and
  `Hc2048 = <2048, 256>` (Qwen4-35B-A3B on the Flash-Next family runtime).
- Every kernel is templated on it: repeat / add-repeated / mean, grouped RMSNorm and the combine
  variant (per-thread register count is `Hidden / 256`, ten for 2560, eight for 2048), the gate-mix
  and injection kernels, the FP8 down-SiLU and up-mix launches (`Fp8Geometry<Rank, 4*Hidden>` and
  the reverse), and the shared `gate_mix_position` / `finish_injection` mathematics. Explicit
  instantiations exist for both pairs in both translation units; the header carries
  `extern template` declarations so callers bind one definition.
- No fixed-size buffers were added. The row policy is `Fp8StreamQuadRows<Hidden>`, the sliced-K warp
  counts derive from `K = 4 * Hidden`, the decode gate-mix grid from `Hidden`.
- Workspace sizing is per geometry: the public query is now
  `hyperconnection_mix_workspace_capacity_bytes(HyperConnectionGeometry, tokens, with_injection)`.
  `TextConfig::hc_rank` was added to both packages (320 and 256) because the low-rank width is not
  derivable from the hidden width, and the family layouts (`impl/runtime/layouts_impl.h`, two sites)
  pass `{TextConfig::hidden, TextConfig::hc_rank}`.
- Dispatch and rejection: the mix and combine-mix routes derive the pair from the four-stream state
  width (`ne[0] / 4`) and the Down matrix row count — not from a token column of the state. A pair
  with no instantiation throws `std::invalid_argument` naming the widths and the supported set
  before any kernel is selected; the per-geometry validators name the route they were dispatched on.
- The 2560/320 route is the same instantiation as before: same FP8 schedules
  (`HcDownGemv`, sliced-K token tiers), same capacity arithmetic, same kernels.

`af6088fb0` — `src/ops/gated_residual/mix/**` (the imported h2048 mix leaves, namespace
`ops::detail::hc::mix`), its bench and its test suite: the same treatment for the sibling BF16
route. `Shape{width, rank}` and `Geometry<Width, Rank>` replace `kWidth = 2560` / `kRank = 320` in
the operand resolver and catalog, the per-target (`rtx5090`, `dgx_spark`) selects and route tables,
the GEMV / MMA / TMA up-mix kernels, the workspace sizing and the FP8 dispatch. Cases are generated
for both geometries.

## What the FP8 path at 2048/256 needed

- Both FP8 projection problems in the geometry: down `[rank, 4*hidden]`, up `[4*hidden, rank]`, with
  the row-scale epilogue and the gate-mix epilogue reading the geometry instead of 10240/320.
- `Hidden % 128 == 0` for the quad-row epilogue policy (2048 satisfies it; asserted through the
  instantiation set, and the group size asserts `Hidden % 256 == 0`).
- Sliced-K warp counts for `K = 8192` (down) and `K = 256` (up) instead of 10240/320; derived from
  the geometry, so the token tiers 8/16/32/64 keep the same schedule selection rule.
- A per-geometry workspace so a 2048-wide model reserves its own normalized/low-rank/injection
  scratch rather than the 125B block, and `hc_rank` in the variant config to make that size
  expressible.
- Explicit launch instantiations in `fp8_flash_next.cu` plus the launcher dispatch, since the FP8
  leaves are compiled per geometry rather than shape-checked at run time.

## Test results

| Check | Result |
|---|---|
| `ninja -C build/w-ops -k 0` (whole configured tree, sm_120a) | builds; only `ninfer_host_timing_test`'s dependency-scan step fails (`src/core/nvtx.h` → `nvtx3/nvToolsExt.h` not on that target's include path). Pre-existing and unrelated to these commits. |
| `build/w-ops/tests/ninfer_hyperconnection_math_test` | `hyperconnection math: ok` — shared elementwise math and the fused FP8 up-mix epilogue, at 2560/320 |
| `build/w-ops/tests/ninfer_gated_residual_test` | `OK 529 cases, 0 skipped, 26.05 s` — every mix case generated for both `2560/320` and `2048/256`, against the suite's FP64 oracle |

## What remains

1. **The FP8 h2048 mix is not verified against real weights.** No test or bench binds artifact
   weights: `tests/ops/gated_residual/` has no FP8 case at all (the 529 passing cases are BF16
   patterns) and nothing in that suite reads a `.ninfer`. The FP8 down-SiLU / up-mix route at
   2048/256 therefore compiles and is instantiated but has no numerical evidence — the item asked for
   as commit (2) stays open. The 35B artifact is present
   (`~/qwen4/artifacts/qwen4_35b_a3b_q38fn.ninfer`, multi-volume) but its HC tensor names and
   quantization types were not inspected here: the accompanying conversion report is a 1.3 KB summary
   with no tensor inventory, so the first step of that verification is to read the artifact's own
   descriptor for the `fp8_e4m3fn_row_bf16` HC down/up pair and bind it.
2. **The launcher's own end-to-end mix test is not built here.**
   `tests/ops/test_hyperconnection.cpp` (the legacy single-file suite, now parameterized over both
   geometries × BF16/FP8 with a geometry-rejection case) is not in `build/w-ops`' target set, and the
   shared reference table `tests/reference/hyperconnection_cases.json` has no geometry field. It is
   committed in its updated form but uncompiled and unrun; the same cases under the harness table are
   the intended live route.
3. No post-change 125B timing. `bench/ops/flash_next_hc_bench` was updated for the new capacity
   signature but not re-run; the 2560/320 code is the same instantiation, which is an argument, not a
   measurement.
4. The 35B engine route is still absent: `src/models/qwen4_35b_a3b` is not in CMake and has no
   HC/QSA/PLE/MoE leaves, so nothing exercises 2048/256 through the Program, and the 27B-class and
   125B regression baselines are untouched by these commits.
