# HyperConnection at 2048/256 — status

Branch `w/hc`, commits `f7aa1f2c9` (launcher), `af6088fb0` (h2048 gated-residual mix leaves) and
`b65cb9fb9` (geometry dispatch on the engine-side BF16/FP8 down/up projections). Worktree clean.
Hardware/toolchain for all runs below: RTX 5090 (`sm_120a`), CUDA 13.4, build tree `build/w-ops`
(Release, Ninja, `NINFER_BUILD_ENGINE=ON` — it was configured with the engine off, and the
HyperConnection Op test is registered under the engine-gated test block, so it had to be enabled to
build and run that test).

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
| `build/w-ops/tests/ninfer_gated_residual_test` | `OK 529 cases, 0 skipped, 27.19 s` — every mix case generated for both `2560/320` and `2048/256`, against the suite's FP64 oracle (run again after `b65cb9fb9`: 529 cases, 26.7 s and 27.2 s, unchanged) |
| `build/w-ops/tests/ninfer_hyperconnection_test` | `OK HyperConnection` — the launcher's own suite: both geometries × BF16 and FP8 projections × T ∈ {1, 2, 3, 8, 9, 16, 20, 24, 32, 33, 65} against the FP64 oracle, plus the geometry-rejection cases (uninstantiated pairs refused with the numbers in the message). This is the 2048/256 end-to-end mix/combine-mix evidence, and it is what `b65cb9fb9` was needed for |
| `ninja -C build/w-ops -k 0` after `b65cb9fb9` | only the three experimental `qwen4_exp` PLE targets fail (`UploadSlots` constructor drift in `tests/models/qwen4_exp/ple/...` and `bench/.../ple/disk_prepare.cpp`); untouched by these commits |

## The engine-side projection routes (commit `b65cb9fb9`)

Independent verification found the last frozen shape: `launch_bf16_hc_down_silu_decode` hardcoded
`Bf16GemvGeometry<320, 10240>` and the small-T family registered only `HcDown` (320, 10240), so a
2048-wide state reached `finish_mix` (the `tokens == 1` branch and the T ≤ 16 fused branch) with no
BF16 route at all. Fixing only those two entry points was not enough to run the route, and the
committed change is wider than the reported defect in two ways:

- The **up** projection is reached through the shared BF16 dispatch, not through a HyperConnection
  entry point, so `(8192, 256)` had to be admitted in `bf16_dispatch.cpp`, the decode-GEMV table and
  the MMA table, and registered as `HcUp2048` in the small-T family. The test failed with
  `bf16 linear: unsupported shape or T (n=8192, k=256, t=1)` until that was done.
- The **FP8** up projection at 2048/256 needs a generic shape outside the fused 2..64-token window
  (decode and prefill widths), so `src/ops/linear/projection/fp8/shapes/n8192_k256.cu` adds
  `kFp8ProjN8192K256` on the Flash-Next dense FP8 route, appended to the lookup table and
  `sources.cmake`. Without it the same suite failed with
  `fp8 linear: unsupported shape N8192K256`.

The FP8 **down** projection needed no generic shape: `finish_mix` runs the fused FP8 down+SiLU at
every token count, and that launch is already geometry-instantiated.

## What remains

1. **No artifact-weight evidence yet.** The 2048/256 FP8 mix and combine-mix are now numerically
   qualified against the launcher suite's FP64 oracle (`ninfer_hyperconnection_test`,
   `OK HyperConnection`), which is the semantic check the route needs. What is still missing is a run
   on the real bindings: no test or bench reads a `.ninfer`, so the artifact's own
   `fp8_e4m3fn_row_bf16` HyperConnection down/up tensors have not been pushed through the route. The
   35B artifact is present
   (`~/qwen4/artifacts/qwen4_35b_a3b_q38fn.ninfer`, multi-volume) but its HC tensor names and
   quantization types were not inspected here: the accompanying conversion report is a 1.3 KB summary
   with no tensor inventory, so the first step of that verification is to read the artifact's own
   descriptor for that HC down/up pair and bind it.
2. No post-change 125B timing. `flash_next_hc_bench` was updated for the new capacity
   signature but not re-run (the bench has since been deleted unregistered); the 2560/320 code is the same instantiation and the 529-case mix suite
   and the launcher suite both still cover it at their previous counts, which is an argument, not a
   measurement.
3. The experimental `qwen4_exp` PLE tests and bench do not compile on this branch
   (`UploadSlots(DeviceContext&, int, int)` and `kEmbeddingBytes` no longer exist). Pre-existing,
   outside this slice, and untouched by these commits.
4. The shared reference table `tests/reference/hyperconnection_cases.json` still has no geometry
   field, so the harness-driven cases remain single-geometry; the launcher's own suite now carries
   both geometries directly.
5. The 35B engine route is still absent at the family level: `src/models/qwen4_35b_a3b` is not in
   CMake and has no
   HC/QSA/PLE/MoE leaves, so nothing exercises 2048/256 through the Program, and the 27B-class and
   125B regression baselines are untouched by these commits.
