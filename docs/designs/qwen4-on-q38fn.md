# Qwen4 on the Flash-Next (q38fn) codepath

## Why

Qwen3.8-Flash-Next was the preview of Qwen 4. It already owns the hard parts of
the family: HyperConnection streams, GDN/QSA hybrid layers, PLE, native MTP,
Vision, prefix reuse, tiering, serving, and the public `.ninfer` Engine route.
Qwen4-35B-A3B is a smaller instance of the same mathematics, and Qwen4-27B
(dense) and Qwen4-122B+ (MoE) are expected peers. Rebuilding those as a second
family would duplicate the runtime and split the strategic codepath.

The capability is therefore a **Variant extension** of the existing
`qwen3_8_flash_next` family, not a vendored Qwen4 family.

## Shape of the capability

The q38fn family is already templated on a `Variant`. Each model is a package
that supplies:

- `TextConfig` — hidden, layers, HC streams/lowrank, GDN/QSA heads, MoE or
  dense FFN, PLE width/rows, rotary and epsilon;
- `Variant` methods — attention/GDN projections, post-mixer, MTP, graph
  profiles, workspace capacities;
- `LoadPlan` and `ModelView` — the artifact bindings for that instance;
- `Package` — the public Engine-facing identity.

Qwen4 variants are peer packages on that pattern:

| Variant | Geometry | FFN | Status |
|---|---|---|---|
| `qwen4_35b_a3b` | hidden 2048, 40 layers, HC 4/256, QSA 16/2, GDN 16/32, PLE 128 | 256 experts, top-8, intermediate 512 | first target |
| `qwen4_27b` | dense, hidden 2048-class | dense SwiGLU | next |
| `qwen4_122b_plus` | larger hidden/HC/MoE | larger expert banks | follow-on |
| `qwen3_8_flash_next_125b_a6b` | hidden 2560, 48 layers, HC 4/320, QSA 24/2, GDN 16/48, PLE 160 | 512 experts, top-10, intermediate 640 | existing, no regression |

## Family generalization

The family runtime must stop naming one instance's dimensions. The following
become `Variant::TextConfig` values (already added to the 125B config and the
35B scaffold):

- `hidden`, `residual_width = hidden * 4`;
- `ple_width`, `ple_rows`, `ple_shards`, `ple_rows_per_shard`;
- `gdn_key_heads`/`gdn_value_heads`/dims, `query_heads`/`kv_heads`/`head_dim`;
- MoE `intermediate`, experts/top-k, or dense `intermediate`;
- `is_full_attention`, `full_attention_layers`, `gdn_layers`.

The first increment replaced the remaining 2560/10240 literals in the family
runtime (`text_context_impl.h`, `layouts_impl.h`, `program_impl.h`) with
`TextConfig::hidden`/`residual_width`. The 125B build is unchanged.

## Leaves to generalize or port

| Leaf | 125B | 35B / Qwen4 | Source |
|---|---|---|---|
| HyperConnection expand/combine/mix | 2560/320 | 2048/256, FP8 mix | upstream `feat/qwen4` h2048 norm_combine + FP8 mix |
| QSA sparse attention | 24/2, ratio 12 | 16/2, ratio 8 | upstream `HeadGeometry`/`dispatch_head_geometry` |
| MoE | 512×640, NVFP4/EXL3 | 256×512, NVFP4 A16/A4 | upstream h2048_i512_e256_k8 MoE |
| PLE | FP8/NVFP4 160-wide, 320M rows | NF4 128-wide, 160M rows | `qwen4_exp` PLE disk path + upstream width 128/160 |
| GDN input conv | 10240 channels | 8192 channels | upstream FP8 [12288,2048] and Q8 shapes |
| Linear/split | 2560 shapes | 2048 shapes | upstream Qwen4 linear/split shapes |
| FFN | MoE only | dense and MoE | upstream `ffn.cpp` split |

The ops keep their tuned 125B instantiations; Qwen4 adds the 2048/256/16/128
instantiations and dispatches on the registered geometry.

## The decode pipeline as built

The 35B text package runs the family runtime with five decode-side structures and mechanisms
that this variant depends on. The four schedules are Ops under `src/ops` and the launch
mechanism is `src/core/pdl.cuh`; the model graph keeps its op sequence. The
[performance record](../performance.md#qwen4-35b-a3b-the-quality-at-speed-lanes)
carries the measured effect of each.

### The fused MoE chain

At one token the post-mixer is four launches per layer through `ops::moe`'s
`h2048_i512_e256_k8` NVFP4 family: `router_vector` -> `select_routes` -> `nvfp4_vector_gate`
-> `nvfp4_vector_down`. The shared expert (Q8 group-32 row-split, the loader's form) is fused
into the routed gate and down instead of being launched as its own pair:

- the gate's route-0 blocks carry the shared gate/up row, one row per warp — the same row
  mapping as the standalone `shared_vector_gate`, with the shared accumulation order and the
  FP32 activation materialization unchanged;
- the down distributes the shared rows over its routed warps and writes
  `initial + routed + beta*shared` in one epilogue, the same expression and order as the
  standalone `shared_vector_down`.

The fusion is the `SharedQ8` template parameter of the two kernels; the separate
`shared_vector_gate`/`shared_vector_down` launches are gone (80 fewer launches per token). It
requires the FP32 Vector shared algorithm, which the h2048 shape policy selects at 16 tokens
and below; larger token counts keep the separate shared kernels. Since the cycle-5
class-boundary closure, the same plan serves the width-1 decode and the multi-token verify
with one class at every width: the routed experts take the W4A16 vector path for `tokens <=
16`, the router runs the TokenTile algorithm below 47 tokens, and one select path serves all
widths — the router scores, ids and coefficients and the layer-0 MoE output are bitwise
between the width-1 decode and the width-6 verify. The width-8 shared-expert cliff the policy
used to carry at `tokens < 8` is gone with it.

The down's routed dot takes the reference's BF16 product path (`cvt.rn.bf16x2.e2m1x2` plus
`mul.rn.bf16x2`) and loads the FP32 activation as four 16-byte vectors instead of sixteen
scalar loads. The per-output FMA order (lane `l` walks groups `l, l+32`; features `0..15`;
`warp_reduce_sum<32>`) and the warp tree are unchanged, and an E2M1 × E4M3 product is exact in
both FP16 and BF16, so the down's output is bitwise against the shipped kernel (0/2048 on a
real decode token).

### The two-launch HyperConnection block

At one token with row-scaled FP8 down and up projections, `launch_fp8_hc_stream_block` replaces
the four-launch decode block with a pair:

- `hc_combine_stream_down` (170 CTAs) combines the previous block into the state, computes the
  gated RMSNorm and the down projection's partials. It reads the state but never writes it —
  every row group reads the same state, so an in-place combine would race — and the combined
  residual is staged instead.
- `hc_up_stream_mma` (256 CTAs) stages the whole up matrix as BF16 in shared memory **before**
  its dependency wait, then finishes the up projection, the gate mix and the injection, and
  copies the staged residual into the state after the wait.

The two boundaries that are this tree's, not the reference's, are preserved: the down row is
represented in BF16 before the 0.25-scaled SiLU, and the up gate logit in BF16 before the
sigmoid. The reference applies both in FP32. The combine, norm and injection keep this tree's
exact expressions and reduction order, so the block's normalized values and injection partials
are bit-identical to the unfused route's; only the two projection accumulations change order.

### The fused GDN input block

`gdn_conv_control_kernel` (768 CTAs, 16 rows each) is the GDN decode input block as one launch:
the FP8 qkv and z projections, the causal convolution with its state publish, and the a/b
control dot with g/beta gating, in one SIMT kernel. Blocks 0-7 also carry the 64 control rows,
one per warp (rows 0-31 the a projection, 32-63 the b). It replaces four launches per GDN layer —
`project_control_gating`, the qkv projection, the z projection and
`causal_conv1d_snapshot_decode` — while the recurrence (`packed_batch`) remains its own launch,
as in the reference. The convolution epilogue and the state publish are bit-identical to the
unfused route's; the `a_log`/`dt_bias` boundary keeps this tree's BF16 rounding of the control
dot.

### The fused QSA decode projection set

At one token the QSA decode projections are one narrow launch plus the packed query/gate as its
programmatic dependent. The four narrow projections (key, value, index-query, index-key) are
mutually independent and run the same sliced-K MMA body, so
`launch_fp8_qsa_decode_projections` fuses them over their concatenated 1,664 parent rows. An
`Fp8SegmentedRows` policy gives each segment its own FP8 code and BF16 scale planes and selects
the segment once per 16-row CTA tile; the per-row arithmetic, K split, reduction trees and
output scale are unchanged, so the fusion is bitwise (0/9856 words over all six outputs). The
packed query/gate stays a dependent of the fused grid. The route guard is unchanged: only the
35B FP8 T=1 selected-index lane takes this path, and prefill, the q4g64 quality lane, the 125B
lane and the reused-index path keep their routes.

### Programmatic dependent launches

The fused schedules overlap their launches with programmatic dependent launch (PDL), and the
mechanism is the part that is easy to get wrong:

- A consumer is launched with `pdl::launch_dependent`, which is `cudaLaunchKernelEx` plus the
  `cudaLaunchAttributeProgrammaticStreamSerialization` attribute. The launch happens **inside**
  stream capture, so CUDA records the attribute on the graph node at creation time and replay
  keeps it.
- Every producer CTA calls `pdl::trigger_dependents()` (`cudaTriggerProgrammaticLaunchCompletion`)
  at entry, one call per CTA, and every consumer acquires before its first producer-data read:
  `pdl::wait_for_dependencies()` (`cudaGridDependencySynchronize` plus a fence), or the bare
  `cudaGridDependencySynchronize()` on the one edge a dedicated stress proved the fence
  unnecessary (the HC down -> up edge: 7200 runs across both acquire forms, two producer shapes
  and the hoisted-acquire control, 0 mismatches). The fused kernels use one fence per CTA carried
  by `__syncthreads()`, the same acquire for a fraction of the fence cost.
- The `cudaGraphKernelNodeSetAttribute` route for this attribute is **invalid by design**: CUDA
  13.4 returns `cudaErrorInvalidValue` because the attribute is valid for launches only, and a
  re-apply after capture applies to zero nodes. It is not a fallback; a graph node that was not
  created with the attribute cannot gain it.

The edges, and where each side sits:

| Edge | Producer trigger | Consumer acquire | Starts/token |
|---|---|---|---|
| HC down -> up | `hc_combine_stream_down`, entry | `hc_up_stream_mma`, after the up-weight staging (bare acquire) | 80.59 |
| HC up -> GDN input | `hc_up_stream_mma`, entry | `gdn_conv_control`, entry | 29.85 |
| router -> select | `router_vector`, entry | `select_routes`, before the first score read | 39.80 |
| select -> gate | `select_routes`, entry | `nvfp4_vector_gate`, after the shared Q8 row | 39.80 |
| gate -> down | `nvfp4_vector_gate`, entry | `nvfp4_vector_down`, entry | 39.80 |

`nvfp4_vector_down` has no trigger: nothing in the stream is launched as its dependent. The
gate's wait sits after its shared Q8 row because that row is the only producer-independent work
in the chain; hiding it is the whole busy-time saving of that edge.

**The h2048 router -> select edge is retired.** The cycle-5 class-boundary closure replaced the
decode vector router with the token-tile router and one select path at every width, and the
h2048 shape policy now sets `.programmatic = false` on the router plan: for the NVFP4 h2048
recipe the router -> select edge in the table above is an ordinary serialized launch at every
token width. This is numeric-neutral — the router's trigger and the select's acquire are both
compiled out on that edge — and every speed quoted in this document and in the cycle-5 evidence
reports was measured with the edge off. The integer recipe's router -> select edge (the q4g64
lane) and the remaining h2048 edges (select -> gate, gate -> down) are unchanged. The overlap
intent for the h2048 router -> select edge is documented as retired: restoring it is a
future-cycle item that needs a re-proven acquire and a re-measurement before any speed is
re-quoted with it on.

The bare acquire on the HC down -> up edge is the settled form, re-verified in cycle 5 against
the 1214 kernel review's finding #4: the bare `cudaGridDependencySynchronize()` is the acquire
(on sm_120a it compiles to `ACQBULK`), 21,165 perturbed stress runs of the dedicated harness
produced 0 stale reads with the no-wait control failing 824/1,125, and the fence stays off
(the rejected-lever ledger in [performance.md](../performance.md) carries the full rebuttal).

### The cycle-5 prefill state

The prefill path of this variant is deterministic as of `918fbeda1`: the logits are bitwise
run-to-run and across chunk shapes (1,024 through 16,384 on the 8K prompt; 1,024 vs 16,384 at
253K). Three mechanisms carry it: the PLE BF16 projections run the registered fixed-reduction
kernels instead of cuBLAS and the PLE `reduce_sum` broadcast race is barriered; the QSA
selection runs in 256-token windows and the attention in 1,024-token chunks, which caps the
35B QSA workspace at 0.673 GiB at the 253K anchor (total model GPU workspace 6.14 → 1.86 GiB)
and lets the auto-fit reach the 16,384 resident-expert ceiling; and the prefill score kernel
packs four query tokens into the 16 MMA rows, bitwise, 2.83× at the 253K anchor. The prefill
down product writes BF16 token-major pair rows with an assignment-order combine at `tokens >
128` instead of accumulating with atomics.

The open items from the 1214 kernel review — including the round structure, the remaining
decode↔verify class boundaries, the capture traps and the structure debt — are tracked, with
their cycle-5 dispositions, in [cycle6-candidates.md](cycle6-candidates.md).

### Which artifact classes take the fused routes

The guards are per kernel and per geometry, not per recipe:

| Artifact class | Post-mixer | HyperConnection | GDN input block |
|---|---|---|---|
| `q4g64` (BF16 dense, groupwise-int experts) | integer `token_gate_up`/`token_down`; takes only the router -> select edge | BF16 weights -> unfused combine/norm, GEMV and `gate_mix_injection_decode` | BF16 dense -> the unfused trio |
| combined NVFP4 experts + FP8 dense (the speed lane) | the fused h2048 NVFP4 chain; the router -> select edge is retired (see the PDL note), the other two edges hold | FP8 row-scaled down and up at one token -> the two-launch block | FP8 row-scaled qkv/z with BF16 control rows at batch 1 -> `conv_control` |
| 125B (2560) | the h2560 block-scaled `control_shared` path, or the EXL3 `sparse_moe` route | 2560/320 -> its existing route (the block is instantiated for 2048/256 only) | 2560 geometry -> its existing route |

The q4g64 lane takes the router -> select edge because the routing dispatch is shared between
the integer and NVFP4 recipes; its cost is a ~1 µs select stall against a deleted launch gap,
and its wall clock is flat. The 125B keeps its own `flash_next_moe` dispatch and its EXL3 route
(the `sparse_moe` path marked by a non-null `exl3_routed_gate` payload); the 35B has no EXL3
route.

## Converter and artifact

The converter emits the q38fn artifact vocabulary (`text/layers/N/...`,
`attention_hc`, `moe_hc`, `gdn`, `attention`, `moe`, `ple`) with the Qwen4
geometry. The 35B source is `Qwen/Qwen4-35B-A3B` (BF16 base), with the same
expert bank, PLE and Vision components; the current recipe emits no MTP component.
The A16 route is the first target; the A4 route needs per-layer activation divisors.

## Milestones

Milestones 1-3 are delivered for the 35B text package, and the decode pipeline above is the
built state: the package runs, the artifacts serve, and Vision is bound. The current 35B recipe
emits no MTP component, so the package refuses the mtp feature. The 27B and 122B+ peers remain
open.

1. **Family geometry** — config fields, literal removal, 125B no-regression
   build. (delivered in this increment)
2. **35B text package** — `qwen4_35b_a3b` Variant, LoadPlan, ModelView, HC/QSA/
   MoE/PLE leaves; build and text smoke test.
3. **35B artifact** — q38fn converter recipe and artifact on `/nfs`.
4. **Vision and MTP** — the 35B components on the same package.
5. **27B dense** — dense FFN Variant, same runtime.
6. **122B+ MoE** — larger Variant, same runtime.

Each milestone keeps the 125B baseline build and smoke green.
