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

## Converter and artifact

The converter emits the q38fn artifact vocabulary (`text/layers/N/...`,
`attention_hc`, `moe_hc`, `gdn`, `attention`, `moe`, `ple`) with the Qwen4
geometry. The 35B source is `Qwen/Qwen4-35B-A3B` (BF16 base), with the same
expert bank, PLE, Vision and MTP components. The A16 route is the first target;
the A4 route needs per-layer activation divisors.

## Milestones

1. **Family geometry** — config fields, literal removal, 125B no-regression
   build. (delivered in this increment)
2. **35B text package** — `qwen4_35b_a3b` Variant, LoadPlan, ModelView, HC/QSA/
   MoE/PLE leaves; build and text smoke test.
3. **35B artifact** — q38fn converter recipe and artifact on `/nfs`.
4. **Vision and MTP** — the 35B components on the same package.
5. **27B dense** — dense FFN Variant, same runtime.
6. **122B+ MoE** — larger Variant, same runtime.

Each milestone keeps the 125B baseline build and smoke green.
