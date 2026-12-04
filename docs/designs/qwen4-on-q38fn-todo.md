# Qwen4 on q38fn — execution todo

Final deliverable: Qwen4-35B-A3B runs on the `qwen3_8_flash_next` family in this
repo, and the 27B dense and 122B+ MoE variants are peer packages on the same
runtime. The 125B Flash-Next baseline stays green throughout.

## M0 — foundation (done)

- [x] Online source identified: `Neroued/ninfer` `feat/qwen4`.
- [x] q38fn family geometry moved to `Variant::TextConfig`:
      `hidden`, `residual_width`, PLE width/rows/shards.
- [x] Remaining 2560/10240 literals removed from the family runtime.
- [x] 35B `TextConfig` scaffold.
- [x] 125B build green.

## M1 — Variant leaf hooks

The family runtime currently calls the 125B `flash_next_*` and
`hyperconnection_*` ops directly. Route each leaf through `Variant` so a package
can supply its own geometry implementation.

- [x] HC: `hyperconnection_repeat`, `add_repeated`, `mean`, `mix`,
      `combine_mix`, `combine`.
- [x] QSA: `flash_next_qsa` and its index/selection controls.
- [x] GDN: `flash_next_gdn`, replay-record and batch-update paths.
- [x] PLE: `flash_next_ple`, `ple_batch_update`, `ple_replay_record`.
- [x] 125B package implements each hook with the existing op (no behavior change).
- [x] 125B build green (smoke deferred: the 125B artifact needs the GB10/two-GPU lane).

## M2 — 35B leaves

- [ ] HC 2048/256: port the upstream `gated_residual` h2048 norm_combine and
      FP8 mix; adapt to the q38fn HC weights.
- [ ] QSA 16/2 ratio-8: port the upstream `HeadGeometry<16,2>` and
      `dispatch_head_geometry` sparse GQA.
- [ ] GDN 16/32: use the generic `gated_delta_net` + input-conv path.
- [ ] PLE NF4 128: reuse the `qwen4_exp` NF4 disk path generalized to 128.
- [ ] MoE 256×512: use the generic MoE op or port the upstream
      `h2048_i512_e256_k8` NVFP4 bank.
- [ ] Dense FFN variant for 27B.

## M3 — 35B package

- [ ] `qwen4_35b_a3b` Variant (methods, graph profiles, workspace capacities).
- [ ] LoadPlan/ModelView binding the 35B artifact vocabulary.
- [ ] Package/registry/CMake wiring.
- [ ] Text build and smoke test.

## M4 — artifact and converter

- [ ] q38fn converter recipe for Qwen4-35B-A3B.
- [ ] Artifact on `/nfs` with README/SHA256SUMS.
- [ ] Text smoke result recorded.

## M5 — Vision and MTP

- [ ] Vision component on the 35B package.
- [ ] Native MTP component.

## M6 — peer variants

- [ ] `qwen4_27b` dense package.
- [ ] `qwen4_122b_plus` MoE package.
