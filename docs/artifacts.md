# Artifacts — the Qwen4-35B-A3B inventory

None of the serving artifacts live in git (30+ GB each). This page is the inventory: what
exists, what each one carries, where it is staged, its size and checksum, how it was
produced, and how it was validated.

## The lanes

| Artifact | Carries | Serve flags | Status |
|---|---|---|---|
| `qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2` | text + vision + DFlash2 | `--spec dflash2 --draft-tokens 7 --vision` | **the base** — staged on the tank |
| `qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2` | text + DFlash2 | `--spec dflash2 --draft-tokens 7` | staged on the tank |
| `qwen4_35b_a3b_q38fn_nvfp4_fp8` | text + MTP | `--spec mtp` | staged on trueno (`~/qwen4/artifacts/`) — the MTP speed lane |
| `qwen4_35b_a3b_q38fn_q4g64` | text + MTP (quality first) | `--spec mtp` | **not currently staged** — rebuild from the recipe if needed |

Split artifacts travel as two files: the `.ninfer` and a `.part-0001` companion. Keep both
in the same directory. Never serve from network storage — copy to local NVMe first (the
loader blocks uninterruptibly on NFS).

## Where they are staged

**The tank** (`/nfs/ninfer-gb10/cycle4-stage1/`, mounted on trueno):

- `qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2.ninfer` + `.part-0001` + `.conversion.json`
- `qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2.ninfer` + `.part-0001` + `.conversion.json`
- `REPORT.md` — the vision artifact build record and validation transcript

**trueno** (`~/qwen4/artifacts/`):

- `qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer` + `.part-0001` + `.SHA256SUMS`
- `qwen4_35b_a3b_q38fn_nvfp4.ninfer` + `.part-0001` + `.SHA256SUMS` + `.conversion.json`

## Sizes and checksums (SHA-256)

| File | Bytes | SHA-256 |
|---|---:|---|
| `..._vision_dflash2.ninfer` | 32,000,000,000 | `777c9b7acea29fe533246da4d5c896e2775764d6e2db1cada32ee73ecd715750` |
| `..._vision_dflash2.ninfer.part-0001` | 2,060,130,995 | `5c30873ecd57c9c453b71fb9446a94b68b91548568e8a4ca7c61f3c49ab15c43` |
| `..._dflash2.ninfer` | 32,000,000,000 | `b26113514b16a4c115c29f79f6308b82a975104294938c8c40dad5116b7b9da2` |
| `..._dflash2.ninfer.part-0001` | 1,779,338,496 | `62dfc10535c28150f5e83aed7fce456b118fc1db4c7c242af7535333b911a347` |
| `..._nvfp4_fp8.ninfer` | 32,000,000,000 | `f8001ecedb79c22b02c7a296cb20ff9488abed6b941bcf1667d6084f36077bf5` |
| `..._nvfp4_fp8.ninfer.part-0001` | 1,349,526,272 | `d76e0524a5c151a412c7c000ae3e44655c5db8e35408429dab5ab345d2d66e22` |

The `nvfp4_fp8` hashes are from its checked-in `SHA256SUMS` beside the artifact on trueno.
The others were computed 2026-12-19 from the staged copies. Verify a copy with:

```sh
sha256sum -c SHA256SUMS
```

## Provenance — how each was produced

**The source model**: `Qwen/Qwen4-35B-A3B`, revision `849378c8db0d4537` — multimodal
(`Qwen4MoeForConditionalGeneration`, `image_token_id` 248056, `video_preprocessor_config`).
The NVFP4 weights come from `RadixArk/Qwen4-35B-A3B-NVFP4`.

**`..._vision_dflash2`** — built 2026-12-18 on a GB10 (gx10-4791) by the twoFive operator.
Recipe `qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2-v1`. The text + DFlash2 payload is
byte-identical to the cycle-5 serving artifact (`..._dflash2`); the vision tower was copied
byte-for-byte from the a16-lineage artifact (recipe `qwen4_35b_a3b_a16`, same source
revision), with `model_type` rewritten to `qwen3_8_flash_next_vision` and `uses` regenerated
for the current binder. Build tool: `add_vision.py` (artifact-to-artifact, mirrors the repo's
`dflash2_add.py`). Payload 34,059,475,635 bytes = base 33,778,901,920 + vision tower
280,673,715. Full record: `REPORT.md` beside the artifact; a copy with a status note is in the
repository — [designs/qwen4-vision-artifact-report.md](designs/qwen4-vision-artifact-report.md).

**`..._dflash2`** — recipe `qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2-v1`, the cycle-5 DFlash2
lane (tool rows at ~477 tok/s, prefill 15.5k).

**`..._nvfp4_fp8`** — the MTP speed lane (325.1 tok/s decode on the RTX 5090, tool-use score
91.99 ± 0.95 against the 91.3 bar).

**`..._q4g64`** — the MTP quality lane (score 93.4, 187 tok/s on the RTX 5090). Not currently
staged; the conversion recipe and the `docs/weight-conversion.md` path reproduce it.

## Validation — measured on the GB10

The base artifact (`..._vision_dflash2`), served on a GB10:

- text: "What is 17*23?" → `391`
- images: red / blue / green → `Red` / `Blue` / `Green`; a red|blue composite → described
  correctly
- with `--spec dflash2 --draft-tokens 7 --vision`: the image round-trips pass with drafting
  active; sustained decode **199.8–205 tok/s** at acceptance ~0.45; 8 concurrent validated
- with `--vision` alone (no spec): sustained decode 65.6 tok/s

The MTP lane (`..._nvfp4_fp8`): 325.1 tok/s decode on the RTX 5090, score 91.99 ± 0.95.

## How to get an artifact

1. **From the tank** (the fleet): copy to local disk (never serve from NFS), keep the
   `.ninfer` + `.part-0001` together, carry the `.conversion.json` with it.
2. **Convert your own weights**: see [weight-conversion.md](weight-conversion.md); the recipe
   ids are above.
3. **Verify**: check the SHA-256 against the table before serving.
