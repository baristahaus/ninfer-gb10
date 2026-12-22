> **Status note (2026-12-19):** the runtime limitation recorded in the last section — `--spec dflash2 --vision` refusing at request time — was fixed by the staged multimodal prefill (commit `3cd34566b`, the `prefill_chunk` overload). The combined lane now serves, validated end to end (see [docs/artifacts.md](../artifacts.md) and the GB10 section of [docs/performance.md](../performance.md)). The transcript below is the vision-only baseline recorded before that fix; its numbers stand for `--vision` without speculation. No artifacts are distributed — build them from source with the tools in this repository; the step-by-step chain and expected checksums are in [docs/artifacts.md](../artifacts.md). `add_vision.py` now lives in `tools/convert/qwen4_35b_a3b/`. The fleet paths below are the historical build record.

# Qwen4-35B-A3B vision artifact — validation transcript & build record
# twoFive (control), built on twoEight (a free GB10), 2026-12-18

## Deliverable
- Artifact: twoEight:~/artifacts/qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2.ninfer
  (+ .part-0001; 32,000,000,000 + 2,059,911,603 bytes; payload 34,059,475,635 = base 33,778,901,920
   + 280,673,715 vision tower)
- conversion.json: same path + ".conversion.json" (recipe_id
  qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2-v1)
- Components: [text, vision, dflash2] — text+dflash2 byte-identical to the fleet's serving artifact
  (qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2, cycle-5), vision copied byte-for-byte from the a16-lineage
  artifact (recipe qwen4_35b_a3b_a16, same source revision 849378c8db0d4537), with model_type
  rewritten to qwen3_8_flash_next_vision and uses regenerated for the current binder.
- Build tool: ~/ninfer-gb10/add_vision.py on twoEight (artifact-to-artifact, mirrors the repo's
  dflash2_add.py pattern; the source now lives in tools/convert/qwen4_35b_a3b/add_vision.py)

> **Note (2026-12-22):** the `.part-0001` byte count above (2,059,911,603) is from this earlier
> build. The final recorded artifact is 2,060,130,995 bytes with SHA-256
> `5c30873ecd57c9c453b71fb9446a94b68b91548568e8a4ca7c61f3c49ab15c43`, as in
> [docs/artifacts.md](../artifacts.md).

## Serving results (twoEight, port 8000, keyless, model id qwen4-35b-a3b-q38fn)
GET /v1/models → {"id":"qwen4-35b-a3b-q38fn","max_model_len":1048576,...}  (1M context, not 32k)

WITHOUT a speculative backend (--vision, no --spec):
  text "What is 17*23?"      -> '391'
  image red/blue/green 96px  -> 'Red' / 'Blue' / 'Green'  (0.6-1.1 s, 96 prompt tokens)
  red|blue composite         -> 'The image is divided vertically into red on the left and blue on
                              the right.'
  sustained decode           -> 200 tok in 3.0 s = 65.6 tok/s

WITH --spec dflash2 --draft-tokens 7 --vision:
  text works (109 tok/s on a short answer; drafter acceptance 0.53 on the mixed probe)
  ANY image request -> HTTP 500. The worker fails loudly and correctly:
    "[engine] WORKER INVARIANT: DFlash staged multimodal prefill is unavailable"
  Root cause (engine, not artifact): src/models/qwen3_8_flash_next/impl/runtime/
  text_prefill_impl.h:84-86 — prefill_multimodal_chunk() refuses when dflash is active, because
  TextContext::prefill_chunk has no overload carrying both the VisionPrefillSession and the
  DFlashFeatureSink. The startup guard (layouts_impl.h:886 "DFlash and Vision cannot be enabled
  together") is a second layer; I removed it locally (backup ~/layouts_impl.h.bak-vision-guard)
  and the worker invariant then catches the combination at request time.

## What this means
- The ARTIFACT now satisfies the requested end state: [text, vision, dflash2] in one container.
- The RUNTIME cannot serve dflash2+vision today: implementing it means wiring the dflash feature
  sink into the vision prefill path of TextContext (CUDA-side), which is upstream engine work.
- Working modes from this one artifact, no further conversion:
    --vision              (no spec)  -> images OK, ~65.6 tok/s decode
    --spec dflash2        (no vision) -> 63.6-109 tok/s text (the twoFive fleet endpoint)
    --spec mtp --vision             -> supported pairing per the 125B lineage, but the 35B mtp
                                       tensors would need a name-mapping pass (donor has them
                                       under pre-rename names); not built.

## Server now live on twoEight (port 8000): --vision, no spec — a working vision endpoint.
