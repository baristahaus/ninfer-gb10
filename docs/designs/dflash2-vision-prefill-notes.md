# DFlash2 + Vision combined prefill — design note

Target: make `--spec dflash2 --vision` serve the Qwen4-35B-A3B family. Branch
`dflash2-vision-prefill`, base `796bdb14b`.

## The two failure sites and the runtime constraint

1. **Request-time refusal** — `text_prefill_impl.h`: `prefill_multimodal_chunk` threw
   `"DFlash staged multimodal prefill is unavailable"` whenever `state.dflash != nullptr`.
2. **Startup guard** — `layouts_impl.h` `validate_target_options` threw
   `"DFlash and Vision cannot be enabled together"` for any DFlash backend + `--vision`.

The runtime constraint (proven on-box): the DRAFT stage must keep its feature sink, and the
vision embeddings ride the TARGET prefill. This falls straight out of the architecture:

- The DFlash drafter has its own KV cache (`dflash.full`) fed exclusively by
  `dflash_append_context` from feature tensors captured out of the TARGET model traversal via
  `DFlashFeatureSink` (`dflash_state(state).prefill_features`, sized
  `[DFlashConfig::feature_rows, effective_prefill_chunk]` — already prompt-chunk capable).
- The drafter never runs the vision encoder and needs no vision plumbing: its context is the
  captured target hidden states/mixture. **Draft-side decision: no draft-side changes.**

## The seam

`TextContext::prefill_impl` is `template <class Tap>` on the feature tap and takes the
multimodal descriptor as a separate pointer — the two axes are already orthogonal. The
existing code simply never exposed an overload with both at once:

- `prefill_chunk(PreparedPromptData, begin, len, VisionPrefillSession&, finalize)` → `NullTap`
- `prefill_chunk(span, begin, len, finalize, DFlashFeatureSink&)` → text-only prompt

So the minimal seam is a third overload that pairs them:

```cpp
// text_context.h / text_context_impl.h
PrefillChunkResult TextContext::prefill_chunk(const PreparedPromptData& input,
    std::uint32_t begin, std::uint32_t nominal_length, VisionPrefillSession& vision,
    bool finalize_at_end, DFlashFeatureSink& sink);
// → prefill_impl(tokens.subspan(begin, nominal), nullptr, &multimodal, sink, finalize_at_end);
```

Inside `prefill_impl` the combination composes with zero new interaction logic:

- `tap.begin(x)` fires after the embedding + vision scatter (sink captures the composed
  residual stream), `capture_layer` fires inside `run_flash_next_layers` (the DFlash2 mixture
  tap on `hc_mix`'s block input, guarded by `tap.mixture` = `model.dflash2.has_value()`),
  `capture_positions` and `consume_prefill_chunk(len, …)` fire per chunk with the actual
  (vision-shortened) `len` — the sink buffers are `[feature_rows, prefill_chunk]`, so
  vision-shortened chunks fit by construction.
- `prefill_multimodal_chunk` (schedule layer) now builds `make_dflash_prefill_sink(state)`
  (the same consumer the text-only DFlash path uses) and routes to the new overload when
  `state.dflash != nullptr`; otherwise the plain multimodal path is untouched.

## The guard replacement

`layouts_impl.h` `validate_target_options`: the unconditional throw became a variant
capability check — the combination is refused only where the feature sink cannot exist
(`if constexpr (!Variant::supports_dflash && !Variant::supports_dflash2)`). The model-view
layer stays authoritative for the v1-DFlash/vision exclusivity
(`program_impl.h`: `model.dflash && model.vision` → refuse), which is exactly the layer that
knows what the artifact actually contains; the 35B view (`dflash2` + `vision` optionals,
`qwen4_35b_a3b/impl/model.h`) loads both and the loader binds both plans independently
(`load_plan.cpp` has no cross-refusal).

## Text-only neutrality

No existing text-only call path changes shape: the new overload is additive, the old
overloads are byte-identical, `prefill_impl` is untouched, and the guard only relaxes for
`enable_vision` requests. Per-geometry kernel tuning untouched. Diff: 4 files, +35/−4.

## GB10 build + test plan

```bash
# build (GB10, sm_121)
cmake --build build/rtx5090-release --target ninfer_server ninfer_cli -j   # on a GB10: build/dgx-spark-release

# 1. Startup accepts the combination (was: "DFlash and Vision cannot be enabled together")
./build/ninfer serve --model <qwen4-35b-artifact> --spec dflash2 --draft-tokens 7 --vision …

# 2. Image round-trip under the staged backend (chat-completions with an image_url part);
#    expect: prefill consumes the prompt with vision items, DFlash context frontier advances,
#    decode drafts + verifies with draft_tokens=7, and the answer reflects the image.
#    Cross-check acceptance rate against --spec dflash2 --draft-tokens 7 (text-only) and
#    --vision alone; greedy temperature=0 for determinism.
# 3. Text-only regression: same serve flags minus --vision must behave bit-identically to
#    master 796bdb14b (the seam is additive; this is the canary).
# 4. ctest (whatever the GB10 configure emits for the family):
ctest -R 'qwen3_8_flash_next' --output-on-failure
#    plus tests/models/qwen3_5/test_engine_dflash_real.cpp's combined-vision-dflash pattern
#    as the reference behavior (the qwen3_5 family already runs this combination through
#    the same seam shape: one prefill carrying both the vision session and the sink).
```
