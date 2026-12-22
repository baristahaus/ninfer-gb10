# Q7 — Flash-Next decode CUDA graph, sampler, and grammar-mask entry point

## Does the decode graph capture the sampler?

Yes. The ordinary decode body is captured into the graph, and it includes the sampler:

- `src/models/qwen3_8_flash_next/impl/runtime/decode_impl.h:60-77` builds the ordinary decode
  body; line 69 calls `ops::sample(logits, sampled, TextConfig::token_domain, ordinary.sampling,
  cache_positions, ops::kSamplePurposeDecode, ...)`.
- `decode_impl.h:92-104`: `capture_ordinary_decode_batch` captures that body with
  `capture_graph`; `ordinary_decode_batch` either launches the prepared graph or runs the body
  eagerly.
- `src/models/qwen3_8_flash_next/impl/runtime/graph_impl.h:12-29`: `run_prepared` launches the
  `DecodeGraphExecutable`; `capture_graph` calls `DecodeGraphDefinition::capture`.

So a grammar mask cannot be applied on the host after the graph launch; it must be applied
inside the captured body before `ops::sample`, or the graph must be rebuilt with the mask.

## Where do grammar masks enter in the existing (common qwen) path?

The common path uses a decision round trip, not a graph-captured sampler:

- `src/runtime/engine/engine_execution.inl:462-491`: `supply_decision` builds a
  `DecisionInput`; for each constrained row it calls
  `request->output.grammar_masks(row.drafts, result.words)` and stores `dead_positions`.
- `src/models/common/qwen/frontend/output_session.cpp:446`: `OutputSession::grammar_masks`
  produces the vocabulary bitmask words.
- The engine uploads those words to the device and the program applies them before sampling
  (the `grammar_masks` / `dead_positions` hook in `src/models/qwen3_5/program/decision.cpp`).

The Flash-Next program has no `DecisionRequest`/`dead_positions` round trip today, which is
why RC-1's third work item is the largest one.

## Address-stability plan for Slice A

The mask buffer must be allocated once in the graph workspace and its device address must be
the one captured in the graph. The required plan:

1. Pre-allocate a device mask buffer (`uint32` words per vocabulary position) in the Flash-Next
   graph workspace at load time; the graph body reads that fixed pointer.
2. Per step, update the buffer contents (host→device copy on the same stream, or a device-side
   grammar kernel launched before the graph) and then launch the graph. Stream ordering makes
   the update visible to the captured mask consumer; the pointer never changes.
3. Add a graph-address test: capture the graph, run a constrained request with grammar A, then a
   second constrained request with grammar B, then an unconstrained request. The test must fail
   if the graph reads a stale mask pointer or stale contents. This is the only test that
   distinguishes "works eagerly" from "works under graph replay".
4. The mask must be applied before `ops::sample` inside the captured body; a host-side logits
   edit after `cudaGraphLaunch` cannot work because sampling has already run in the graph.

## Does `tier_prefetch` interact with the decision path?

`src/runtime/engine/flash_next/engine_core.h:235` calls `tier_prefetch(prompt.tier_session_key())`
before `make_output_session` and before the request is queued. `tier_prefetch`
(`engine_core.h:511-590`) reads each bank's residency, synchronizes the stream, and swaps expert
slices between the hot and warm banks (`ops::swap_expert_tier_with_residency`). It does not
allocate or move the bank pointers, and it runs before decode, so it does not invalidate a
graph-captured mask pointer. It does change which experts are hot, which changes the bytes read
per step, but that is device-side residency state read by the MoE kernel, not a graph address.
The Slice A test must still run a tiered artifact with prefetch enabled and disabled to confirm
that the mask/graph path is independent of the swap path.
