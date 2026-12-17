# CYCLE 5 FENCE VERIFY — the HC down→up bare PDL acquire (the 1214 review's finding #4)

Verifier: the fence-verification agent (dsv41.tf29 — the 1214, max), per
`plan/briefs/cycle5-fence-verify.md`. Date 2026-12-17. Evidence-only verdict: leg 1 is the
memory-model analysis against the PTX/CUDA authorities; leg 2 is the perturbed 10k+ stress
(`cycle5-fence-verify-metrics.md` has every raw run). Worktree `wt-cycle5fv`
(`feat/cycle5-fence` @ f13c93e53); no product code changed; no push, no merge.

---

## 0. Verdict

**REFUTED.**

- **Leg 1 (the model)**: the finding's premise — that `griddepcontrol.wait`'s visibility
  guarantee is "tied to that blocking path" and returns "without an acquire" on the
  completed-producer fast path — is contradicted by NVIDIA's own contract, and the
  prescribed remedy (`__threadfence()` after the wait) cannot be the correctness boundary
  under *any* consistent reading of the memory model (§2.4). The bare wait is the acquire;
  on sm_120a it compiles to `ACQBULK` — a bulk acquire — on every timing path.
- **Leg 2 (the stress)**: **21,165 bare-form runs across the full perturbation matrix, 0
  bitwise stale reads**; the no-wait positive control at the same timing mismatches 824/1,125
  (73 %), so the harness provably detects this race class on this GPU/driver (§3).

The fence stays off. The 0.83 % decode (0.0264 ms/token) is not paid. The rebuttal note for
the 1214 finding is in §4 (landed in the rejected-lever ledger,
`docs/performance.md`, on this branch).

---

## 1. The hypothesis under test

The 1214 review's finding #4 (plan/evidence/kernel-review-1214.md §2.2, conf. H): the HC
down→up PDL edge — `hc_up_stream_mma_kernel`, template `Fence = false`
(`src/ops/linear/projection/fp8/fp8_hc_stream.cuh:266`), acquire at `:304`:

```cpp
cudaGridDependencySynchronize();
if constexpr (Fence) { if (tid == 0) __threadfence(); }
__syncthreads();
```

— is "unsafe by the tree's own memory model": `src/core/pdl.cuh:45-54` says
`griddepcontrol.wait` "blocks only while prerequisite grids are still in flight, and its
visibility guarantee is tied to that blocking path: when the producer already completed
before the consumer's CTAs reach the wait … the wait returns without an acquire and the
consumer's first reads race the producer's L2 flush." The remedy: ship `Fence = true`
(0.31 µs/call ≈ 0.83 % decode). The fence was removed in cycle-2 stage D
(`5b7607cb3`) after a 7200-run same-timing stress; the review holds that stress is
"evidence of low incidence, not of a safe memory model".

The edge's exact data flow (verified in source): the down kernel
(`hc_combine_stream_down_kernel`) triggers dependents **at entry** (`:87`) and publishes
`partials`, `normalized`, `staged` with plain `st.global`; the up kernel is launched through
`pdl::launch_dependent` (`fp8_flash_next.cu:218-225`), stages its FP8 up-weights (x-independent)
*before* the wait, and reads the three producer-owned arrays *after* it.

---

## 2. Leg 1 — the memory-model analysis

### 2.1 The authorities (fetched/verified 2026-12-17)

**PTX ISA 9.7.15.14** (griddepcontrol, docs.nvidia.com):

> `.wait` modifier causes the executing thread to wait until all prerequisite grids **in
> flight** have completed and **all the memory operations from the prerequisite grids are
> performed and made visible to the current grid**.

**CUDA C++ Programming Guide 13.5** (§4.5 and §4.6.2, fetched PDF):

> "When the secondary kernel is launched using the cudaLaunchAttributeProgrammaticStreamSerialization
> attribute, the CUDA driver is safe to launch the secondary kernel early and **not wait on
> the completion and memory flush of the primary before launching the secondary**. … As such,
> … it **must always use cudaGridDependencySynchronize** or other means to verify that the
> result data from the primary is available."

> Table 14: "Programmatic dependent launch — Consumer Waits For: **Completion of the producer
> grid and visibility of its writes**, observed by cudaGridDependencySynchronize() in the
> consumer"; and §4.6.2: "**cudaGridDependencySynchronize() in the consumer returns only when
> the producer grid has completed and all of its memory operations have been made visible.**"

> Listing comment (both editions): "Will block until all primary kernels the secondary
> kernel is dependent on have **completed and flushed results to global memory**."

**cuda.h** (CUDA 13.4, this box): a zero-initialized graph edge is "a standard full
serialization of two nodes **with memory visibility**"; the programmatic edge type
explicitly does *not* carry that — it "allows the downstream node to use
cudaGridDependencySynchronize()". The wait is what restores the memory visibility that the
default edge would have provided.

**cuda_device_runtime_api.h:464**: `cudaGridDependencySynchronize()` is exactly
`asm volatile("griddepcontrol.wait;" ::: "memory")`.

**SASS (this stress binary, sm_120a via cuobjdump)**:
`hc_up_stream_mma_kernel<…, Fence=false>`: **ACQBULK=1, MEMBAR.SC.GPU=0**;
`Fence=true`: **ACQBULK=1, MEMBAR.SC.GPU=1**. The bare wait compiles to a bulk-acquire
instruction — the acquire is *in the wait*, on every path, not in the blocking.

### 2.2 The two timing regimes

*Blocking path* (producer still in flight when a consumer thread reaches the wait): both
sides agree this path is correct — the thread blocks until the producer grid has completed
*and flushed*, and subsequent reads are ordered after it. The October commit's own micro-repro
"confirmed the blocking path is completion-correct" (d2ea57969).

*Fast path* (producer completed before the consumer's thread reaches the wait): the wait
returns immediately. The finding reads this as "returns without an acquire". But:

1. The guide's Table-14 sentence is an **unconditional post-condition**: the wait *returns
   only when* the producer grid "has completed **and all of its memory operations have been
   made visible**". There is no carve-out for the case where the producer completed before
   the wait — in that case the condition is already satisfied, which is precisely why the
   wait may return immediately. Nothing is elided; the guarantee is not "tied to blocking".
2. The PTX text's "in flight" qualifier selects **which grids the wait tracks**, not
   **whether visibility is established**. A producer that is no longer in flight has
   completed; grid completion is the same device-scope release that ordinary stream ordering
   rests on (cuda.h: "standard full serialization … with memory visibility"; the guide:
   completion **and memory flush**). If grid completion did not imply drained stores, plain
   stream-ordered launches — the bedrock of the programming model — would race identically.
3. The producer's early trigger (at entry) changes only *scheduling* (PTX: dependents "can
   be scheduled"; guide: the driver "can launch the secondary kernel early"). It neither
   creates nor waives the visibility obligation; the PTX rule about a release fence
   *preceding* `launch_dependents` (which would create launch-time ordering) is not used
   here — so all ordering correctly rides on the wait, whose post-condition is unconditional.

### 2.3 The decisive internal contradiction: the fence cannot be the boundary

Take the finding's own premise seriously — the fast path returns without an acquire. What
does the proposed remedy (`__threadfence()` = `MEMBAR.SC.GPU` = `fence.sc.gpu`) do then?

- `__threadfence()` orders the **executing thread's own** prior/subsequent memory operations.
  It is not an acquire paired with the producer's release: fence-to-fence synchronization
  requires a mediating object access (the release/acquire-fence patterns in the PTX memory
  consistency chapter), and there is none here — the consumer's loads of `partials` are
  plain. The producer's in-flight stores live in the *producer's* SM/L2 path; a consumer-side
  fence neither waits for them nor orders anything against them.
- So under the finding's premise, the race would persist **with** the fence: the remedy is
  ineffective. Under the spec's reading (the wait is the acquire), the fence is **redundant**:
  every thread already executes the wait, and the following `__syncthreads()` carries any
  single-thread ordering CTA-wide (the same argument the shipped comment makes for the
  1/256th-fence cost at `fp8_hc_stream.cuh:300-303`).
- A remedy that is redundant if the bare wait suffices and ineffective if it does not cannot
  be the correctness boundary in any consistent model. The same holds for
  `pdl::wait_for_dependencies()` (wait+fence) and the MoE/GDN per-CTA fence pattern
  (`compute.cuh:466-468,514-516`, `flash_next_gdn_conv.cuh:160-162`): the *wait* is the
  acquire; the fences are belt-and-braces, not the mechanism. (The one mechanism a post-wait
  fence could address — stale L1 lines of producer-owned addresses cached by this CTA's
  pre-wait reads — does not apply: neither the up kernel nor the D3a consumer reads any
  producer-owned address before its wait.)

### 2.4 The parity record

- The **reference tree** (neroued-ninfer — the official baseline this kernel is a bitwise
  port of) ships the **bare** wait: `src/core/pdl.cuh` → `wait_for_dependencies() { cudaGridDependencySynchronize(); }`
  (no fence), and its `up_stream_mma` (`src/ops/gated_residual/mix/fp8/rtx5090/small_mix.cuh:73`)
  stages weights, bare-waits, then reads `partials` — the exact schedule and edge at issue.
  The official engine has run this form in production on this same GPU class.
- **NVIDIA's own CUTLASS** (`include/cutlass/arch/grid_dependency_control.h`, main,
  fetched 2026-12-17): `wait_on_dependent_grids()` is the bare `asm volatile("griddepcontrol.wait;" ::: "memory")`
  — no fence — for sm_90 through sm_121, with the comment: "Issuing the griddepcontrol.wait
  instruction … ensures the correctness of global memory access when launching a dependent
  kernel earlier."

### 2.5 The October record (d2ea57969), reconciled

The fence entered `pdl.cuh` in October after an intermittent EXL3 sparse-MoE battery failure
("whole-output mixed stale/fresh routes"), attributed in the commit message to the
completed-producer fast path with a claimed "standalone micro-repro". That repro is not on
disk (searched `~/qwen4`, `/tmp`, the worktrees; only the commit message records it), and:

- the shipped remedy (fence-after-wait) is model-inert for a fast-path store race (§2.3), so
  the fence cannot have been the active ingredient of the fix it is credited as;
- the D3a consumer it concerns waits on **every** control path before its first
  producer-dependent read (`sparse_moe_decode_kernels.cu:913-928`), so a missing-wait does
  not explain it either; the root cause stands unexplained;
- the failure was "intermittent" in a battery whose own history contains a flake fixed at
  root elsewhere in the same era (the kv battery, cycle-2 stage D: the test wrote on the
  legacy stream).

Evidence-only conclusion: the October observation is unverifiable and cannot carry a
correctness boundary; what it *did* do is encode an incorrect model claim into `pdl.cuh:45-54`,
which the 1214 review then cited as "the tree's own memory model". That comment is the
hypothesis under test, not an authority — and it fails the test.

### 2.6 Leg-1 conclusion

The bare `cudaGridDependencySynchronize()` is the documented, sufficient acquire for this
edge on every timing path; the fence is 0.31 µs/call of model-inert overhead. The 1214
review's finding #4 fails leg 1.

---

## 3. Leg 2 — the perturbed stress

Full method, arms, and every raw run: `cycle5-fence-verify-metrics.md`. Summary:

- **Harness** (`cycle5fv_hc_up_stress.cu`): upgrades the cycle-2 stage-D harness —
  (1) the producer writes **all three** producer-owned arrays (`partials`, `normalized`,
  `staged`), each memset-wiped per run, so any stale read lands as zeros and is bitwise
  visible in `block_input`/`next_injection`/`state`; (2) a **tiny 1×32 producer** (the
  October D2 shape) joins 1×256 and the real 256×64 fan-out; (3) a **host-side
  consumer-launch delay sweep (0…500 µs)** that dispatches the consumer *after* the producer
  completed — the completed-producer fast path, which the original harness never forced;
  (4) a **concurrent second-stream 256 MiB L2-eviction stream** (the moe-inmodel-anomaly
  cadence), which also loads the board (236–256 W); (5) **graph / eager / mix** launch modes
  (the shipped edge is graph-captured) and **CUDA_LAUNCH_BLOCKING=1** arms (the pure fast
  path in every run); (6) a **no-wait positive control** and a wait control.
- **Result: 21,165 bare-form runs, 0 bitwise mismatches** (4,725 fenced-form control runs,
  also 0). The no-wait canary mismatched **824/1,125 (73 %)** — the same harness, timing
  dimensions, and compare path detect this race class whenever the wait is removed (the
  stage-4 precedent: the missing-acquire parent-tree control mismatched 17/72).
- A single stale read would have confirmed the finding. There were none.
- Deviation: `nvidia-smi -lgc` needs root (denied), so the clock variation is cold/hot arms
  + a 300 s heat soak + concurrent-load arms, with sampled clocks (2550–2557 MHz,
  29→40 °C — this board does not throttle in this envelope); the timing-skew sweep (spin ×
  delay × eviction × launch mode) is the dominant perturbation and is complete.

---

## 4. The rebuttal note (landed in the ledger, `docs/performance.md`)

> **PDL acquire fences (rebuttal of the 1214 review's finding #4, 2026-12-17).** The HC
> down→up bare `cudaGridDependencySynchronize()` is correct as shipped. NVIDIA's contract is
> unconditional: the wait "returns only when the producer grid has completed and all of its
> memory operations have been made visible" (CUDA 13.5 guide, §4.6.2 Table 14; PTX ISA
> 9.7.15.14's "in flight" qualifier selects which grids are tracked, not whether visibility
> is established). On sm_120a the wait compiles to `ACQBULK` — the acquire is in the wait.
> A `__threadfence()` after it cannot be the correctness boundary: it orders only the
> executing thread's own accesses, so it is redundant if the wait acquires and ineffective
> if it does not. The reference tree ships the bare wait on this exact edge
> (neroued-ninfer `small_mix.cuh` `up_stream_mma`), as does CUTLASS's
> `wait_on_dependent_grids()` (sm_90–sm_121). Empirical: 21,165 perturbed bare-form runs of
> the dedicated stress (`plan/evidence/cycle5fv_hc_up_stress.cu`) — spin sweep × three
> producer shapes × consumer-delay 0–500 µs × concurrent L2 eviction × graph/eager/mix ×
> CUDA_LAUNCH_BLOCKING, bitwise compare per run — 0 stale reads, with the no-wait control
> failing 824/1,125 (the harness detects the race class). The 0.83 % decode fence cost is
> not restored. The October d2ea57969 battery failure is not reproducible evidence for the
> fast-path race (its micro-repro is not on disk and its remedy is model-inert, §2.5 of
> plan/evidence/cycle5-fence-verify.md).

**Follow-up recommendation (docs-only, not done here):** `src/core/pdl.cuh:45-54` states the
wrong model (the visibility is NOT tied to the blocking path) and prices a phantom race into
every future acquire audit; correct the comment in the next docs pass. No product change is
authorized or made by this verification (the REFUTED branch).

---

## 5. Provenance

- Worktree `~/qwen4/ninfer-gb10/wt-cycle5fv`, branch `feat/cycle5-fence` @ `f13c93e53`
  (master), clean except this report set.
- Harness: `plan/evidence/cycle5fv_hc_up_stress.cu`; driver `cycle5fv_stress_matrix.sh`;
  burn `cycle5fv_burn.cu`; clock samples `cycle5fv-clock-samples.txt`; raw output
  `/tmp/c5fv_matrix.txt` (matrix) + the hot-arm session log.
- Binary `/tmp/c5fv_stress`: CUDA 13.4.92, `-gencode arch=compute_120a,code=sm_120a`,
  `-DHC_STREAM_HEADER=…/wt-cycle5fv/src/ops/linear/projection/fp8/fp8_hc_stream.cuh`.
- GPU: RTX 5090 (sm_120a), driver 615.78.08, CUDA UMD 13.4; the GPU lock held for every
  arm; no server left running; clocks untouched (lock was denied; `-rgc` no-op).
- Authorities fetched 2026-12-17: PTX ISA (griddepcontrol), CUDA 13.5 Programming Guide PDF
  (§4.5, §4.6.2, Table 14), CUTLASS `grid_dependency_control.h` (main), plus local
  `/opt/cuda/include/cuda.h` + `cuda_device_runtime_api.h`.
- Build dirs: none in-tree (`/tmp` only); worktree clean.
