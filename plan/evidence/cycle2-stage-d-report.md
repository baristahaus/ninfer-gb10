# CYCLE-2 STAGE D — the swing (dsv41f, max)

**Status: the doc fix is committed; the up's fence is removed after a dedicated 7200-run stress
and carries +0.83 %; D1 (the token boundary) is a NO-GO with the bound measured — the in-graph
gather port was implemented, its two defects were found and fixed, and it then measured **−0.2 %**
because the PLE rows are serial by data dependency, so it was reverted; the boundary is already at
its floor (34.8 µs unprofiled); D2 (the QSA split-D port) is a NO-GO — its two gates are mutually
exclusive. The battery is green (250/250, serial) and the one flake it had is fixed
deterministically. Measured end state: **312.3 → 314.9 tok/s (+0.83 %, −0.0264 ms/token)**; the TEB seed-42 gate
holds at **91.99 ± 0.95** over 6 trials (§5.1).
D3 is reserved: the measured end state and the projection are in §7.**
Branch `feat/cycle2-stage-d`, worktree `/home/barista/qwen4/ninfer-gb10/wt-cycle2d`, parent
`ac5d54227` (master, the Stage C merge; master has not moved). Commits `35003e44d` (the doc fix),
`5b7607cb3` (D1 + the fence), `69c5ff6c2` (format), `2974520a3` (the D1 revert),
`340f0c845` (format), `6711039b7` (the kv test fix), `05371c7df` and `6eadae7dd` (this report,
the persisted stress and the status). **No merge, no push.**

## 0. Acceptance table

| # | Gate (brief) | Bar | Measured | Verdict |
|---|---|---|---|---|
| DOC | §5's table provenance, re-derived from the 200-token requests | traceable | **300.9 → 312.3 tok/s (+3.79 %)**, 3.3234 → 3.2021 ms/token; the old table was the 8-token probes | **PASS** |
| D1-1 | boundary gap ≤ 40 µs (from 79) | ≤ 40 | **34.8 µs median / 39.5 mean, no profiler** — the *unmodified* tree is already under the bar; the profiled 148.9 that produced the "79" is a nsys artifact (§2.1) | **PASS, no change needed** |
| D1-2 | decode ≥ +1.5 % | ≥ +1.5 % | **−0.22 %** for the in-graph gather port (314.3 vs 315.0, two interleaved pairs); **reverted** | **NO-GO** |
| D1-3 | TEB hardmode seed-42 interleaved gate | stage mean ≥ 91.3 | **91.99 ± 0.95** over 6 trials (four campaigns to completion; stage mean 95 % CI [91.07, 92.90]; Δ +1.84 vs the same-code base, p = 0.089) | **PASS on the point estimate** |
| D1-4 | the PLE input unchanged by any boundary change | 0 differing | the port's input was verified identical (175 rounds: `ids_match=1`, 0 differing staged bytes) before its timing was judged; the shipped tree has no port | **PASS (and moot after the revert)** |
| D2-1 | split ≤ 8 µs/call (from 11.19) | ≤ 8 | **11.34** (the bitwise-compatible hoist) / 11.20 (shipped) — in-model | **MISS** |
| D2-2 | decode ≥ +1 % | ≥ +1 % | **0 %** (316.1 → 316.1 tok/s) | **MISS** |
| D2-3 | the reduction-order contract, bitwise | 0 differing | **not achievable** with the ≤ 8 µs body: the reference's tensor-core reduction order is not the shipped kernel's (§3.3) | **NO-GO** |
| D2-4 | the KV-read-volume question (the scoping's open item) | — | **no difference**: both read the selected keys once; ours 2.10 MB/call at 187 GB/s, the reference 2.10 MB at 319 GB/s (§3.1) | **ANSWERED** |
| — | the up's fence: dedicated stress | ≥ 240 runs, 0 mismatches | **1800 runs × 2 acquire forms × 2 producer shapes = 7200 runs, 0 mismatches**, plus 1800 runs of the hoisted-acquire control; persisted to `plan/evidence/cycle2d-hc-up-race-results.txt` | **PASS** |
| — | the fence's in-model effect | the Stage B residual's 0.31 µs/block | **4.38 → 4.06 µs/call** (nsys), decode **+0.80 %** | **PASS** |
| — | battery | green | **100 % of 250 passed, `CTEST_RC=0`** (serial run; §6) | **PASS** |
| — | the one battery flake | fixed or recorded | **fixed deterministically**: `ninfer_kv_operations_test` wrote its pattern on the legacy default stream; 20/40 failures under contention before, **0/40 after** (§6.1) | **PASS** |
| — | clang-format 23.1.1 | clean | every changed file `--dry-run --Werror` clean (§6) | **PASS** |
| — | not merged | — | branch only | **PASS** |

**The stage's decode result: 312.3 → 314.9 tok/s (+0.83 %, −0.0264 ms/token)**, the up's fence
only. Three shipped-tree lanes measured 314.9 / 315.1 / 314.8 (runs 2–4 of four 200-token
requests each); the base lane is the same build with the fenced up (the master path).

### 0.1 The claim table (what the reviewer audits)

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | The Stage C §5 table was the 8-token probes; the 200-token requests give +3.79 % | `logs/c2cf-{base,stage}-perf-server.log` requests 3/6/9/12; §1 | **corrected, committed** |
| 2 | The unprofiled boundary is 34.8 µs, not 79, and the four copies are 3.3 µs of it | `D1TRACE` in `logs/c2d-trace{0,2}-perf-server.log`; `cycle2d_boundary.py` on `c2d-base-decode.sqlite` (§2.1–2.2) | **measured** |
| 3 | The profiled boundary is unusable: `cudaGraphLaunch` 88.9 µs profiled vs 3.8 µs measured, 1.39 µs in isolation | `c2d-base-boundary.txt`, the D1TRACE lanes, `cycle2d_graph_launch_probe.cu` | **measured** |
| 4 | The host PLE gather is 13.8 µs of the boundary's submit block (mode 2 bound: 15.8 → 2.0 µs) | §2.2 | **measured** |
| 5 | The in-graph gather port is correct but not faster | the per-round check (175 rounds, 0 differing ids/bytes), then 314.3 vs 315.0 twice interleaved; reverted (§2.3) | **NO-GO, reverted** |
| 6 | D2's bitwise-compatible schedule change buys nothing | in-model split 11.20 → 11.34 µs/call, decode 316.1 → 316.1 (§3.2) | **measured, reverted** |
| 7 | There is no split-D KV-read-volume difference | 2.10 MB/call both, 187 vs 319 GB/s, grids (2,1,64)×256 vs (2,32,1)×128 (§3.1) | **answered** |
| 8 | The ≤ 8 µs split-D target requires a non-bitwise reduction order | the reference's `mma_f16` fragment tree vs the shipped 8-product + 5-level lane tree (§3.3) | **NO-GO** |
| 9 | The up's fence is removable: 7200 stress runs, 0 mismatches | `plan/evidence/cycle2d-hc-up-race-results.txt` (1800 × 2 forms × 2 producer shapes + the hoisted-acquire control) | **measured, persisted** |
| 10 | The fence's SASS change is exactly one `MEMBAR.SC.GPU` | `cuobjdump -sass /tmp/c2d_uprace_final`: bare 0, fenced 1 | **verified** |
| 11 | The fence is worth +0.83 % | 312.3 → 314.8 in one session; three shipped-tree lanes at 314.8–315.1 (§5) | **measured** |
| 12 | The tree is green | battery 250/250 serial, `CTEST_RC=0`; the kv flake fixed (20/40 → 0/40 under contention); clang-format clean (§6) | **see §6** |
| 13 | The TEB seed-42 gate holds | 6 trials/lane, `plan/evidence/c2d-teb-gate.json`, §5.1 | **91.99 ≥ 91.3 on the point estimate** |

## 1. The doc fix (the glm53f review's required item)

`plan/evidence/cycle2-stage-c-report.md` §5 is re-derived from the 200-token requests in
`logs/c2cf-{base,stage}-perf-server.log` (requests 3/6/9/12 per lane, the server's own
`decode <x> tok/s` field):

| Run | base tok/s | stage tok/s |
|---|---|---|
| 1 (first 200-token request of the lane) | 297.4 | 237.5 |
| 2 | 301.0 | 312.4 |
| 3 | 300.9 | 312.3 |
| 4 | 300.8 | 312.3 |
| **median of runs 2–4** | **300.9** | **312.3** |

+11.4 tok/s = **+3.79 %**; 3.3234 → 3.2021 ms/token (−0.1213 ms). The first issue of the table
printed the lanes' `max output 8` probe requests (8-token medians 300.25 / 311.50) under a
200-token header, which understated the result by 0.02 pp. The correction also records the stage
lane's first 200-token outlier (237.5 tok/s, an 0.85 ms/token first-use effect) rather than
hiding it, and adds the reviewer's recommended note: the 125B `network_topk` prefill select also
moves to the per-CTA acquire form (`route.cu`'s condition is `network_topk || tokens == 1`), so
"the prefill path is unchanged" was not literally true.

The plan tree is not a git repository, so the fix is committed as the corrected report on the
branch (`plan/evidence/cycle2-stage-c-report.md`, `35003e44d`), byte-identical to the coordinator's
copy at the time of the commit.

## 2. D1 — the token boundary: NO-GO, the boundary is at its floor

### 2.1 The trace: the four copies are 3.3 µs of a 35 µs boundary

The scope's four copies (1344, 31040, 4096, 640 B) are, in the current tree, **3.3 µs of a 34.8 µs
boundary** (0.64 + 1.86 + 0.38 + 0.42 µs) — they are not the item. The capture
(`c2d-base-decode.sqlite`, nsys with `--trace=cuda,nvtx`, 199 decode tokens) resolves them:

| copy | size | direction | where |
|---|---|---|---|
| egress | 1344 B | D2H | **in-graph** node at the graph's tail (`OrdinaryDecodeEgress` = 8 × 168 B) |
| grammar mask | 31040 B | H2D | host, between rounds (`248320/32` words = the packed vocabulary mask) |
| PLE staging | 4096 B | H2D | host, in the submit path (16 hashed rows × 128 × 2 B) |
| ingress | 640 B | H2D | **in-graph** node at the graph's head (`OrdinaryDecodeIngress` = 8 × 80 B) |

The boundary's composition per token, profiled (median) vs measured without a profiler:

| segment | profiled (µs) | no profiler (µs) |
|---|---|---|
| graph tail after `finalize_sample` → egress node | 6.9–14.7 | — |
| egress copy + device sync + engine commit + detokenize + grammar advance + mask build | 17.8 | 13.9 |
| mask H2D | 1.8 | (in the 13.9) |
| submit: ingress build + PLE hash + 16-row host gather + 4096 B upload | 41.1 | 15.8 |
| `cudaGraphLaunch` | **88.9** | **3.8** |
| ingress node → first kernel | 0.3–2.9 | — |
| **total** | **148.9** (median) | **34.8** (median) |

**The profiler inflates the launch call 20×** (88.9 profiled vs 3.8 measured without it; a
standalone probe, `cycle2d_graph_launch_probe.cu`, puts `cudaGraphLaunch` at **1.39 µs median for
a 615-node graph**, flat in the node count: 1.04 µs at 1 node, 1.49 µs at 1024). This is why the
scope's 79.25 µs (a profiled mean) is not a usable baseline, and why the gate is read on the
no-profiler trace: the boundary as the device sees it, from the previous round's graph end (a
stream-ordered event) to this round's first stream work.

The no-profiler trace (`D1TRACE`, one line per token, 4 × 200-token requests per lane):

| mode | what it does | boundary median | boundary mean | submit median | decode |
|---|---|---|---|---|---|
| 0 | the shipped host gather on the boundary | **34.8 µs** | 39.5 | 15.8 µs | 312.0 tok/s |
| 2 | no gather at all (the timing bound) | 20.6 µs | 21.4 | 2.0 µs | 313.2 |

So the gather is **13.8 µs of the 34.8**: the PLE hash + 16 scattered rows from the file-backed
11.7 GB table + the 4096 B upload. The other 20.6 µs is the engine commit + detokenize + grammar
advance + the 31040 B mask upload (13.9), the launch (3.8) and the copies (3.3).

The means exclude twelve page-fault outlier tokens (up to 3.85 ms, present in every mode); the
medians are the gate metric and are unaffected either way. The reviewer's minor note is now
stated rather than implied.

### 2.2 The port and its two defects

The obvious lever is to move the gather into the graph: the MTP verify path already has the
machinery (`ops::flash_next_ple_publish_ids` computes the row IDs on the device from the round's
token operand and a two-token history; a Program-owned `PleGatherStage` thread gathers into pinned
staging; the graph's first PLE consumer waits for the ack and copies the rows in). The ordinary
path was ported to it (`5b7607cb3`). Two defects surfaced while the TEB gate ran, both found by a
per-round check that compared the device-published IDs and the staged bytes against the host's own
`compute_ple_ids` + gather:

1. **The history layout.** The ingress fill used `[2][C]` (`ple_history[1 * C + row]`) while the
   `{2, batch}` tensor view reads `[row][2]`. For batch 1 the device read token 0 as the bigram
   context, so every row ID was wrong. The fix is the MTP path's layout.
2. **The capture context.** The decode graph is captured at load time, and the stage was bound
   only at the round, so the captured executable contained **no publish or wait nodes at all**
   (the mailbox stayed at sequence 0/0) and the graph consumed stale staging. The load-time
   capture and the instantiate-time warm launches now bind the stage and serve it, exactly as the
   MTP and DFlash families already did.

With both fixed, the check ran **175 rounds with `ids_match=1` and 0 differing staged bytes** — the
PLE input is bitwise the host path's. That is the contract the port needed.

### 2.3 The measured result: −0.22 %, so the port was reverted

| lane | runs (200-token requests) | median 2–4 |
|---|---|---|
| host gather (shipped) | 313.8, 315.0, 315.0 | **315.0** |
| in-graph gather stage | 314.3, 314.3, 314.3 | **314.3** |
| host gather (second pair) | 314.8, 315.0, 314.9 | **314.9** |
| in-graph gather stage (second pair) | 314.2, 314.4, 314.3 | **314.3** |

**−0.65 tok/s = +6.6 µs/token.** The port moved ~14 µs off the boundary and paid ~20 µs inside the
graph: the publish kernel, the wait kernel's polls of pinned host memory over PCIe, and the
staging copy — and the wait sits at **layer 0**, the first PLE consumer, so nothing hides it.

The root cause is structural: the PLE row for token *t* is hashed from the trigram ending in *t*,
and *t* is known only when the graph ends. The gather is therefore on the serial path by data
dependency, and moving it into the graph only moves the stall. A one-round-ahead page-cache
prefetch (mode 3: the same 16 rows advised as soon as the sampled token is appended to the ledger,
a full token before the next gather) was measured too and bought nothing (314.7 / 314.6 vs
315.1 / 314.8): in this workload the rows are already resident.

So the item is a **NO-GO with the bound measured**, and the port is reverted (`2974520a3`). What
remains on the boundary is 34.8 µs of work with no cheap lever: 13.8 µs of PLE gather (serial by
dependency), 13.9 µs of engine commit + detokenize + grammar advance + mask build (a host round
trip; removing it needs a device-side grammar engine), 3.8 µs of launch, 3.3 µs of copies.

The tree keeps two diagnostics: `NINFER_D1_TRACE` (the no-profiler boundary line) and
`NINFER_D1_MODE=2` (the no-gather timing bound; documented as never shippable).

## 3. D2 — the QSA split-D port: NO-GO, with the bound measured

### 3.1 The scoping's open question, answered: there is no KV-read-volume difference

Both kernels read every selected key exactly once, as FP8 codes plus scales:

| | ours | the reference |
|---|---|---|
| launch | `selected_attention_split_fp8_kernel`, grid (2 kv heads, 1 token, **64 splits**), 256 threads | `sparse_gqa_split_d_kernel`, grid (2, **32 splits**, 1), 128 threads |
| keys per split | 2 tiles × 16 = 32 | 1 tile × 64 |
| K+V codes per call | 2051 keys × 256 × 2 × 2 heads = **2.10 MB** | **2.10 MB** |
| in-model duration | **11.20 µs/call** (1990 calls) → **187 GB/s** | **6.59 µs/call** (1990 calls) → **319 GB/s** |

So the 4.6 µs gap is *rate*, not volume. The reference's rate comes from its structure: 64-key
tiles staged with `cp.async` and one deep pipeline, `ldmatrix` + `mma_f16` for both QK and PV
(tensor cores), and the D-warps-share-logits split; ours computes each score with 8 per-lane
products and a five-level `__shfl_down` tree, and the numerator with per-lane FMAs.

### 3.2 The bitwise-compatible schedule experiment: it bought nothing

The only split-D change that keeps the per-output-element reduction order is a *schedule* change.
The candidate: hoist the per-row page-table lookup out of the 16-byte staging loop (one lookup per
row instead of one per piece — 15/16 of the table loads removed, no address changed). Implemented
behind `NINFER_D2_MODE`, measured in the same session, then reverted:

| | in-model split kernel | decode |
|---|---|---|
| shipped | **11.20 µs/call** | 316.1 tok/s |
| per-row lookup hoist | **11.34 µs/call** | 316.1 tok/s |

The lookups were already pipelined across 256 threads, so removing them changes nothing. The
in-model pair is traceable: `c2d-base-decode.sqlite` (both experiments off) carries the shipped
kernel at **11.20 µs/call** (n=1990), and `c2d-stage-decode.sqlite` — captured with
`NINFER_D2_MODE=1` (and the then-current D1 port) — carries the hoisted kernel at **11.34 µs/call**
(n=1990); the decode lanes (`c2d-d2_0`, `c2d-d2_1`) are both 316.1. `fp8_flash_next_qsa.cu` is **zero-diff vs master**
at HEAD and `NINFER_D2_MODE` appears nowhere in `src/`.

### 3.3 Why the item's gates are mutually exclusive

The ≤ 8 µs gate needs the reference's body. Its QK score is an `mma_f16` over 16×8×4 fragments
with an FP32 accumulator: a fixed tree whose summation order is the tensor-core instruction's, not
the shipped kernel's (8 per-lane products, then a 5-level lane tree, then a `__shfl_sync` broadcast
from lane 0). Two different orders over the same 256 exact products give different FP32
roundings, so the partials cannot be bitwise. The brief's gate — "the reduction-order contract
per-output-element (bitwise vs the shipped kernel on the real partials)" — therefore forbids the
only change that reaches the speed gate.

The honest disposition is a NO-GO with both numbers on the table: 11.20 µs is what the shipped
arithmetic costs, and the ≤ 8 µs target requires accepting a different rounding (a numerics-visible
change that needs the statistical gate, exactly like the C1 residual's bf16 routed dot). That is a
decision for the coordinator, not a port.

## 4. The up's fence — removed after a dedicated stress

### 4.1 The edge

`hc_combine_stream_down_kernel` (170 CTAs, nsys 4.19 µs) publishes the up's partials;
`hc_up_stream_mma_kernel` (256 CTAs, 4.38 µs) is its programmatic dependent. The producer triggers
**at entry, before writing the partials**, so `griddepcontrol.wait` can return before the writes
land; the consumer stages its FP8 weights (the x-independent preamble) before the acquire, so by
the time its CTAs reach the wait the producer has usually completed — the case where the wait
returns without an acquire, which is why `core/pdl.cuh` carries the explicit gpu-scope fence. No
downstream consumer is orphaned: the up's own dependent (the stage-3 GDN input block) carries its
own acquire.

### 4.2 The dedicated stress (`cycle2d_hc_up_race.cu`)

The Stage B harness (280 runs, one producer block, spins 0–24 k) was not dedicated to this edge.
This one is:

* the spin sweep is centred on the up's own preamble window: {0, 250, 500, 1000, 1500, 2000, 2500,
  3000, 3500, 4000, 5000, 6000, 8000, 12000, 24000} cycles, so the producer finishes just before,
  at, and just after the consumer's wait;
* two producer shapes: one block writing all partials (the Stage B shape) and **256 blocks each
  writing its own slice** (the real edge's fan-out);
* 60 reps per (shape, spin) = **1800 runs per acquire form**;
* a **sensitivity control**: the same kernel with the acquire hoisted ahead of the weight staging,
  so the consumer reads the producer's partials immediately after the wait — the worst timing the
  edge admits (another 1800 runs per form).

| form | runs | mismatches |
|---|---|---|
| shipped, fenced (`Fence=true`) | 1800 | **0** |
| **shipped, bare (`Fence=false`)** | 1800 | **0** |
| control, fenced (acquire hoisted) | 1800 | **0** |
| **control, bare (acquire hoisted)** | 1800 | **0** |

The output is `plan/evidence/cycle2d-hc-up-race-results.txt` (the harness's own lines plus the
build recipe and the sweep). The pattern is known to detect a missing acquire: the stage-4 probe's
parent-tree control mismatched **17/72** runs on the select edge
(`stage4-validation-dsv41f.md` §4). This edge does not reproduce it because the consumer's 256-CTA
dispatch is much longer than the producer's L2 flush window, so the flush has always landed by the
first read — a structural reason, not a lucky one, and the reason the reference kernel ships the
bare form.

### 4.3 The change and its effect

`hc_up_stream_mma_kernel` gains `template <class Hc, bool Combine, bool Fence = false>`; the
acquire is `cudaGridDependencySynchronize()` (+ the fence only when `Fence`). The launcher uses
the default; the stress harness is the only consumer of the fenced form (the C2 `SelectAcquire`
precedent). SASS: the bare instantiation carries **0** `MEMBAR.SC.GPU`, the fenced one exactly
**1** (and 8 more instructions). In-model (nsys, same session): up **4.38 → 4.06 µs/call**
(−0.32, the Stage B measurement was 0.31); decode **+0.80 %** (312.3 → 314.8).

## 5. Performance — the wall (the gate)

No-profiler, 200-token request, 4 runs per lane, same session, one build, the item's switch:

| Run | base (fenced up, the master path) | **shipped (bare acquire)** |
|---|---|---|
| 1 (first 200-token request of the lane) | 291.1 | 300.0 |
| 2 | 312.3 | 315.1 |
| 3 | 312.3 | 314.9 |
| 4 | 312.4 | 314.9 |
| **median of runs 2–4** | **312.3** | **314.9** |

**+2.6 tok/s = +0.83 %**; 3.2020 → 3.1756 ms/token (**−0.0264 ms**). Two further shipped-tree lanes
in the same session measured 315.1 and 314.8 (medians of runs 2–4), so the shipped end state is
314.8–315.1; the +0.80 % same-session pair is the claim.

### 5.1 The statistical gate (speed lane, seed 42, hardmode, 6 trials/lane, interleaved)

Both lanes are the same build and, after the D1 revert, the same code: the fence is the only
shipped item and it changes no arithmetic (SASS: one `MEMBAR.SC.GPU` removed). The pair is
therefore a **repeat-measure of one configuration**, and its Δ is a direct measurement of the
session churn the scoping §8 warns about (~2 points), not an effect of the change. Four campaigns
ran to completion under the GPU lock (01:07–07:05Z), each a fresh server and 3 trials:

| campaign | lane label | trials (normalised) | mean ± sd | points of 208 | CI95 |
|---|---|---|---|---|---|
| `c2d-speed-base-c1` | D1_MODE=0 | 91.83, 86.54, 89.42 | **89.3 ± 2.5** | 185.7 | [87.0, 92.0] |
| `c2d-speed-base-c2` | D1_MODE=0 | 90.87, 89.90, 92.31 | **91.0 ± 1.0** | 189.3 | [90.0, 92.0] |
| `c2d-speed-stage-c1` | D1_MODE=1 ≡ shipped | 92.31, 90.38, 92.31 | **91.3 ± 1.2** | 190.7 | [90.0, 92.0] |
| `c2d-speed-stage-c2` | D1_MODE=1 ≡ shipped | 92.79, 92.79, 91.35 | **92.3 ± 1.2** | 192.0 | [91.0, 93.0] |

Pooled, 6 trials per lane, the pre-registered analysis (`stage3_teb_final.py` →
`plan/evidence/c2d-teb-gate.json`):

| Statistic | base (D1_MODE=0) | stage (shipped) |
|---|---|---|
| trials | 91.827, 86.538, 89.423, 90.865, 89.904, 92.308 | 92.308, 90.385, 92.308, 92.788, 92.788, 91.346 |
| **mean ± sd** | **90.14 ± 2.08** | **91.99 ± 0.95** |
| range | 86.54 – 92.31 | 90.39 – 92.79 |
| Δ (stage − base) | **+1.84**, 95 % CI [−0.36, +4.05] | |
| Welch | **p = 0.089** | |
| stage mean 95 % CI | **[91.07, 92.90]** | |
| bar | **91.99 ≥ 91.3 — met on the point estimate**; the CI's lower bound is 0.23 below | |

Rule-6 fields (campaign means): deployability 91 / 93 / 93 / 92, responsiveness 95 / 94 / 95 / 95,
total points 185.7 / 189.3 / 190.7 / 192.0 of 208.

**Reading.** The bar is met on the point estimate (91.99 ≥ 91.3) with the CI's lower bound just
below it (91.07). The Δ of +1.84 at p = 0.089 is not a claim about the change: both lanes are the
same code, so the two campaign means differing by 2.0 points (89.3 vs 91.3, then 91.0 vs 92.3) is
the same-tree churn, and it is larger than any effect this stage could have. The fence cannot move
the score through arithmetic — it removes one `MEMBAR.SC.GPU` and no instruction that computes a
value — and the earlier same-code-path campaign in this stage measured 91.0 at 04:42Z, between
these four. The score level in this session (89–92) is below the Stage C session's (92.0–92.3),
which is the machine state, not the tree.

## 6. Battery, formatting, docs

* `ctest --test-dir /tmp/c2d-build -j 1` on the delivered tree (all seven commits, including the
  kv test fix and the D1 revert): **100 % of 250 passed, `CTEST_RC=0`**
  (`plan/evidence/c2d-ctest.log`, 07:05–07:26Z). A serial run on the pre-fix tree was also
  250/250; the two parallel runs before that were 248/250 and 249/250, which is how the flake in
  §6.1 surfaced. The skips are the standing absent-artifact-fixture set.
* clang-format 23.1.1: every changed file `--dry-run --Werror` clean; the two format passes are
  whitespace-only (`69c5ff6c2`, `340f0c845`).
* The two environment variables are documented in `docs/operations.md` (the
  `ninfer_docs_guard_test` gate requires it — it caught the omission, which is recorded here
  because it is the guard working as designed).

### 6.1 The one battery flake, and its deterministic fix

`ninfer_kv_operations_test` failed in the earlier parallel battery runs and ~3/5 in the reviewer's
contended run. It is a **test ordering bug, not a library defect**: the test wrote its `0x5a`
pattern with the blocking `cudaMemset`, which runs on the **legacy default stream**, and then
checked a zero issued on the device's **non-blocking stream**, which the legacy stream does not
order against. Under contention the pattern could land after the zero.

Measured, eight concurrent instances, 5 rounds each (40 runs): **20/40 failed before, 0/40 after**;
serial: 0/20 before and after. The fix (`6711039b7`) puts the pattern write on the same stream as
the zero. `DeviceKVPagePool::zero_pages` is unchanged.

## 7. The measured end state (the D3 input)

| step | ms/token | tok/s | % of official (2.8265 ms) |
|---|---|---|---|
| master `ac5d54227` (Stage C, 312.3 measured here) | 3.2020 | 312.3 | 88.3 % |
| **+ the up's fence (the shipped end state)** | **3.1756** | **314.9** | **89.0 %** |
| the 95 % target | 2.9762 | 336 | 95 % |
| the official | 2.8265 | 353.8 | 100 % |

**What remains is 0.349 ms/token** to the official, of which 0.199 ms is needed for the 95 %
target. The stage closed 0.026 ms of the 0.692 ms the plan needs (3.8 %): the fence landed, D1 and
D2 did not, and both of the scope's prices were inflated by profiled captures (the boundary's
79 µs is 35 µs unprofiled; the split-D's 11.19 µs is unchanged by anything that keeps the
arithmetic).

For the D3 decision, the levers that remain and their *measured* standing:

| lever | measured | note |
|---|---|---|
| QSA parallel merge (D3) | unmeasured since the standing rejection; the scope priced 0.08 ms beyond A1 | needs the coordinator's ≥ 12-trials/lane score protocol |
| QSA split-D with the reference's body | 11.20 → 6.6 µs/call = **0.046 ms** if it transfers | **not bitwise**; needs the statistical gate (§3.3) |
| the token boundary | 34.8 µs, **at its floor** (§2.3) | 13.8 gather (serial by dependency) + 13.9 grammar/commit + 4 launch + 3 copies |
| HC up/down rates (B1 landed) | up 4.06 vs 3.52 official; down 4.22 vs 4.00 | 0.03–0.06 ms |

## 8. Residuals

1. **D1's boundary gate is met by the unmodified tree.** The 34.8 µs unprofiled boundary is below
   the 40 µs bar; the scope's 79 µs was a profiled artifact. The item's decode gate (+1.5 %) is
   unreachable because the whole boundary is 1.1 % of the token, and the port that tried to halve
   it measured −0.2 %.
2. **The PLE gather is serial by data dependency.** The next round's row IDs need this round's
   sampled token, and the first PLE consumer is layer 0, so neither the host gather nor an
   in-graph stage can be overlapped with GPU work. A cold-page-cache session makes it worse (the
   c2cf session showed 338 µs gathers); a one-round-ahead prefetch was measured and bought nothing
   in a warm session.
3. **The fence's safety is empirical.** 7200 runs across both forms and the hoisted-acquire
   control, 0 mismatches, plus the structural argument (dispatch latency ≫ flush window). The
   stress cannot prove the absence of a race; it bounds the per-run probability below ~4 × 10⁻⁴
   at 95 % confidence. The stage-4 select precedent (17/72 on the bare form) is the reason this is
   stated as a bound rather than a proof.
4. **D2's ≤ 8 µs target is reachable only with a numerics-visible body.** The reference's mma path
   would change the routed product's rounding (fp16 products, FP32 accumulate, a fixed fragment
   tree) exactly as the C1 residual's bf16 dot would. That is a statistical-gate decision.
5. **The profiler cannot measure this boundary.** `cudaGraphLaunch` reads 83–89 µs under
   `--trace=cuda,nvtx` and 3.8 µs without it; a 615-node graph's launch is 1.39 µs in isolation.
   Any future boundary claim must use the no-profiler trace or `D1TRACE`.
6. **`NINFER_D1_MODE=2` (no gather) remains in the tree** as the timing bound, documented as never
   shippable; the fenced up kernel's only consumer is the stress harness.
7. **The TEB level is session-dependent by more than the bar's margin.** Four campaigns of the
   *same* configuration spread 89.3–92.3 (mean 90.14–91.99 by lane label); the pooled stage mean
   91.99 clears 91.3 but its CI lower bound (91.07) does not, and the Stage C session measured
   92.0–92.3 for the same arithmetic. Any future gate at this bar needs the same-session pair, and
   the pair here is a repeat-measure, not an A/B.
8. **The stage's only shipped item is the fence**, so the score gate is a regression check, not an
   acceptance of a numerics change: the SASS diff is one `MEMBAR.SC.GPU` removed and no arithmetic
   instruction touched.

## 9. Evidence and files

* Probes: `cycle2d_graph_launch_probe.cu` (E-D1a: the launch cost vs node count),
  `cycle2d_hc_up_race.cu` (the dedicated up-edge stress) + `cycle2d-hc-up-race-results.txt` (the
  persisted run), `cycle2d_boundary.py` (the boundary decomposer: nvtx + memcpy + kernel records).
* Captures: `c2d-base-decode.{nsys-rep,sqlite}` (shipped paths, `--trace=cuda,nvtx`) and
  `c2d-stage-decode.{nsys-rep,sqlite}` (the D1 port, before its revert), with
  `-boundary.{txt,json}` and `-analysis.{txt,json}` for each.
* The no-profiler boundary: `logs/c2d-trace{0,1,2}-perf-server.log` (`D1TRACE` lines).
* Perf: `c2d-{fence1,fence0,both,ship1,p0,p0b,d2_0,d2_1}-decode-r{1..4}.json` and
  `logs/c2d-*-perf-server.log`.
* Drivers: `cycle2d_gpu.sh` (perf / nvtx), `cycle2d_teb.sh` (TEB).
* TEB: `logs/teb-compare/c2d-speed-{base,stage}-c{1,2}/` (four campaigns, all `status: completed`);
  log `plan/evidence/c2d-teb-campaigns.log`; the pre-registered analysis
  `plan/evidence/c2d-teb-gate.json` (`stage3_teb_final.py`).
* Battery `plan/evidence/c2d-ctest.log`; metrics `plan/evidence/cycle2-stage-d-metrics.md`.
* **The build lane is `/tmp/c2d-build`** (`cmake -S . -B /tmp/c2d-build -G Ninja
  -DCMAKE_BUILD_TYPE=Release -DNINFER_TARGET=rtx5090 -DCMAKE_CUDA_ARCHITECTURES=120a
  -DBUILD_TESTING=ON -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc -DCMAKE_C_COMPILER=/usr/bin/gcc-15
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 && ninja -C /tmp/c2d-build -j 32`); it is removed at the
  end of the stage (`/home` and `/tmp` pressure).
