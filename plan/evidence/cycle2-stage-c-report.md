# CYCLE-2 STAGE C — the MoE work + the QSA prepare fusion (dsv41f, max)

**Status: C2 and C3 landed and are gated; C1 is a NO-GO with a measured bound. Decode
300.9 → 312.3 tok/s (+3.79 %) on the speed lane in the same session, against the master
`2489205d5` lane built in the same session. C2 (the decode select) is selection-identical and
carries ~+1.3 %; C3 (the fused decode prepare) is bitwise-identical and carries ~+2.2 %. C1
(the down's dedicated shared warp, with or without the reference's eight-row tile) is bitwise
but moves the in-model down by 0.08 µs/call — the remaining 2.4 µs is the routed instruction
path, not the warp structure.**
Branch `feat/cycle2-stage-c`, worktree `/home/barista/qwen4/ninfer-gb10/wt-cycle2c`, parent
`2489205d5` (master, the Stage B merge; master has not moved, so the branch is already on the
current master). Commits `65b044674` (C2) and `27c7ca4ab` (C3). **No merge, no push.**

## 0. Acceptance table

| # | Gate (brief) | Bar | Measured | Verdict |
|---|---|---|---|---|
| C1-1 | down ≤ 7.0 µs/call (from 8.12) | ≤ 7.0 | **8.11** (288-thread, four-row tile) / **8.11** (eight-row + dedicated warp) — in-model work; base 8.10 | **MISS** |
| C1-2 | decode ≥ +1.5 % | ≥ +1.5 % | **+0.1 %** (the MoE wall moved 0.874 → 0.871 ms/token) | **MISS** |
| C1-3 | shared boundary bitwise | 0 differing | **0 / 2048** outputs differ (both variants, probe) | **PASS** |
| C2-1 | select ≤ 2.4 µs/call (from 3.67) | ≤ 2.4 | **1.66** (fixed-indices sort + one fence per CTA) | **PASS** |
| C2-2 | acquire stress ≥ 240 runs, 0 mismatches | 0 mismatches | **280 / 280 identical** on all three acquire forms | **PASS** |
| C2-3 | decode ≥ +1 % | ≥ +1 % | **≈ +1.3 %** (C2's MoE-wall share −0.042 ms/token; combined +3.79 %) | **PASS** |
| C3-1 | prepare ≤ 0.07 ms (from 0.116) | ≤ 0.07 | **0.0451 ms** (fused 3.23 µs/layer + the post-attention gate 1.28) | **PASS** |
| C3-2 | decode ≥ +1.5 % | ≥ +1.5 % | **≈ +2.2 %** (prepare −0.071 ms/token; combined +3.79 %) | **PASS** |
| C3-3 | oracle test, fused vs separate, bitwise | 0 differing | **0 differing bytes over 6 trials**, all 9 output buffers | **PASS** |
| — | battery | green | **100 % of 250 passed** (455.8 s) | **PASS** |
| — | sm_121a compile | rc = 0 | `route.cu` and `flash_next_qsa.cu` rc = 0 under `-gencode arch=compute_121a,code=sm_121a`; the cubin carries both `prepare_decode_kernel` shapes | **PASS** |
| — | SASS multiset (master vs stage) | no unintended change | 6,179 vs 6,182 functions, 5,667 bodies byte-identical; the only differing bodies are the moved QSA kernels, the two new fused kernels, the two new select instantiations, and the four `nvfp4_vector_down` instances (§6) | **PASS** |
| — | not merged | — | branch only | **PASS** |

**The stage's decode result: 300.9 → 312.3 tok/s (+3.79 %, −0.121 ms/token)** on the speed
lane. Base = `/tmp/c2c-master-build` (master `2489205d5`), stage = `/tmp/c2c-build` (this
branch), both built in this session, runs 2–4 of four 200-token requests per lane (§5).
**Correction (cycle-2 Stage D, the glm53f review's required fix):** the first issue of this
report printed a §5 table whose values were the lanes' 8-token probe requests, not the
200-token requests the header claimed. §5 is now re-derived from the 200-token requests in
`c2cf-{base,stage}-perf-server.log`; the corrected result is **+3.79 %** (the old table
understated it by 0.02 pp). The acceptance verdicts are unchanged.

## 1. What was measured, and how

Every item got an E-A-style standalone probe before any implementation, under
`flock -w 600 /home/barista/qwen4/gpu.lock`:

* **C1** `cycle2c_down_probe.cu`: the shipped `nvfp4_vector_down<4, 8, …>` against three
  structures (four rows + a dedicated ninth warp; eight rows; eight rows + the ninth warp), on
  one synthetic bank and one shared Q8 bank, with a bitwise output compare on all 2048 values.
  Timed event-wise (dispatch-inclusive) and under nsys (kernel duration).
* **C2** `cycle2c_select_race.cu`: the shipped `select_routes` against the three acquire forms
  and the fixed-indices local sort, with an adversarial producer (triggers its dependent at
  entry, writes the scores at the end of a 0–24 k cycle spin) and a bitwise compare of
  ids/coefficients/beta against the fully-synchronized reference.
* **C3** `cycle2c_prepare_oracle.cu`: the seven shipped prepare launches against the fused
  `prepare_decode_kernel`, on identical synthetic operands, comparing every output byte
  (normalized query/key, prepared index query, FP8 K/V pages and scales, raw index pages,
  position pages) over six trials that cover the compress and no-compress positions.

The in-model numbers come from nsys captures of 199–200-token decode windows
(`c2c-*-decode.sqlite`), with per-kernel **work** = duration − max(0, predecessor_end − start)
as in the scope's §2.3, and the MoE chain wall = the union of the router→select→gate→down
intervals.

## 2. C1 — the MoE down's shared warp: NO-GO, with the bound measured

### 2.1 The probe (warm, nsys kernel durations, 40 launches per arm)

| Arm | grid × block | median µs | vs shipped |
|---|---|---|---|
| shipped (four rows, 256 threads) | 512 × 256 | **6.240** | — |
| four rows + dedicated shared warp | 512 × 288 | 5.984 | −0.26 |
| eight rows (the reference's tile), 256 threads | 256 × 256 | 5.536 | −0.70 |
| **eight rows + dedicated shared warp (the reference's structure)** | **256 × 288** | **5.312** | **−0.93** |

All four arms produce **bitwise identical** outputs (0 / 2048 differ): the shared row's
arithmetic, lane mapping and reduction order are unchanged; only the warp that runs it and the
tile height change.

The warm probe is L2-resident (the eight experts' down matrices are 4.5 MB), so it measures the
instruction/dispatch path. In-model the weights are cold per layer.

### 2.2 In-model (nsys, 198–199 decode passes)

| | base | four-row + warp (288) | eight-row + warp (288) |
|---|---|---|---|
| down duration µs/call | 19.00 | 19.00 | 19.00 |
| down **work** µs/call | **8.10** | **8.11** | **8.11** |
| chain wall ms/token | 0.8739 | 0.8744 | 0.8707 |

The wall moves by 0.08 µs/call at best (−3.2 µs/token, +0.08 % decode). The cold kernel is
HBM-bound: the same 6.0 MB moves in 8.1 µs (740 GB/s) whatever the tile or warp count. The
reference's 5.72 µs work on the same bytes (1054 GB/s) is not a warp-structure effect — its
routed dot runs on the bf16 `fma.rn.f32.bf16` path with 16-byte code loads, while ours decodes
e2m1x2 to half2, multiplies in f16 and converts to float per element. That is a different
numerics-visible change (and a different item), so it is left unshipped and noted as the C1
residual.

**Verdict: NO-GO.** The dedicated shared warp is bitwise and free, but it is worth 0.08 µs/call
against a 1.12 µs gate. The shipped down is unchanged (the experiment's template argument was
reverted before the merge; `cycle2c_down_probe.cu` records the measurement and the diff).

## 3. C2 — the select: the sort form is the lever, not the fence

### 3.1 The acquire forms (probe, adversarial stress)

| Form | stress (280 runs) | work µs |
|---|---|---|
| per-thread `cudaGridDependencySynchronize` + `__threadfence` (shipped) | 0 mismatches | 3.84–3.97 |
| one fence per CTA + barrier | 0 mismatches | 3.84–3.90 |
| bare `cudaGridDependencySynchronize` (the reference's form) | 0 mismatches | 3.87–4.00 |

The stress **did not reproduce a race for the bare form** (the stage-4 stress found 17/72
mismatches on a different edge). Per the Stage B precedent the bare form is rejected as
unproven, and the acquire form is worth only ~0.1 µs — it is not the 2.3 µs gap.

### 3.2 The local-sort form (the lever)

The reference decode select calls `select_experts<Shape, true>` — the **fixed-indices** local
sort (a full bitonic order with the same strict comparator) — while our decode path called the
insertion sort. On the same score vectors:

| Form | work µs | equivalence |
|---|---|---|
| insertion (shipped) | 3.84–3.97 | reference |
| **fixed indices** | **1.98** (per-thread) / **1.86** (per-CTA) | **0 / 1024 trials differ** |

The 1024 trials cover uniform random, duplicate-heavy, monotone and near-tie score vectors;
ids, coefficients and the shared gate match bit for bit. The bitonic network is a correct sort
of the same eight candidates, and the comparator (score desc, id asc) is a total order because
the ids are distinct, so the selection is unique.

### 3.3 The prefill `network_topk` select also moves to the per-CTA form

The launch condition is `plan.network_topk || tokens == 1`
(`src/ops/moe/kernels/cuda/routing/route.cu:218–228`), so the **125B network-top-k prefill
select** changes too: it goes from `select_routes<S, false, false, PerThread>` to
`select_routes<S, false, true, SelectAcquire::PerCta>`. The selection is bitwise the insertion
path's (§3.2), and the per-CTA form is the same acquire the gate/up/down kernels use, but "the
prefill path is unchanged" is not literally true for that path. The 35B prefill path (the
`else` branch: `tokens > 1`, no network top-k) keeps `PerThread` and the insertion sort
byte-for-byte.

### 3.4 In-model (nsys, 198–199 decode passes)

| | base | stage |
|---|---|---|
| select duration µs/call | 4.62 | **2.58** |
| select **work** µs/call | **3.69** | **1.66** |
| MoE chain wall ms/token | 0.8739 | **0.8316** |

The shipped change: the decode path (`tokens == 1`) launches
`select_routes<Shape, false, true, SelectAcquire::PerCta>` — fixed indices plus one gpu-scope
fence per CTA carried by the barrier (the form the gate/up/down kernels already use). The
prefill path is unchanged. The change applies to every shape's decode (the q4g64 quality lane
included); the selection is the same one the insertion path produces, so no score can move
through it.

## 4. C3 — the fused decode prepare

### 4.1 The design

`prepare_decode_kernel<G>` (`src/ops/softmax_attention/qsa/prepare_decode.cuh`) runs the whole
block as one launch: grid `(q_blocks + 1 + kIndexHeads, tokens)`, 128 threads.

* `q_blocks = ceil(kQueryHeads / 4)` blocks, one query head per warp: RMSNorm (the warp
  kernel's pair mapping, reduction and Offset epilogue) → rope (`fixed_sincos<D256R64>` +
  `apply_rope_head<256,32>`, staged in shared memory) → the Hadamard rotation.
* the key block: one warp per KV head runs norm + rope **and then that head's paged K/V append**
  (so the append reads the values its own lane just wrote); one warp writes the raw index key
  and the three rope positions; after a barrier the whole block runs the index-group
  compression. The compression reads the current token's index key from the projection (the
  value the append would have copied) instead of the raw page the same launch is writing, and
  the barrier orders it after the raw append, so there is no cross-block dependency.
* one block per index-query head: the original block-wide norm (four-warp `block_sum`) + rope.

The seven kernels' code moved into the same header and the fused kernel calls the same device
functions; `flash_next_qsa.cu` keeps the separate launches for every other lane (prefill, the
125B geometry, the BF16 cache) and uses the fused kernel for the 35B FP8 decode only.

### 4.2 The oracle

`cycle2c_prepare_oracle.cu` runs the shipped launches (the library's
`rmsnorm_warp_bf16x2_kernel<Offset,128,true,256>`, `rope_fixed_kernel<D256R64,16,2>`, and the
moved prepare kernels) and the fused kernel on identical operands, then compares every output
byte. Six trials at cache positions 67, 63, 65, 70, 70, 70 (compress and no-compress paths):

```
trial 0 (position 67): 0 differing bytes
trial 1 (position 63): 0 differing bytes
trial 2 (position 65): 0 differing bytes
trial 3 (position 70): 0 differing bytes
trial 4 (position 70): 0 differing bytes
trial 5 (position 70): 0 differing bytes
fused vs separate: 0 differing bytes over 6 trials
```

Buffers compared: `normalized_query` (16×256), `normalized_key` (2×256), `index_query` (4×128),
`k_pages`, `v_pages` (256 KB each), `k_scales`, `v_scales`, `raw_pages`, `position_pages`.

### 4.3 In-model (nsys, 199 decode passes)

| launch | base µs/call | stage µs/call |
|---|---|---|
| rmsnorm q (`rmsnorm_warp` [4,1,1]) | 1.04 | — |
| rmsnorm k (`rmsnorm_warp` [1,1,1]) | 0.97 | — |
| rope (`rope_fixed` [1,1,1]) | 1.66 | — |
| Hadamard (`hadamard_rows` [16,1,1]) | 0.87 | — |
| index query (`prepare_index_query` [4,1,1]) | 1.62 | — |
| append (`append_cache_fp8` [1,1,1]) | 2.92 | — |
| compress (`compress_index_groups` [1,1,1]) | 1.31 | — |
| **fused prepare** (`prepare_decode` [9,1,1] 128) | — | **3.23** |
| post-attention gate (`sigmoid_mul`) | 1.28 | 1.28 |
| **prepare block** | **0.1168 ms/token** | **0.0451 ms/token** |

The fused kernel's 3.23 µs is the critical block's path (the key block: norm+rope+append+raw
then the compression); the 11.7 → 4.5 µs per layer is 6 fewer launches and the work moved off
the serial per-kernel tails.

## 5. Performance — the wall (the gate)

No-profiler, 200-token request, 4 runs per lane, same session (master build vs this branch).
**Provenance:** every value in this table is a `max output 200` request from
`logs/c2cf-{base,stage}-perf-server.log` (requests 3, 6, 9, 12 in each lane), read from the
server's own `decode <x> tok/s` field. The earlier issue of this section printed the lanes'
`max output 8` probe requests (the interleaved warm-up/measure pairs) under a 200-token
header; the 8-token medians were 300.25 / 311.50, i.e. 0.65 / 0.80 tok/s below the true
200-token medians — conservative, and the reason the original claim read +3.77 %.

| Run | base tok/s | stage tok/s |
|---|---|---|
| 1 (first 200-token request of the lane) | 297.4 | **237.5** |
| 2 | 301.0 | 312.4 |
| 3 | 300.9 | 312.3 |
| 4 | 300.8 | 312.3 |
| **median of runs 2–4** | **300.9** | **312.3** |

+11.4 tok/s = **+3.79 %**; ms/token 3.3234 → 3.2021 (−0.1213 ms). The same-session base
reproduces master's 300.9 exactly.

The two lane-first requests are excluded by the runs-2–4 rule applied to both lanes, and the
rule is not flattering to the stage here: the stage lane's first 200-token request ran at
237.5 tok/s (842 ms for 200 tokens vs 653–682 ms for the rest), an 0.85 ms/token first-use
outlier that the base lane did not show (297.4, −0.03 ms/token off its own median). The
exclusion is the pre-registered one, identical in both lanes; including all four runs moves
the base median to 300.85 and the stage median to 312.3 (+3.82 %), so the direction is the
same. The outlier is not root-caused: the 8-token requests that precede it use a different
decode graph bucket, and a first-touch cost inside the 200-token bucket is the leading
hypothesis, but no capture isolates it (the nsys window capture is a single 200-token
request, `c2cf-stage-window.json`).

Per-item attribution: C2 −0.042 ms (MoE wall 0.874 → 0.832), C3 −0.071 ms (prepare
0.1168 → 0.0451); the remaining −0.009 ms is the 60 fewer launches per token (6 per layer × 10
QSA layers) at ~0.15 µs each. TTFT and prefill are flat (the prepare fusion is decode-only).

## 6. Battery, SASS, sm_121a, formatting

* `ctest --test-dir /tmp/c2c-build -j 4`: **100 % of 250 passed** (455.8 s,
  `plan/evidence/c2c-ctest.log`); the skips are the standing absent-artifact-fixture set.
* sm_121a (S3 recipe, hand-expanded Spark `platform.h`, `-gencode
  arch=compute_121a,code=sm_121a`): `route.cu` and `flash_next_qsa.cu` **rc = 0**;
  `cuobjdump --list-elf` → `c2c-flash_next_qsa.121a.1.sm_121a.cubin`, whose symbols carry
  `prepare_decode_kernel<QsaShape<2048,16,2>>` and `<2560,24,2>`.
* SASS multiset (master `/tmp/c2c-master-build` vs stage `/tmp/c2c-build`, per-function
  instruction hashes): 6,179 vs 6,182 functions; **5,667 function bodies byte-identical**; 8
  bodies only in base and 11 only in stage. The differences are exactly the intended set: the
  moved QSA kernels (new namespace), the two `prepare_decode_kernel` instantiations, the two
  new `select_routes` instantiations (fixed indices + per-CTA), and the four
  `nvfp4_vector_down` instances (the C1 experiment's refactor was reverted, so these are the
  shipped forms re-emitted). One extra `rope_generic_kernel` instance in the `flash_next_qsa`
  TU differs by one constant-pool offset (its dispatch instance is byte-identical).
* clang-format 23.1.1: every changed and added file is clean (`--dry-run --Werror`).

## 7. Evidence and files

- Probes: `cycle2c_down_probe.cu` (C1), `cycle2c_select_race.cu` (C2),
  `cycle2c_prepare_oracle.cu` (C3); analysis helper `cycle2c_chain.py`.
- Captures: `c2c-{base,down3,sel1,fix0,fix1,fuse}-decode.{nsys-rep,sqlite}` +
  `-analysis.{txt,json}` + `-chain.json`; final gate `c2cf-{base,stage}-decode*`.
- Perf: `c2c-{base,stage}-decode-r{1..4}.json` (switch A/B), `c2cf-{base,stage}-decode-r{1..4}.json`
  (final master vs branch); server logs `logs/c2c*-perf-server.log`.
- Drivers: `cycle2c_gpu.sh` (the experiment switches), `cycle2c_final_gpu.sh` (master vs final),
  `cycle2c_text_check.py` (the text probe used to show the model is non-deterministic across
  identical runs — see §8.2).
- Battery `plan/evidence/c2c-ctest.log`; metrics log `plan/evidence/cycle2-stage-c-metrics.md`.
- **The build lanes were removed at the end of the stage** (`/home` and `/tmp` pressure).
  Rebuild with the Stage B recipe (`cmake -S . -B /tmp/c2c-build … -DBUILD_TESTING=ON … &&
  ninja -C /tmp/c2c-build -j 32`), and master likewise for the base lane.

## 8. Residuals

1. **C1's remaining 2.4 µs is the routed instruction path, not the warp structure.** The
   reference's down runs 16-byte code loads with `fma.rn.f32.bf16`; ours decodes to half2,
   multiplies in f16 and converts per element. Closing it is a numerics-visible change (the
   routed product would round to bf16 instead of f16) and needs the TEB gate; not attempted.
2. **The text oracle is unusable on this model.** Two identical base-lane runs of the same
   temperature-0, seed-42 request differ at the first token (935 vs 970 bytes): the prefill
   MoE's atomic epilogue makes the model non-deterministic across processes. C2's equivalence
   is therefore proven at the kernel level (1024 score vectors), not end-to-end.
3. **The C2 acquire stress did not reproduce a race for the bare form** (280/280 identical).
   The bare form is rejected as unproven, not as proven unsafe; the shipped form keeps a fence.
4. **The fused prepare is 35B-FP8-decode only.** The 125B geometry, the BF16 cache, prefill and
   the reused-index path keep the separate launches. The fused kernel is written generically
   (`G::kQueryHeads`, `G::kKvHeads`) but only the 35B shape is enabled and tested.
5. **The q4g64 quality lane runs the new decode select** (its routing path is the same code).
   The selection is bitwise the insertion path's, so its numerics cannot move; its decode read
   179.7 → 190.8 tok/s in single 120-token runs (noisy, and faster because the select is
   faster).
6. **The select's `Bare` acquire variant remains in the header** as the measured alternative;
   the shipped launch uses `PerCta`. The stress harness is the only consumer of `Bare`.
