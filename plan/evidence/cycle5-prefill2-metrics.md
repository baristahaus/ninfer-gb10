# CYCLE-5 PREFILL STAGE 2 — metrics (worker dsv41.tf4 / 1214, max)

Status: final. Every GPU run holds `flock -w 300 /home/barista/qwen4/gpu.lock`. Artifacts
are copied to `plan/evidence/cycle5-prefill2-runs/`; the temporary build dirs are removed.

## Provenance

| item | value |
|---|---|
| tree | `~/qwen4/ninfer-gb10/wt-cycle5pf2`, branch `feat/cycle5-prefill2`, commit `918fbeda1`, base master `fe43914ee` |
| 5090 stage build | `/dev/shm/c5pf2-build` (preset `rtx5090-dev`, GCC 16.2.1, CUDA 13.4.92, sm_120a), `libninfer_ops.so` sha256 `f82701c3…` |
| 5090 base build | `/dev/shm/c5pf2-base` (preset `rtx5090-release`, same toolchain), `libninfer_ops.so` sha256 `5745f3f3…` |
| sm_121a | compile-only `nvcc --generate-code=arch=compute_121a,code=sm_121a` with the Spark `platform.h`: `flash_next_qsa.cu`, `flash_next_ple.cu`, both `variant.cpp` TUs **rc=0** (`/tmp/c5pf2-sm121/`, copied to `cycle5-prefill2-runs/`) |
| artifact | `~/qwen4/artifacts/qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer` (+ `.part-0001`), sha256 `f8001ece…` |
| GPU | RTX 5090 32 GB, driver 615.78.08, CUDA 13.4 |
| prompts | `/tmp/c5pf/prompts/rep_{8k,16k,32k,262k}.json` (8,016 / 15,260 / 31,779 / 253,390 tokens) |
| baseline binary | `/dev/shm/c5pf2-base/apps/ninfer[-serve]` (master `fe43914ee`) |
| stage binary | `/dev/shm/c5pf2-build/apps/ninfer[-serve]` (commit `918fbeda1`) |

## 1. The three mechanisms

1. **Prefill determinism (`#1`).** The PLE key/value BF16 projections (the 35B artifact's
   only BF16 dense weights at prefill widths, layer 1) no longer take the cuBLAS
   `Bf16GemmContext` vendor route in `flash_next_ple.cu` (`ple_impl` and
   `ple_batch_update_impl`); they run the registered fixed-reduction BF16 MMA/small-T
   kernels (`8192x2048`, `2048x2048`). Layer-output bisection after that change still
   showed a residual run-to-run difference beginning at layer 1 (`ple_gated`); it was
   the `reduce_sum` shared-broadcast race in `flash_next_ple.cu`: consecutive
   reductions reused `partial[0]` before every thread had consumed the previous
   broadcast. The extra barrier makes `gate_kernel`/`grouped_norm_kernel` bitwise.
   The dense-vs-selected attention route also had a chunk-shape-visible ULP drift: an
   all-padding selection tile rescaled the accumulators by
   `exp2(fma(max, s, -max*s))`, which can round to a neighbour of 1. `block_maximum ==
   -INFINITY` now keeps the scale exactly 1.0, making the padded tiles exact
   identities and the dense and selected routes bitwise equal.
2. **Windowed QSA prefill workspace (`#5`).** Selection is independent per query token:
   the score/selection slabs are sized for a 256-token window (`kQsaSelectWindow`), and
   the indices slab is drained in 1024-token attention chunks (`kQsaAttnWindow`) with
   per-chunk attention launches. The capacity formula sizes the score/selection and
   index slabs by those windows, uses the true peak BF16 rows per token (`4*Q + 3*Kv +
   9*idx`; the packed query/gate scratch is released before normalized-query/attention
   are allocated), and the runtime layouts and 35B/125B variant capacity queries use the
   geometry-tagged capacity instead of the 125B maximum. `kQsaAttnWindow=1024` keeps the
   geometry-neutral capacity below 1 GB decimal even at the 16,384-token chunk.
3. **QSA prefill score packing (`#6`).** `score_groups_mma_kernel` packs four query
   tokens into the 16 MMA rows (rows 0..3 token 0, 4..7 token 1, 8..11 token 2,
   12..15 token 3), sharing each key tile across the four tokens. Each token keeps the
   original ReLU + `shfl_down(4)` + `shfl_down(8)` four-head reduction tree, so scores
   are bitwise the single-token kernel's.

## 2. Determinism and bitwise evidence

- **Run-to-run bitwise, final binary, `rep_8k`, `--no-cuda-graph`, capture prefill + 7
  ordinary logits:** auto-fit chunk 16,384 run A vs run B **all 8 captures bitwise**;
  chunk 1,024 run A vs run B **all 8 captures bitwise**.
- **Across chunk shapes, final binary, `rep_8k`:** auto (16,384), 1,024, 2,048, 4,096,
  and 8,192 chunks all **bitwise** against each other on all 8 captures (prefill +
  ordinary).
- **Across chunk shapes at 253K:** `rep_262k` auto (16,384) vs 1,024 chunks, prefill
  logits **bitwise** (all 496,640 BF16 values identical; `bitwise-final.json`).
- **Packing bitwise reference:** a temporary build of the same tree with the old
  unpacked score kernel (and no attention windowing) produced bitwise-identical logits
  to the final packed build on `rep_8k` at chunk 1,024 and auto (all 8 captures,
  prefill + ordinary).
- **Layer bisection (pre-fix):** two runs of the determinism-only build differed first
  at `layer_1` (`ple_gated`, 6,144 elements max_abs 0.00385) while `layer_0`, gathered
  PLE rows, PLE key/value projections and pre-PLE hyper were bitwise; after the
  `reduce_sum` barrier all 40 layer dumps were bitwise.

## 3. QSA workspace at 253K (capacity query, `c5pf2-qsa-workspace.txt`)

| tokens | geometry | capacity bytes | GiB |
|---:|---|---:|---:|
| 8,192 | neutral / 125B | 552,288,256 | 0.514 |
| 8,192 | 35B | 409,616,384 | 0.381 |
| 15,616 | neutral / 125B | 957,104,128 | 0.891 |
| 15,616 | 35B | 692,797,440 | 0.645 |
| 16,384 | neutral / 125B | 998,981,632 | 0.930 |
| 16,384 | 35B | 722,092,032 | 0.673 |

At max context 262,144 the 35B QSA workspace is **722,092,032 B (0.673 GiB)** at the
16,384-token chunk (and the geometry-neutral maximum is 998,981,632 B = 0.930 GiB, under
1 GB decimal). The CLI 253K run (`c5pf2-cli-262k-final.out`) resolves auto-fit
**16,384** (the resident-expert ceiling; base 15,616) and reports total model GPU
workspace **1.86 GiB** (base 6.14 GiB; this includes all model scratch, of which the QSA
slab is 0.673 GiB).

## 4. Score-kernel timing (`#6`)

`ncu --metrics gpu__time_duration.sum`, same binary workload/chunk, packed vs unpacked
kernel (`lib-nopack`, old kernel with the same host windowing):

| context / window | unpacked | packed | speedup |
|---|---:|---:|---:|
| 253K last-chunk window (rep_262k, chunk 16,384, window 29, grid 120×256 vs 120×64) | 688,448 ns | 243,360 ns | **2.83×** (0.354×) |
| 32K second-chunk late window (rep_32k, chunk 16,384, grid 16×256 vs 16×64) | 77,216–79,072 ns | 43,360–45,056 ns | 1.75× |
| 8K prompt, total score-kernel GPU time (sum of 320 ncu launches, grid 4×64 / 4×20) | — | 7.208 ms | — |

Total score-kernel GPU time over the whole 253K prompt (CUDA events around every
prefill score launch, chunk 16,384): unpacked **3,491.24 ms** vs packed **1,250.21 ms**
= **2.79×** faster (0.358×), meeting the ≤1/2.5 gate at the long-context anchor. At 8K
the score kernel is ~1.4% of prefill and packing is launch/occupancy-bound (~1.3×).

## 5. Prefill ladder (serve, one cold request per depth, `--max-context 262144
--kv-capacity auto --kv-dtype fp8 --no-prefix-reuse --spec none`)

| lane (two runs each) | 8.0K tok/s | 15.3K tok/s | 31.8K tok/s | 253.4K tok/s |
|---|---:|---:|---:|---:|
| base master `fe43914ee` auto-fit (15,616) | 15,151 (15,221/15,082) | 16,241 (16,189/16,293) | 15,750 (15,724/15,776) | 12,882 (12,870/12,893) |
| final `918fbeda1` auto-fit (16,384) | 14,790 (15,002/14,577) | 15,657 (15,642/15,672) | 15,367 (15,350/15,384) | 13,313 (13,298/13,328) |

The final auto-fit reaches the resident-expert ceiling 16,384 at every depth. The
brief's **≥25k @ 8K target is missed** (14.8k mean); the mechanisms are determinism,
workspace relief, and long-context score throughput (253K +3.3% over base). The
8K/16K/32K rows are ~2–3% below base because the 1,024-token attention chunks pay
wave-quantisation/launch overhead on short prompts (the base auto-fit chunk was already
15,616).

## 6. Decode-path verification (DFlash2 artifact `/tmp/c4s1-dflash2.ninfer`)

- **CLI k=5 fixed 8-prompt suite** (`run_suite.py`, base vs final): code A **1.993**
  (n=4), all A **1.954**, code rate 40.40% on both; ids, drafted/accepted/rounds,
  fallback and accepted-by-position **bitwise identical on 8/8 prompts**. (The brief's
  2.228 is the Stage-2c reference; master `fe43914ee` already carries tr2's 1.993.)
  Decode speed 391.6 vs base 396.4 tok/s (run noise).
- **8-prompt serve suite, DFlash2 k=5** (`repro_serve.py`):
  plain 484.6 vs base 488.1 tok/s (drafts 1075/2233 both); tools 473.6 vs 473.9
  (drafts 1057/2329 vs 1056/2329); teb 461.5 vs 460.0 (drafts 1046/2382 vs 1045/2382).
  The 476.7 tool-row reference is within run-to-run spread (final 473.6, base 473.9);
  the one accepted-token difference in `jsonl_products` tools/teb is the PLE
  `reduce_sum` race fix (the base has the race); content heads are identical.
- No file under `dflash_impl.h`, `dflash2_impl.h` or the decode kernels is changed.

## 7. Gates

| gate | result |
|---|---|
| prefill logits bitwise run-to-run | **PASS** — all captures bitwise at auto and 1,024 (8K) |
| prefill logits bitwise across chunk shapes | **PASS** — 1,024/2,048/4,096/8,192/16,384 all bitwise on 8K; 1,024 vs 16,384 bitwise on 253K |
| QSA workspace ≤ 1 GB at 253K | **PASS** — 35B 722,092,032 B (0.673 GiB); neutral 998,981,632 B (0.930 GiB) at 16,384×262,144 |
| auto-fit no longer caps | **PASS** — 15,616 → 16,384 (resident ceiling); total GPU workspace 6.14 → 1.86 GiB |
| score kernel ≤ 1/2.5 | **PASS at 253K** — 2.83× per-window / 2.79× total over the 253K prompt; 1.75× at 32K, ~1.3× at 8K |
| prefill ladder ≥ 25k @ 8K | **FAIL** — 14,790 tok/s mean at 8.0K (base 15,151); 253K 13,313 vs 12,882 |
| 250 battery | **PASS** — `ctest -j 8` on `/dev/shm/c5pf2-build`: 100% of 251 tests passed, rc=0 (416.75 s) |
| sm_121a rc=0 | **PASS** — changed CUDA TUs + both variant TUs compile rc=0 for `sm_121a` |
| guards | **PASS** — `check_format` 2505/2505; `check_docs`, `check_provenance`, `check_repo_weight`, `check_test_artifacts`, `check_test_skips` rc=0 |
| decode path untouched | **PASS** — CLI k5 ids/counters bitwise 8/8, A 1.993/1.954; tool rows 473.6 vs 473.9 |
| TEB hardmode seed-42 interleaved (≥12 trials/lane) | **PASS** — stage 91.827 (sd 0.000, n=12) vs base 91.106 (sd 0.858, n=12), Δ +0.721, Welch 95% CI [+0.176, +1.266], p=0.0141; rule mean ≥ 91.3 and Δ CI includes 0 or positive → SHIP; ABAB ×4, fresh servers, same artifact/flags, base `/dev/shm/c5pf2-base` vs stage `/dev/shm/c5pf2-build` |

## 7b. TEB hardmode seed-42 interleaved gate

12 trials/lane (4 fresh-server campaigns per lane, 3 trials each, ABAB order), same
artifact `f8001ece…` and serve flags (`--max-context 32768 --kv-capacity auto
--max-concurrency 1 --kv-dtype fp8 --host-cache-capacity=16GiB --spec none
--no-prefix-reuse`); base `/dev/shm/c5pf2-base` (lib sha `5745f3f3…`, master
`fe43914ee`), stage `/dev/shm/c5pf2-build` (lib sha `f82701c3…`, commit `918fbeda1`).
Campaign logs `~/qwen4/logs/teb-compare/c5pf2-speed-{base,stage}-c{1..4}/`; analysis
`c5pf2-teb-gate.json`.

| lane | n | mean | sd | trials |
|---|---:|---:|---:|---|
| base | 12 | 91.106 | 0.858 | 91.827, 90.385, 89.904, 92.308, 91.827, 91.346, 90.385, 90.865, 91.346, 89.904, 92.308, 90.865 |
| stage | 12 | **91.827** | 0.000 | 91.827 ×12 |

Δ **+0.721**, Welch 95% CI **[+0.176, +1.266]**, p = 0.0141. Rule (fixed before the
run): stage mean ≥ 91.3 AND Δ CI includes 0 or is positive → **PASS**. The stage mean
is 0.527 above the 91.3 bar and the CI is strictly positive.

---

## 8. Artifacts

- `plan/evidence/cycle5-prefill2-runs/`: battery, guards, workspace table, ladder
  jsonl/outputs, CLI/serve decode logs, ncu/timing logs, sm_121a logs, bitwise json,
  TEB gate json/campaign logs.
- TEB campaigns: `~/qwen4/logs/teb-compare/c5pf2-speed-{base,stage}-c{1..4}/`
  (base `/dev/shm/c5pf2-base`, stage `/dev/shm/c5pf2-build`; same artifact/flags,
  ABAB interleaved, 3 trials/campaign).
