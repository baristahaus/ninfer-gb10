# Non-MoE decode pipeline port — sizing investigation (dsv41f, max effort)

Worker: dsv41f. Date 2026-12-11. Brief: `plan/briefs/nonmoe-port-scope.md`.
Read: `plan/evidence/s7-idle-study.md` §3, `plan/evidence/nvfp4-scope-e0-official-profile.md`,
`plan/evidence/moe-inmodel-anomaly.md`, `plan/nvfp4-scope.md` §2, `plan/verification-process.md`,
`plan/evidence/s7-pdl-validation-dsv41f.md`, `plan/evidence/s5b-fuse-validation-dsv41f.md`,
`plan/evidence/s5-gemv-validation-dsv41f.md`, `plan/evidence/e3b-combined-emit.md`,
`plan/evidence/s8s1-fp8-perf.md`.
Sources: official `~/qwen4/neroued-ninfer` @ `2e8058461` (build `build/rtx5090-release`, RTX 5090
sm_120a, driver 615.78.08, CUDA 13.4.92); ours `~/qwen4/ninfer-gb10` @ `0fc947ca0` (the kernel
tree is identical to the measured combined-lane base `eae932ad3`: the only `src/` delta between
the two is `src/serve/openai_common.cpp`). No product change was made; this is measurement and
source analysis only. No GPU run was needed (all numbers are re-derived from the two existing
nsys captures).

## 0. Verdict (one paragraph)

**The non-MoE gap is real, structural, and portable — but it is not one port, it is four.**
Measured device-sum: ours **3.168 ms/token**, official **2.136 ms/token** (Δ **1.032 ms**). The gap
decomposes into GDN **0.224**, HyperConnection **0.423**, QSA/attention **0.377**, LM head **0.003**,
misc **+0.005** (ours slower). The official's non-MoE wall is 1.988 ms because it also banks
**0.130 ms of HC PDL overlap** (the biggest PDL pair in its whole capture is
`combine_stream_down → up_stream_mma`, 78 edges/token); GDN has **zero** PDL and QSA's PDL is worth
**0.001 ms** — the overlap lever in the non-MoE pipeline is essentially the HC pair alone.
The port types are honestly: **schedule port** for HC (copy `combine_stream_down` + `up_stream_mma`)
and GDN (copy the fused `conv_control` SIMT projection + conv epilogue); **pure kernel rewrite** for
the QSA merge (the single highest-ROI item: 0.18 ms for 2–3 days); **launch-site edits** for PDL.
The QSA split-D kernel itself and the QSA prepare fusion are *not* worth their days (0.045 and
0.059 ms). The **PDL mechanism question is answered**: the official does not touch graph-node
attributes at all; it launches every consumer with `cudaLaunchKernelEx` +
`cudaLaunchAttributeProgrammaticStreamSerialization` **inside stream capture**, and the attribute is
recorded on the graph node at creation time. CUDA 13.4's `cudaGraphKernelNodeSetAttribute(PDL)`
returns `cudaErrorInvalidValue` by design ("Valid for launches" only); our S7-L1 failure was a
missing producer trigger plus that invalid re-apply, not a platform limit. PDL inside graphs is
**portable on this driver** — proven by the official's 211.5 overlap-starts/token and by our own
phase-1 graph replay (40 overlaps/token). **Recommendation: GO on a staged core port**
(QSA merge → HC pair + PDL → GDN conv_control → MoE-chain PDL → integration), **24–36
engineer-days**, projected **304–335 tok/s** (central ≈319) on the speed lane; **NO-GO on the
full-parity scope as one commitment** (adds 17–25 d for 0.196 ms and only pays at the optimistic
edge; the 354 target sits at the top of that band, not the centre). The port is a *speed* lever:
the q4g64 93.0 quality lane is protected by FP8 route guards, and the speed lane's pre-existing
90.3 score is unchanged — **91+ @ 354 is not delivered by this port alone**.

---

## 1. Provenance, method, and the baseline reconciliation

### 1.1 Captures and basis

| Side | Capture | Tree | Tokens | Span | Device | Idle | Launches | PDL overlaps |
|---|---|---|---|---|---|---|---|---|
| Ours | `e3b-combined-decode.sqlite` | `eae932ad3` (= `0fc947ca0` kernel tree) | 198 | 5.205 | 4.399 | 0.806 | 949.8 | 0 |
| Ours (fresher parent) | `s7-pdl-*` / `s7parent` | same | 198 | 4.98–5.09 | 4.400 | 0.374–0.686 | ~950 | 0 |
| Official | `e0-nsys-official-decode.sqlite` | `2e8058461` | 199 | 2.812–2.849 | 3.201 | 0.078 | 533.0 | 211.5 |

All per-token numbers are pass-mean over the decode passes, with the same anchors as the S7 study
(`dilated_conv_batch_kernel` ours, `embed_gather_fp8_d2048_kernel` official). Per-kernel tables:
`nonmoe-port-kernels-ours.txt`, `nonmoe-port-kernels-official.txt`; family table:
`nonmoe-port-family-table.json`; script: `nonmoe_port_scope.py`.

**Byte methodology (the brief's instruction, applied).** Every GB/s in this document is
**useful artifact-geometry weight bytes ÷ device time** — the Appendix A / walker bytes, not ncu
`lts__t_bytes`. The E0 §5 per-kernel "1173 / 1307 / 1208 GB/s" are L2-byte rates on 1.3–1.6×
amplified denominators and are **not used here**; on useful bytes the same kernels are
807/795/934 GB/s (the anomaly study's correction). The per-token byte denominators are the
combined artifact's walker numbers: GDN 1017.34, QSA 285.99, HC 343.45, LM 509.06, PLE 42.06,
shared 141.56 (loader-correct Q8 1.0625 B/w), router 42.11, routed 566.24 MB.

### 1.2 Baseline reconciliation (the brief's triple does not close)

The brief quotes "4.69 ms device / 0.374 idle / 5.2 span". Those three do not close:
4.69 + 0.374 = 5.064, not 5.2. The measured combined-lane values are:

* `e3b` (the capture with the full per-kernel table): device **4.399**, idle **0.806**, span
  **5.205**. This is the conservative baseline used for the main projection.
* the S7-PDL parent captures (same tree, later session): device **4.400**, idle
  **0.374–0.686**, span **4.98–5.09**. The idle is capture/session dependent; the S7 study's
  0.806 was a slow run. The 4.69 figure comes from the *q4g64-FP8* lane's autopsy
  (`s8s1-fp8-perf.md`: 4.88 device − 0.19 = 4.69), not the combined lane.

The projection in §8 is therefore shown against **both** idle baselines (0.806 and 0.374); the
device term is the stable one (4.399–4.400). The brief's 3.29 ms "ours" is the e3b-emit's coarser
class split (2.374 dense + 0.912 attention/norm); the kernel-level split used here is
3.168 non-MoE (2.150 dense projections + 0.341 norm/HC + 0.633 attention/GDN + 0.044
PLE/sampling/misc), which sums to the same measured device total. The two groupings differ by
0.12 ms because they draw the dense/norm boundary differently (the e3b-emit folds the HC
projections into the dense class and gate_mix into attention/norm); neither is missing a kernel.

---

## 2. Kernel inventory per family — official vs ours

The official's per-layer structure is visible in `src/models/qwen4/execution/text.cpp`,
`gdn.cpp`, `qsa.cpp`; ours in `src/models/qwen4_35b_a3b/impl/variant.cpp` and
`src/ops/launcher/hyperconnection.cu`. The table below is the fusion boundary, not just the names.

### 2.1 GDN (30 layers)

| Official launch (calls/tok, µs/call, ms/tok) | What it fuses | Ours today (calls/tok, µs/call, ms/tok) |
|---|---|---|
| `conv_control_kernel` 30 × 17.12 = **0.5136** | qkv [8192,2048] + z [4096,2048] + a/b [32,2048] control rows + causal conv + SiLU + q/k/v/z publish + g/beta gating, one SIMT kernel (`conv_control.cuh:79`, launch `convolution.cu:25`, epilogue `input_conv/kernels/output.cuh`) | `project_control_gating` 30 × 2.64 = 0.0791 (a/b+gating) + `fp8_a16_sliced_k_mma` qkv 30 × 12.87 = 0.3861 + z 30 × 6.88 = 0.2062 + `causal_conv1d_snapshot_decode` 30 × 1.65 = 0.0496 |
| `recurrent_batch_update_kernel` 30 × 2.75 = **0.0824** | GDN state update (`recurrence/rtx5090/recurrent.cu`) | `packed_batch_kernel` 30 × 2.98 = 0.0894 |
| `rmsnorm_d128_bf16x2_kernel` 30 × 0.96 = **0.0288** | gated RMSNorm (gate applied in epilogue) | `rmsnorm_d128_bf16x2` 30 × 1.05 = 0.0316 |
| `fp8_a16_split_k_gemv_kernel` 30 of 40 × 6.48 = **0.1943** | output projection [2048,4096] | `fp8_a16_sliced_k_mma` 30 of 40 × 6.71 = 0.2013 |
| **GDN total 0.8191** | | **GDN total 1.043** |

Launches: official 4/layer (120/token) vs ours 7/layer (210/token). Useful bytes 1017.34 MB:
official **1242 GB/s**, ours **975 GB/s**. The fused kernel alone carries 762 MB at **1484 GB/s**
(`conv_control`), while our equivalent four launches carry the same 762 MB at **1057 GB/s** —
the a/b control dot is latency-bound (2.64 µs for the 64 rows inside
`project_control_gating`) and the conv is a separate 1.65 µs launch. The 0.224 ms gap is
**fusion + schedule**, not extra bytes (762 MB × (1/1057 − 1/1484) = 0.207 ms, plus 0.017 ms
of recurrent/norm/out differences).

### 2.2 HyperConnection (40 layers × 2 blocks = 80 blocks)

| Official launch | What it fuses | Ours today |
|---|---|---|
| `combine_stream_down` 78 × 4.05 = **0.3162** | combine prev block + gated RMSNorm + down projection [256,8192] (170 CTAs, redundant norm per stream group, `small_mix.cuh:120`) | `combine_grouped_rmsnorm` 78 × 1.99 = 0.1549 + HC down `fp8_a16_sliced_k_mma` 81 × 6.53 = 0.5287 |
| `up_stream_mma` 80 × 3.60 = **0.2876** | up projection [8192,256] + gate mix + injection (256 CTAs, stages up weights **before** the PDL wait, `small_mix.cuh:52`) | HC up `fp8_a16_sliced_k_mma` 81 × 2.82 = 0.2282 + `gate_mix_injection_decode` 80 × 1.46 = 0.1170 |
| small variants (`stream_down` 2, `up_vector` 1, `finish_small_down` 1, `down_vector` 1, `norm_kernel` 2, `combine_vector` 1) 0.0191 | final/special blocks | `combine_kernel` 2 + `gate_mix_kernel` 1 + `grouped_norm` 1 + `dilated_conv_batch` 1 ≈ 0.0128 |
| **HC total 0.6229** | | **HC total 1.0458** |

Launches: official 2/block (166/token) vs ours 4/block (329.9/token). Useful bytes 343.45 MB:
official **551 GB/s**, ours **328 GB/s**. The official's HC is its *slowest* per-byte family (small
matrices, redundant norm work), yet it is 1.68× faster than ours because of the 170-CTA split-K
down and the fused up epilogue. **This is the largest single non-MoE gap (0.423 ms device) and the
only non-MoE PDL pair worth money (0.130 ms).**

### 2.3 QSA / attention (10 layers)

| Official launch | What it fuses | Ours today |
|---|---|---|
| `fp8_a16_gemv_kernel` 10 × 13.75 = **0.1375** | QSA projection launch (q/gate + k/v/index slots; 21.2 MB/call, 1542 GB/s) | `fp8_a16_gemv` 10 × 11.92 = 0.1192 (q/gate, 16.79 MB) + k/v/index-query 10 × 8.19 = 0.0819 + index-key 10 × 2.56 = 0.0256 = **0.2267** (20.2 MB, 891 GB/s) |
| `fp8_a16_split_k_gemv_kernel` 10 of 40 × 6.48 = **0.0648** | o_proj [2048,4096] | `fp8_a16_sliced_k_mma` 10 of 40 × 6.71 = 0.0671 |
| `prepare_kernel` 10 × 3.66 = **0.0366** | q/k RMSNorm + RoPE + cache append + index prepare (`qsa/prepare/kernel.cuh:82`) | `rmsnorm_warp` 2/layer 0.0203 + `rope_fixed` 0.0164 + `append_cache_fp8` 0.0292 + `prepare_index_query` 0.0160 + `compress_index` 0.0132 + `hadamard` 0.0086 + `sigmoid_mul` 0.0128 = **0.1165** |
| `indexer_select_all` 10 × 1.07 + `indexer_idle` 20 × 0.51 = **0.0209** | indexer top-k / placeholders | (in the prep above; no separate indexer kernel in our decode capture) |
| `sparse_gqa_split_d_kernel` 10 × 6.62 = **0.0662** | split-D sparse attention, PDL producer (`split_d.cuh:46`, trigger `:198`) | `selected_attention_split_fp8` 10 × 11.18 = 0.1118 |
| `sparse_gqa_dimension_merge_kernel` 10 × 2.64 = **0.0264** | parallel dimension merge, PDL consumer (`merge.cuh:9`, wait `:21`) | `reduce_selected_attention_splits` 10 × 20.67 = **0.2067** |
| **QSA total 0.3524** | | **QSA total 0.7288** |

Launches: official 8/layer (80/token) vs ours 16/layer (160/token). Useful bytes 285.99 MB:
official **812 GB/s**, ours **392 GB/s** — but the attention core is KV/activation-bound, not
weight-bound; the useful-weight rate is only meaningful for the projections. The decomposition of
the 0.377 ms gap:

| QSA component | Ours | Official | Δ | Port verdict |
|---|---|---|---|---|
| attention core (split + reduce/merge) | 0.3185 | 0.0926 | **0.2259** | merge rewrite 0.18 (GO), split-D schedule 0.045 (NO-GO) |
| prepare (norm/rope/append/index/gate) | 0.1165 | 0.0575 | **0.0590** | fusion, 6–8 d (NO-GO for now) |
| projections (qg + kv/index + o) | 0.2938 | 0.2023 | **0.0920** | S5-class schedule (out of this port) |
| **total** | **0.7288** | **0.3524** | **0.3769** | |

The single worst kernel in our whole non-MoE pipeline is `reduce_selected_attention_splits`:
**20.67 µs per layer for a 64-split reduction** on a 4×1×1 grid of 128 threads. The official's
merge is 2.64 µs because it parallelizes across splits (each thread accumulates a strided subset,
then a cross-warp tree). Ours serializes 64 splits per thread and is latency-bound. This is a
one-kernel rewrite, not an architecture port.

### 2.4 Norms, sampling, PLE, LM head

| Item | Ours | Official | Δ | Verdict |
|---|---|---|---|---|
| LM head [248320,2048] | 0.3057 (1665 GB/s) | 0.3023 (1684 GB/s) | 0.003 | parity — no port |
| PLE (BF16 projections + gate conv) | 0.0346 | 0.0332 | 0.001 | parity — no port |
| sampling (partial top-k, merge, sample) | 0.0071 | 0.0046 | 0.003 | parity — no port |
| embed / expand / fill | 0.0026 | 0.0011 | 0.002 | parity — no port |
| **misc total** | **0.0443** | **0.0389** | **0.005** | |

The official's `rmsnorm_d128_bf16x2` 30 × 0.96 µs is the GDN norm; ours is 30 × 1.05 µs — parity.
The QSA q/k norms are folded into the official's `prepare_kernel`; ours are 2 × 1.0 µs — part of
the prep gap above. **No norm/sampling/LM port is justified.**

### 2.5 Graph / PDL structure

| Item | Official | Ours | Port delta |
|---|---|---|---|
| Graph construction | `DecodeGraphCapture` (`cudaStreamBeginCapture` → body → `cudaStreamEndCapture`), `decode_graph.cpp:206-220` | same primitive, older `decode_graph.cpp` (323 vs 379 lines) | none — same capture path |
| Graph features | switchable sections, kernel slices/patches, child update (MTP/speculative) | older API (dump_nodes, child bindings) | not needed for this port |
| PDL launches | ~29 `pdl::launch_dependent` call sites: MoE 9, HC 6, QSA 1, linear q4/q5/q8/nvfp4 7, loop_message 5 (other model), sampling 1 | 26 sites: sparse_moe 10, HC fp8 T≥2 4, q4/q5/q8 linear 8, MoE 2, other 2 | add HC pair + fused MoE chain + (optional) QSA pair |
| Producer triggers | every MoE producer, `combine_stream_down`, `split_d`, HC small variants | `select_routes` only (S7-PDL branch; not merged) | add `trigger_dependents` to every producer |
| Decode streams | main 26 + sampling 27 (the 3-stream layout is prefill/speculative; decode PDL is same-stream) | 1 stream | none — PDL is same-stream |
| Overlap-starts/token | 211.5 (HC 78, MoE 120, QSA 9.5, small 4) | 0 | target ≥198 after the port |
| Overlap credit | 0.465 ms/token (MoE 0.334, HC 0.130, QSA 0.001) | 0 | recover 0.294 (post-fusion MoE 0.163 + HC 0.130 + QSA 0.001) |

The graph/PDL family is therefore **not a kernel port**: it is a set of launch-site edits on the
same capture path. The exact mechanism is §6. The official's extra graph API (switchable
sections) is not on the critical path for the non-MoE port.

---

## 3. Port type per family — honest classification

The brief distinguishes pure fusion (our kernels re-launched in their structure), schedule port
(their kernel design, our geometry), and structural rewrite. The classification below is by what
the *code* has to become, not by what the saving is.

| Family | Port type | Why (evidence) |
|---|---|---|
| **GDN** | **Schedule port** (not pure fusion) | Their `conv_control_kernel` is a SIMT FP8 projection (2 rows/warp, `fp8_a16_simt.cuh`) with the causal conv + state publish + g/beta gating in the epilogue. Our qkv/z are MMA sliced-K kernels; simply re-launching them in one kernel would not reach 17.12 µs (our qkv+z+control+conv is 24.04 µs). The port is their kernel body + our state-slot adapter. |
| **HC** | **Schedule port** | `combine_stream_down` is a 170-CTA split-K down with redundant per-stream norm; `up_stream_mma` is a 256-CTA up with weight staging before the PDL wait. Our 16-CTA down is latency-bound (6.53 µs for 2.1 MB). The S5B from-scratch fused attempt landed at 8.3 + 5.8 µs vs the official's 4.05 + 3.60 — 1.84× off — so **copying the official's exact schedules is the only credible route**, not re-deriving them. |
| **QSA merge** | **Pure kernel rewrite** | One small reduction kernel (~80–120 lines). Keep our partial-stat layout; parallelize the split loop. No projection/attention changes. |
| **QSA split-D** | **Schedule port** (large) | The official's `split_d.cuh` is 291 lines + plan/compact/address machinery; ours is a different split-D body. 8–12 d for 0.045 ms → not worth it in this slice. |
| **QSA prepare** | **Fusion + schedule port** | The official's `qsa/prepare/kernel.cuh` (230 lines) + `norm_rope.cuh` (158) + launch (409) fuses six of our launches. 6–8 d for 0.059 ms. |
| **QSA projections** | **Schedule port** (S5-class) | The official's `fp8_a16_gemv` runs 1542 GB/s on 21.2 MB; ours 1408 GB/s on 16.8 MB + a triple. 0.092 ms, but this is the dense-bandwidth lever (S5), not the attention architecture. |
| **Norms/sampling/LM** | **No port** | Parity (≤0.005 ms each). |
| **Graph/PDL** | **Launch-site edits** | No graph rewrite needed: the attribute is carried by capture (§6). Add `pdl::launch_dependent` + producer `trigger_dependents` + consumer `wait_for_dependencies` to the HC pair, the fused MoE chain, and (optionally) the QSA pair. |

**No structural rewrite is required for any family.** The model graph
(`text.cpp`/`variant.cpp`) keeps its op sequence; the ports are inside the ops. That is the main
reason the effort is bounded (weeks, not months).

### 3.1 Consolidated per-family table (the coordinator's one-table view)

| Family | Port type | Effort (d) | Main risk | Device saving | Wall saving | Verdict |
|---|---|---|---|---|---|---|
| **QSA merge** | pure kernel rewrite | 2–3 | reduction-order (~1e-7) | 0.180 | 0.18 | **GO — stage 1** |
| **HC pair + PDL** | schedule port (copy exact) | 6–9 | SIMT down vs MMA (~1e-6); S5B precedent (1.84× off if re-derived); PDL edge coverage | 0.425 | 0.56–0.68 | **GO — stage 2** |
| **GDN conv_control** | schedule port | 8–12 | state-slot publish semantics; control-boundary numerics; fusion of 4 launches | 0.207 | 0.21–0.28 | **GO — stage 3** |
| **MoE-chain PDL** | launch-site edits | 3–5 | producer trigger coverage; no-nsys A/B (S7-L1 was −1.5) | — | 0.163 | **GO — stage 4** |
| QSA prepare fusion | fusion + schedule port | 6–8 | 6→1 launch fusion, norm/rope order | 0.059 | 0.06–0.09 | **NO-GO (defer)** |
| QSA split-D schedule | schedule port (large) | 8–12 | 291-line kernel + plan; 0.045 ms | 0.045 | 0.045 | **NO-GO (defer)** |
| QSA projection schedule | schedule port (S5-class) | 3–5 | dense-bandwidth lever, not attention | 0.092 | 0.09 | **NO-GO (defer)** |
| LM / norms / sampling | no port | 0 | parity | 0.005 | 0.00 | **no action** |
| **Core total** | | **24–36** | | **0.813** | **0.94–1.14** | **GO** |
| **Full total** | | **41–61** | | **1.009** | **1.14–1.37** | **NO-GO as one commitment** |

---

## 4. Effort per family (engineer-days)

Calibration: the S3 NVFP4 kernel family was **6–10 d** for a full kernel family + oracle/tests +
sm_121a check (`plan/nvfp4-scope.md:389`, `briefs/s3-nvfp4-kernels.md`). The estimates below use
that as the unit; the official source is available as a reference, which cuts discovery but not
adaptation/test time.

| Family | Scope | Days | Basis |
|---|---|---|---|
| QSA merge | new merge kernel + layout adapter + tests | **2–3** | one kernel, no new math; can be made deterministic |
| HC pair | `combine_stream_down` + `up_stream_mma` + dispatch route in `hyperconnection.cu` + tests | **6–9** | 2 kernels (~235 lines) + operand/workspace adaptation + the S5B regression surface; S5B precedent says the schedule is the hard part |
| GDN conv_control | `conv_control_kernel` + conv/state epilogue + route in `flash_next_gdn.cu` + tests | **8–12** | 3 kernels + state-slot semantics (`source_slots`/`destination_slots`/records) + control numerics; the riskiest integration |
| PDL (HC + MoE chain) | launch-site edits, producer triggers, consumer waits, graph-capture verification | **3–5** | mechanism already proven (§6); the S7-PDL checklist exists |
| QSA prepare fusion | `qsa_prepare` kernel + norm/rope + metadata | 6–8 | 3 files, ~800 lines; **deferred** |
| QSA split-D schedule | official split-D body + plan | 8–12 | 291 lines + plan/compact; **deferred** |
| QSA projection schedule | `linear_split`/gemv schedule port | 3–5 | S5-class; **deferred** |
| Integration + validation | TEB A/B, reference diff, battery, sm_121a build, docs | **5–7** | verification-process rules 2/3/6; one TEB window per stage ideally |
| **Core total** | merge + HC + GDN + PDL + integration | **24–36** | 5–7 weeks for one engineer |
| **Full total** | + prepare + split-D + projection | **41–61** | 8–12 weeks |

The core is the recommended commitment. The full scope is priced so the coordinator can see that
the last 0.196 ms costs 17–25 days — more than the entire core's 0.813 ms.

---

## 5. Risk per family

### 5.1 Numerics (the score risk)

Every fusion is a numerics change. The table separates the *unavoidable* changes (accumulation /
reduction order) from the *avoidable* ones (boundary rounding the official dropped but we can keep).

| Family | Unavoidable change | Magnitude | Avoidable change | Mitigation |
|---|---|---|---|---|
| QSA merge | parallel reduction tree over 64 splits vs serial | ~1e-7 rel (fp32) | none | none needed; add a bitwise-oracle test |
| HC pair | down projection SIMT dot vs MMA; norm reduction order | ~1e-6 rel | official applies `sigmoid` to the FP32 gate accumulator; we materialize BF16 gate logits | **keep our BF16 rounding** (one line) — protects the 93.0 lane |
| GDN conv_control | qkv/z projection SIMT vs MMA; control dot reduction | ~1e-6 rel | official applies `a_log/dt_bias` to the FP32 control dot; our kernel rounds a/b to BF16 first | **keep our BF16 rounding** (one line) — this is a ~0.2–0.4 % class change if dropped |
| QSA prep (deferred) | norm/rope order | ~1e-6 | none | oracle test |

The FP8 quantization noise is 2.595 % mean rel-RMS; the port's changes are four orders of
magnitude below it. With the two rounding boundaries preserved, the expected score movement is
zero. Without them, the GDN gate change is a ~0.4 % activation perturbation on 30 layers — the
official itself runs that path and scores 91.3, but our regression bar is the q4g64 93.0 lane, so
**preserve the boundaries and measure**.

**The q4g64 lane is untouched by construction**: the official's GDN/HC kernels are FP8-only
(`FP8_E4M3FN_ROW_BF16` weights); the q4g64 lane is BF16 dense and takes the existing routes. The
QSA merge is format-agnostic and does touch the q4g64 lane, but its change is ~1e-7. The speed
lane (NVFP4+FP8) is the one that gets the new kernels; its score is already ~90.3 (below the
official 91.3), and this port does not change it. **The port is a speed lever, not a score lever.**

### 5.2 Graph capture

All new kernels are launched inside the existing `DecodeGraphCapture`
(`src/core/decode_graph.cpp:206-220`). The PDL attribute is carried by capture (proven, §6). The
new HC pair adds one PDL edge per block; the MoE chain adds three per layer. No new graph-node
attribute calls are needed. The official's extra graph features (switchable sections, kernel
slices, child updates) are for MTP/speculative and are **not** required.

### 5.3 sm_121a (GB10)

The official's new kernels live under `rtx5090/` directories. The port must be
`#if NINFER_TARGET_RTX5090`-guarded with the existing Spark fallbacks
(`dgx_spark/projected_conv_parallel.cu` for GDN, the existing BF16/FP8 HC route for Spark, the
architecture-agnostic merge for QSA). The S7-PDL lesson is explicit: the Spark build broke because
the Spark launcher did not pass the new `bool programmatic` argument. **The sm_121a build is an
acceptance criterion for every stage**, not a post-hoc check.

### 5.4 Regression surface

* GDN route guard: fire only on `tokens == 1` (decode), FP8 dense weights, the 35B geometry
  (hidden 2048, 16 qk / 32 value heads, conv channels 8192), and a non-null state view. The
  prefill and BF16 paths keep their current kernels.
* HC route guard: fire only at `tokens == 1` with FP8 down/up and a non-null injection. The
  T≥2 `launch_fp8_hc_up_mix` path and the BF16 path are untouched.
* QSA merge: replace the reduce kernel for all formats (the reduction is format-independent), but
  keep the split kernel unchanged.
* Each stage runs the 250-battery, the reference-stack A/B (verification rule 2), and the TEB
  window (rule 3). A category gap ≥5 points vs the official lane opens a root-cause entry.

---

## 6. The PDL blocker — the exact mechanism (decisive for the overlap lever)

### 6.1 What the official actually does

The official **never calls `cudaGraphKernelNodeSetAttribute`**. Its PDL is entirely a launch-time
attribute, applied *inside* the stream capture:

```cpp
// src/core/pdl.cuh:19-35 (official; identical mechanism in our tree)
cudaLaunchAttribute attribute{};
attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
attribute.val.programmaticStreamSerializationAllowed = 1;
cudaLaunchConfig_t config{...};
config.attrs = &attribute;
config.numAttrs = 1;
return cudaLaunchKernelEx(&config, kernel, args...);
```

* Producers call `cudaTriggerProgrammaticLaunchCompletion()` (`pdl::trigger_dependents`) at entry.
* Consumers call `cudaGridDependencySynchronize()` (`pdl::wait_for_dependencies`) before their
  first producer-data read.
* The graph is built by `cudaStreamBeginCapture` → body → `cudaStreamEndCapture`
  (`src/core/decode_graph.cpp:206-220`). CUDA records the launch attribute on the kernel node **at
  creation (capture) time**. That is the "creation-time attribute path".

Evidence that it survives into graph replay:

* Official E0 capture: **211.5 overlap-starts/token** (my re-derivation; the S7 study's 212.9 is
  the same measurement), all same-stream, `launchType` uniformly 0 (graph-node launches), median
  overlap depth 1.73 µs. Pairs: `combine_stream_down→up_stream_mma` 78.0,
  `decode_control_shared→decode_select` 40.0, `decode_select→decode_vector_gate` 40.0,
  `decode_vector_gate→vector_down` 40.0, `sparse_gqa_split_d→sparse_gqa_dimension_merge` 9.5,
  plus 4 small HC edges.
* Our own phase-1 capture (`s7-pdl-*`, graphs ON): **40.0 overlap-starts/token**, all
  `select_routes→nvfp4_vector_gate`, with the launch attribute and only one producer trigger.
  This is the direct proof that **stream capture does not drop the attribute** on CUDA 13.4.

### 6.2 What CUDA 13.4 rejects, and why

`cudaGraphKernelNodeSetAttribute(node, cudaLaunchAttributeProgrammaticStreamSerialization, ...)`
returns `cudaErrorInvalidValue` on CUDA 13.4. The runtime header annotates the PSS attribute
`/**< Valid for launches. ... */`, unlike the attributes marked "Valid for graph nodes, launches".
The S7-L1 branch `da0431a3a` tried to re-apply it after capture: the graph dump reported
**"applied to 0 nodes"** on a 993-node graph, and the un-cleared error killed startup at
`embedding.cu:341` and `ninfer_moe_execution_test`; `1796594ce` cleared the error but still applied
0 nodes. The re-apply is a **no-op by construction**, not a workaround.

### 6.3 Answer to the brief's question

**PDL inside graphs is portable on this driver, with no CUDA version difference.** The official
demonstrably carries it (211.5 overlaps/token) because it launches with the attribute; our tree can
do the same (phase-1 proved 40 overlaps through graph replay). The missing piece is **coverage**:
every producer in the chain must trigger, and every consumer must wait. The S7-L1 experiment
under-delivered because only `select_routes` triggered (1 of 3 MoE edges), not because the platform
blocks it. The "0.163 ms overlap lever" from the anomaly is therefore **portable in principle**;
its realisation is a per-family launch-site task (§4, 3–5 d), and its value is bounded by the
official's own measured overlap: **0.130 ms for HC, 0.163 ms for the post-fusion MoE chain, 0.001
ms for QSA**.

**Caveat (medium confidence).** The S7-L1 no-nsys A/B showed **−1.5 tok/s** even though the nsys
idle dropped 0.19–0.21 ms with 40 edges. The profiler amplifies the parent's gaps more than the
child's, so the nsys delta overstates the wall gain. The official's 0.465 ms total overlap is
measured on its own token, so the mechanism can deliver it — but only with the full edge set and
the longer kernels. Price the PDL saving at **0.15–0.29 ms** (not the full 0.465) until a
≥150-overlap/token no-nsys A/B reproduces it.

---

## 7. Savings per family (measured, useful-byte basis)

Device savings are the **port's** share of the family Δ from §2 (ours − official, same useful
bytes). For GDN the family Δ is 0.224 but the port fuses only the four projection/conv launches
(0.207); the residual 0.017 is recurrent/norm/out kernel-rate that this port does not touch. Wall
savings add the official's measured PDL credit and the launch-gap deletion. The gap deletion is priced at the
current measured per-gap 0.79 µs (S7 study); the official's 0.24 µs per remaining gap is the
reason the upper end is plausible.

| Family | Device Δ | PDL credit | Launch Δ (gaps removed) | Wall saving (range) | Confidence |
|---|---|---|---|---|---|
| GDN | 0.207 | 0 | −90 (≈0.071) | **0.21–0.28** | high on device (reference kernel), medium on gaps |
| HC | 0.425 | 0.130 | −162 (≈0.128) | **0.56–0.68** | high on device (copy exact schedule), medium on PDL |
| QSA merge | 0.180 | 0.001 | −0 (split+merge stays 2) | **0.18** | high — pure reduction rewrite |
| QSA split-D (deferred) | 0.045 | 0 | −0 | 0.045 | medium |
| QSA prepare (deferred) | 0.059 | 0 | −40 (≈0.032) | 0.06–0.09 | medium |
| QSA projections (deferred) | 0.092 | 0 | 0 | 0.09 | medium (S5-class) |
| LM/norms/sampling | 0.005 | 0 | 0 | 0.00 | parity |
| **Core (GDN+HC+merge)** | **0.813** | **0.131** | **−252 (≈0.20)** | **0.94–1.14** | |
| **Full (+deferred)** | **1.009** | **0.132** | **−292 (≈0.23)** | **1.14–1.37** | |

Separately, the MoE slice (already scoped and proven in the anomaly study) contributes
**0.337 ms device** (shared-expert fusion) and **0.163 ms PDL** (post-fusion residual). Those are
not part of this port's 24–36 d, but they are part of the end-state arithmetic; the anomaly study
owns them.

**Do not double-count.** The device Δ already includes the work of the deleted kernels; the launch
Δ is the gaps *between* launches; the PDL credit is the portion of the remaining gaps hidden by
early-start. They are disjoint.

---

## 8. Projected end state

### 8.1 The ladder

Basis: span = device − overlap + gap (the official's own identity: 3.201 − 0.465 + 0.113 = 2.849).

| Step | Device | Overlap | Gap | Span | tok/s |
|---|---|---|---|---|---|
| Today (`e3b`) | 4.399 | 0.000 | 0.806 | 5.205 | 192 (nsys) / 196 (server) |
| + MoE fusion (anomaly) | 4.062 | 0.000 | 0.806 | 4.868 | 205 |
| + non-MoE core (device) | 3.249 | 0.000 | 0.806 | 4.055 | 247 |
| + HC PDL + MoE PDL | 3.249 | 0.293 | 0.513 | 3.469 | 288 |
| + launch-gap deletion (−324) | 3.249 | 0.293 | 0.10–0.25 | **3.06–3.21** | **312–327** |
| + QSA prep + split-D + projection (full) | 3.053 | 0.294 | 0.10–0.25 | **2.86–3.01** | **332–350** |
| Official measured | 3.201 | 0.465 | 0.113 | 2.849 | 351 |

The core's **304–335 tok/s** band (central ≈319) uses the realistic 10 % schedule shortfall
(device saving 0.73–0.88) on the conservative 0.806 idle baseline. The full scope's **321–361**
band uses the same shortfall on 0.91–1.10 device saving. On the fresher 0.374-idle baseline the
same arithmetic gives core **321–337** and full **340–364** — the idle is already near the
official's, so there is less gap left to recover but also less to lose.

### 8.2 The honest band

| Scope | Conservative | Central | Optimistic |
|---|---|---|---|
| Core (merge + HC + GDN + PDL) | **304** | **319** | **335** |
| Full (+ prepare + split-D + projection) | **321** | **341** | **361** |

**The 354 target sits inside the full-scope band, at the upper third — not at the centre.** The
core alone does not reach it. The full scope reaches it only if (a) every ported kernel hits the
official's device time, (b) the idle falls to 0.10–0.15, and (c) the QSA projection schedule is
included. Those are three independent "ifs"; the central estimate is ~340.

The S7 study's own "combined realistic" (215–225 tok/s) assumed device-neutral fusion; adding the
measured device savings moves it to 247, then the PDL and gap terms move it to 304–335. The
anomaly study's 210 (MoE fusion only) and this report's 319 (core) are consistent: the port adds
~110 tok/s on top of the MoE fix.

### 8.3 Score risk

* The q4g64 **93.0** lane is protected by FP8 route guards; the only shared kernel is the QSA
  merge (~1e-7 change). Expected: no movement.
* The speed lane **90.3** is unchanged by the port (numerics preserved); it is already below the
  official's 91.3 for reasons that are not speed (quality of the NVFP4 expert route / dense FP8).
  **The port does not close the 91+ gap.**
* Each stage must pass the reference-stack A/B (rule 2) and a TEB window (rule 3). If a fusion
  drops a category ≥5 points, the stage is reverted and the boundary is re-examined. The two
  BF16-rounding preservations are the main insurance.
* If the coordinator's "91+ @ 354" means the *quality lane at 354*, this port is necessary but not
  sufficient: the official's fused HC/GDN kernels are FP8-only, so the BF16 quality lane would
  need its own schedules (the official's `mix/bf16/` fused up-mix kernels exist but are not the
  same design). That is a separate sizing, out of scope here.

---

## 9. GO / NO-GO recommendation

### GO — staged core port (24–36 engineer-days)

| Stage | Deliverable | Days | Gate |
|---|---|---|---|
| 1 | QSA merge rewrite | 2–3 | 250-battery; split/reduce bitwise-oracle; −0.18 ms device; TEB unchanged |
| 2 | HC pair + HC PDL | 6–9 | −0.42 device, ≥70 HC overlap-starts/token through graph replay; TEB A/B |
| 3 | GDN conv_control | 8–12 | −0.21 device; state-slot race test; control-boundary oracle; TEB A/B |
| 4 | MoE-chain PDL (post-fusion) | 3–5 | ≥150 overlap-starts/token; no-nsys A/B positive |
| 5 | Integration + validation | 5–7 | 250-battery; sm_121a build; reference diff; TEB; docs |

**Why GO:** the device gap is measured (1.032 ms), the savings are measured on the same captures
(0.813 ms core), the reference source is complete and small (the core's six kernels are ~740
lines: `conv_control.cuh` 86, `conv_window.cuh` 136, `output.cuh` 90, `convolution.cu` 107,
`small_mix.cuh` 235, `merge.cuh` 86), no structural rewrite is needed, and the conservative case
(304 tok/s) is a +55 % gain over
the current 196 with the quality lane untouched. The PDL mechanism is proven, not hypothesized.

### NO-GO — full-parity scope as one commitment

The deferred items add **17–25 days for 0.196 ms**: QSA prepare 6–8 d / 0.059 ms, split-D 8–12 d /
0.045 ms, QSA projection 3–5 d / 0.092 ms. Their combined value is less than the HC pair's
(0.56–0.68 ms) and the GDN fusion's (0.21–0.28 ms). They only pay off after the core lands at
official parity and the idle collapses; committing them up front risks 3–4 extra weeks for a
~20 tok/s edge case. **Revisit after stage 5 with a measured idle and a no-nsys PDL A/B.**

### Decision rule for the coordinator

* If the bar is **≥300 tok/s on the speed lane**: **GO on the core now.** The conservative case is
  304; the central is 319.
* If the bar is **354**: the port alone is not sufficient. Fund the core first (it is the
  prerequisite for any 354 path), measure the idle, then decide on the full scope + the
  idle/graph investigation. Do not commit the full 41–61 days before the core's measured result.
* If the bar is **91+ quality at speed**: the port is orthogonal; it does not move the score. The
  91+ gap is a quality-route question (speed lane 90.3 vs official 91.3), and the BF16 quality
  lane's speed would need its own port. **NO-GO on this port as a quality-at-speed solution**;
  GO on it only as the speed half.

---

## 10. Residuals and open questions

1. **The idle/gap term is the dominant uncertainty.** The e3b 0.806 vs the S7-PDL parent 0.374 is
   a session/capture difference; the port's projection swings by ~25 tok/s across it. A dedicated
   no-nsys idle A/B after stage 4 is required before trusting the upper band.
2. **The official's 0.465 ms total overlap is higher than E0 §3's printed 0.352.** My union
   computation gives 0.465 (MoE 0.334 + HC 0.130 + QSA 0.001), which closes the official's own
   span identity (3.201 − 0.465 + 0.113 = 2.849). E0 §3's 0.352 appears to be a pairwise
   attribution that double-counts; the anomaly's 0.334 MoE figure is the reliable one. This does
   not change any verdict, but the official's PDL credit is larger than the plan assumed.
3. **The official's `prepare_kernel` is QSA, not GDN.** E0's dense composition puts it in the GDN
   0.6325; the demangled name is `qsa::prepare_kernel` (10 calls = QSA layers). The corrected
   split is GDN 0.5960 (+ out 0.1943 + norm 0.0288 = 0.8191) and QSA 0.2876 (+ out 0.0648 =
   0.3524). This report uses the corrected split; the family total is unchanged.
4. **The 32×1×1 `fp8_a16_sliced` group (30 calls, 0.082 ms)** is the QSA k/v/index-query
   projections (512-row slots, 3/layer); the 8×1×1 group (10 calls, 0.026 ms) is the index-key
   slot (128 rows). The exact slot mapping is not load-bearing for the family totals.
5. **The S5B precedent is a warning, not a refutation.** The from-scratch fused HC kernels were
   1.84× off the official's; the port must copy the official's schedules, not re-derive them. If
   the port lands 10 % off, the core is 304–319 rather than 312–327.
6. **Not measured:** our kernels' L2 amplification (no ncu on the combined lane), the official's
   HBM traffic (no `dram__` counters), and the wall-clock effect of the PDL fence on the HC pair
   (the S7-PDL validation measured ~0.05 ms/token for 240 consumers; the HC pair adds 80, so
   ~0.016 ms — inside the range above).
7. **The GB10 target** is a build-compat requirement, not a perf target in this scope. The Spark
   fallbacks must be exercised at every stage.

---

## Appendix A — full per-kernel tables

`nonmoe-port-kernels-official.txt` (199 decode tokens, anchor `embed_gather_fp8_d2048_kernel`):
29 kernels, 533.0 calls/token, 3.201 ms device. The top rows are reproduced in §2.

`nonmoe-port-kernels-ours.txt` (198 decode tokens, anchor `dilated_conv_batch_kernel`):
39 kernels, 949.8 calls/token, 4.399 ms device.

## Appendix B — family table and script

`nonmoe-port-family-table.json` (produced by `nonmoe_port_scope.py`): per-family calls, device ms,
useful MB, useful GB/s, and the per-family interval-union overlap for both captures. The script
documents the family assignment rules (kernel + grid/block groups) so every number is checkable.

## Appendix C — source map (official)

| Kernel | Definition | Launch / wiring |
|---|---|---|
| `conv_control_kernel` | `src/ops/linear_attention/gated_delta_net/input_conv/fp8/rtx5090/conv_control.cuh:79` | `.../fp8/rtx5090/convolution.cu:25`; model `src/models/qwen4/execution/gdn.cpp:67` |
| conv/state epilogue | `.../input_conv/kernels/output.cuh`, `.../input_conv/kernels/conv.cuh` | `make_gdn_conv_output` |
| `recurrent_batch_update_kernel` | `.../recurrence/rtx5090/recurrent.cu` | `gdn.cpp:97` |
| `combine_stream_down` | `src/ops/gated_residual/mix/fp8/rtx5090/small_mix.cuh:120` | `small_mix.cuh:195`; `shapes/fused_h2048.cu:96`; model `text.cpp:57` |
| `up_stream_mma` | `src/ops/gated_residual/mix/fp8/rtx5090/small_mix.cuh:52` | `small_mix.cuh:211` (PDL) |
| `sparse_gqa_split_d_kernel` | `src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/split_d.cuh:46` | `split_d.cu:9`; trigger `split_d.cuh:198`; model `qsa.cpp` |
| `sparse_gqa_dimension_merge_kernel` | `.../sparse_gqa/rtx5090/merge.cuh:9` | `split_d.cu:75` (PDL); wait `merge.cuh:21` |
| `prepare_kernel` (QSA) | `src/ops/softmax_attention/qsa/prepare/kernel.cuh:82` | `prepare/launch.cu`; model `qsa.cpp:63` |
| `rmsnorm_d128_bf16x2_kernel` | `src/ops/normalization/rmsnorm/kernel/warp.cuh` | `rmsnorm/launch.cu` |
| `fp8_a16_split_k_gemv_kernel` | `src/ops/linear/kernels/fp8/split_k_gemv.cuh` | per-layer output projection |
| `fp8_a16_gemv_kernel` | `src/ops/linear/kernels/fp8/fp8_a16_gemv.cuh` | QSA query/gate |
| `fp8_a16_sliced_k_mma_kernel` | `src/ops/linear/kernels/fp8/fp8_a16_sliced_k_mma.cuh` | LM head |
| PDL primitives | `src/core/pdl.cuh:19-45` | graph capture `src/core/decode_graph.cpp:206-220` |

Our counterparts: `src/ops/launcher/hyperconnection.cu` (HC), `src/ops/linear_attention/flash_next_gdn.cu`
(GDN), `src/ops/softmax_attention/qsa/flash_next_qsa.cu` (QSA), `src/core/pdl.cuh` (identical
mechanism + a `__threadfence()` in the wait), `src/core/decode_graph.cpp`.
