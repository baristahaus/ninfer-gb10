# Operations: running the engine on GB10 nodes

Runbook for operating NInfer (the C++/CUDA inference engine) on a fleet of GB10
(Grace Blackwell) nodes: node setup, build, start, monitor, failure response,
and upgrades. One file for both humans and agents: every procedure leads with
the exact command, and the machine-readable contract at the end restates the
same facts for orchestration.

This is not the user guide. Request/response semantics: [CLI](cli.md),
[HTTP serving](serving.md). Performance methodology and baselines:
[performance](performance/qwen3.8-flash-next-125b-a6b.md). Numerical gates:
[perplexity](perplexity.md).

## 1. Node model

One node runs one engine instance. The node profile for the fleet:

- NVIDIA GB10: 20-core Arm (aarch64), one Blackwell GPU (compute capability
  12.1, build target `sm_121a`), 128 GiB unified LPDDR5x shared by CPU and GPU
  (about 121 GiB visible to the host).
- One resident model: Qwen3.8 Flash-Next 125B-A6B NVFP4 with the FP8 MTP layer
  (the "FP8 MTP" v3 artifact) and the Flash-Next Vision tower. Weights are
  70.5 GiB once resident (70.2 GiB text-only).
- One process owns the GPU. **One device-allocating job per node at a time**
  (serve, benchmark, or test). The step scripts under `tools/gb10/` abort
  (`exit 2`) when `nvidia-smi --query-compute-apps=pid` is non-empty; a
  monitoring daemon that appears only transiently can trip the guard, so a
  spurious "GPU busy" abort is retryable, but never start a second
  device-allocating job to "share" the node.
- Bounded FIFO ingress, no request preemption: at most 8 concurrent requests
  (`--max-concurrency 1..8`, startup-fixed), 16 pending requests, 30 s
  admission timeout.
- No automatic restart: a dead server stays dead until it is started again.

Disk budget per node: artifact 119 GiB (4 files, below), repo plus `build/`
(about 32 GiB), plus logs. Keep the page cache warm for fast restarts;
a cold load reads the artifact (up to 119 GiB across the four volumes)
from local storage.

## 2. Prerequisites

Toolchain (all on the node image): `cmake` ≥ 3.28, `ninja`, the CUDA 13.0
toolkit (`nvcc`), `python3`, `curl`, `nvidia-smi`.

Artifact: the four files plus the conversion report, kept together in one
directory and selected **by explicit path, never by glob or "latest"**:
| File | Size (bytes) |
|---|---:|
| `qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer` (entry) | 32,000,000,000 |
| `qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer.part-0001` | 32,000,000,000 |
| `qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer.part-0002` | 32,000,000,000 |
| `qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer.part-0003` | 30,921,610,496 |
| `qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer.conversion.json` | 103,941 |

The entry is the only path the engine opens; the `.part-NNNN` volumes are
continuations of the same artifact. The conversion report is provenance
(source recipe, verification) and must travel with the artifact. Never start
from a partially copied set; verify the five sizes before the first start.
The production artifact carries the vision component (`vision` in the
component table plus the `vision/*` ViT tensors); the canonical profile
(section 4) requires it. A server started with `--vision` against an artifact
without the component exits at startup with a missing-component error. Check
an artifact before the first start: `cd tools && python3 -m
artifact.inspect --objects --bindings "$ART" | grep -c vision` must be
non-zero (1,224 for the documented generation).


Node configuration: `tools/gb10/config.local.sh` (not committed) supplies
`ART` (artifact path), `PORT` (production: 8000), `KV_DTYPE`, `DRAFT_TOKENS`, `PYTHON`;
environment scalars override the file. The examples below use `$ART` and
`$PORT`.

## 3. Build

Canonical (build plus the full verification suite, about 21 minutes; the
build itself is about 3 minutes):

```bash
tools/gb10/step0_build_test.sh   # exit 0 only if everything below is green
```

Manual equivalent (the flags `step0` uses):

```bash
cmake --preset dgx-spark-dev
cmake --build build/dgx-spark-dev -j
```

`dgx-spark-dev` selects `sm_121a` and enables the tests and the benchmarks. It leaves
`NINFER_PERFORMANCE_TRACE` off, which is mandatory for any build you will time; the step scripts
check the cache and refuse a traced build.

Products:

| Binary | Purpose |
|---|---|
| `build/dgx-spark-dev/apps/ninfer-serve` | HTTP server (the fleet workhorse) |
| `build/dgx-spark-dev/apps/ninfer` | one-shot CLI request (smoke tests) |
| `build/dgx-spark-dev/apps/ninfer-perplexity` | fixed-corpus perplexity gate |
| `build/dgx-spark-dev/bench/ninfer_bench` | benchmarks |

`NINFER_CUDA_SYNC` needs no action on GB10: the default resolves to `yield`
on integrated devices, which is the measured-best choice there.

### Environment variables

The server and the engine read these from the process environment. None of them is a substitute for
a command-line option; they exist for measurements, diagnostics, and deployment overrides that must
not appear in a shared configuration file.

| Variable | Effect |
|---|---|
| `NINFER_CUDA_SYNC` | `spin`, `blocking`, `yield` or `auto`; how a stream wait is implemented. Read before `DeviceContext` is constructed. |
| `NINFER_VRAM_BUDGET_MIB` | positive integer MiB capping the device-memory budget. |
| `NINFER_BUDGET_DRY_RUN` | print the resident-set budget and exit before any allocation. |
| `NINFER_EXPERT_TAIL_SLOTS` | cap the expert tail slot count, for tail-limited measurements. |
| `NINFER_TIER_POLICY` | `0` disables the adaptive expert tier policy entirely. |
| `NINFER_TIER_SPLIT` | tier split override for tiered artifacts. |
| `NINFER_MOE_ROUTE_STATS` | path; one kernel runs after routing and tallies tokens and distinct experts per call. |
| `NINFER_GRAPH_DUMP` | `1` prints every CUDA graph node's type and kernel function name to stderr. |
| `NINFER_MTP_DUMP` | directory target for the MTP dump sites. |
| `NINFER_DFLASH2_BYPASS` | diagnostic: zero the DFlash2 selector's projected hidden so the edge score collapses to the unary head score and the selector takes the per-column head argmax. |
| `NINFER_FLASH_NEXT_STATE_DIR` | directory for Flash-Next state dumps. |
| `NINFER_FLASH_NEXT_STATE_FRONTIER` | execution-token count at which to capture the committed GDN convolution frontier. |
| `NINFER_FLASH_NEXT_LOGITS_DIR` | directory for Flash-Next logits dumps. |
| `NINFER_FLASH_NEXT_KV_PROBE` | `1` prints, at each MTP decode round, the text KV frontier, the bound execution row and, per page covering the prefix, the committed and protected columns, reference and writer counts, and the physical page identity. |
| `NINFER_LANE_TRACE` | turn on the lane's diagnostic prints: `[decision-gate]`, `[decision-variant]`, `[exchange-count]` (with its coverage self-check) and `[gather-hang]`. These are the instruments that excluded the per-rank accept gate, the enqueue-path split, the work variant and the shared guard as causes of the width-2 mailbox give-up; they are committed so the next session can turn them on rather than rewrite them. Off unless set; writes no state. |
| `NINFER_SCORE_DEBUG_GATHER` | print the sharded logits gather's own plan per call: rank, columns, chunk_columns, exchanges, bytes_per_column and the mailbox slot bytes. The column count enters the sharded path only here, so this is what distinguishes a chunk-boundary defect from a per-column slot-protocol defect. Off unless set; writes no state. |
| `NINFER_SCORE_DEBUG_ROUNDS` | print each scoring round's shape and its gather exchange count, per round and per rank: `count`, `first_column`, `score_cursor` and `reduce_index`. `reduce_index` advances once per gather exchange, so the difference between consecutive lines is that round's exchange count. Used to decide whether two scoring runs are structurally comparable before comparing their per-position differences. Off unless set. |
| `NINFER_SCORE_DEBUG_ROW` | a token id whose scored position should be reported in detail. For every position of a scoring round whose target is that id, prints the target row's logit, the vocabulary argmax id and its logit, and whether the round was the sharded one. This separates "this vocabulary row is wrong" from "another row poisoned the log-softmax denominator", which produce identical large-negative log-probabilities. Off unless set; writes no state. |
| `NINFER_FLASH_NEXT_KV_DUMP` | directory for a prefix KV page dump taken at the decode round: one raw page plus a JSON layout sidecar per dump, compared against the previous dump at the same frontier and page. Reports the first differing column and, per plane, classifies the differing values: whether either side is all zero, the maximum absolute difference, and the mean absolute magnitude of each side. |
| `NINFER_FLASH_NEXT_KV_PREFILL_DUMP` | directory for the same page record taken at the end of the suffix prefill. Records are never paired automatically; they exist for offline comparison against a decode dump. |
| `NINFER_FLASH_NEXT_KV_WRITE_PROBE` | `1` prints the fork's source and destination page, the page each suffix-prefill chunk's device execution-table row resolves to against the host membership, and the same comparison for the decode round's ingress row. Names a write/bind mismatch when one exists. |
| `NINFER_FLASH_NEXT_REUSE_TRACE` | `1` prints the Flash-Next prefix-cache admission trace. Each line states its rank, its serial and the cap (`256` lines per rank; one `THROTTLED` line follows the last, and later lines are suppressed). At each admission it prints the request's prompt length, requested/effective outputs, publish flag and session key, the private/shared catalog capacities and occupancy, the device-state-slot and KV-page occupancy, and every catalog checkpoint's frontier, identity tag and digests. Each checkpoint is followed by the exact predicate that rejects it (`frontier-beyond-request`, `identity-tag-mismatch`, `digest-mismatch`, `stale-index-entry`, `private-entry-not-catalogued`, `private-active-edge`, `shared-entry-not-catalogued`) or `CONSIDERED`; the selected candidate's reuse base, path and source mode and the reported hit follow. Capture lines name a shared publication or replacement slot and a planner skip. Host catalog metadata only: it reads no device memory, so no stream ordering applies. |
| `NINFER_MAILBOX_TRACE` | `1` prints the peer mailbox's first exchange as the kernel sees it — slot, vector count, payload and flag addresses, expected epoch, the value the poller saw, spins, and whether it gave up — plus the sharded group's per-rank buffer addresses with an assertion that the partial and logits pairs are distinct. |
| `NINFER_TIER_POLICY_LOCK_TRACE` | unset | prints, when a tier-policy observation blocks for 2 s, one line naming the thread that is waiting (`self`) and the thread recorded as holding the policy mutex (`holder`). The bounded attempt does not change behaviour: on timeout the same thread blocks as before, having said so first. Set it to diagnose a wedged engine whose progress thread stops in `TierPolicy::observe` |
| `NINFER_CTX_SEGMENTS` | `1` prints, at each context migration's enqueue on every rank, one line per transfer segment and one line per action the segment bookkeeping skips: rank (the rank's device index), resource class, direction, units, pages, payload bytes, copy operations, target pool, and the source/destination slot, page or Host extent. The last line before a stalled completion names the last transfer-stream work enqueued. |
| `NINFER_STATE_CLEAR_TRACE` | `1` prints, per rank and per state-image clear, three lines: the fence event state after a bounded poll and the compute stream's state; then, immediately before the memset enqueue, the destination pointer, its `cudaPointerGetAttributes` validity/owning device/type/device pointer, the logical span device, whether the owner matches the rank, the slot offset in the state-image storage, that storage's byte extent, byte count, stream handle, and `cudaStreamQuery` before the enqueue; then `cudaStreamQuery` after it. A stream already busy before the enqueue attributes a stall to prior work or the fence; one idle before and busy after attributes it to the clear. |
| `NINFER_CTX_READY_TRACE` | `1` prints, for each poll of the context frame's labelled completion event, the rank (the Program's device index), poll number, raw `cudaEventQuery` code (number and name) before it is mapped to a bool, the event and recorded-stream handles, the device that created the event, the device current at record and at poll, and the last error cleared before the query. The first 20 polls per rank print in full; after that one summary line per rank gives the poll count and the last query code. A non-NotReady result prints regardless of the throttle. |
| `NINFER_D1_MODE` | the ordinary decode PLE row gather's form. Unset or `0` is the shipped synchronous host gather on the token boundary. `2` skips the gather entirely, leaving the staging buffer stale: a timing bound for the boundary decomposition only, never a shippable mode. (Stage D measured the in-graph gather stage against form 0 and did not ship it: the PLE rows are serial by data dependency — the sampled token yields the next round's row IDs — and the first PLE consumer is layer 0, so the graph waits for the gather exactly as the host did. The stage moved the 14 µs from the boundary into the graph and measured −0.2 % decode.) |
| `NINFER_QSA_SPLIT_D` | the QSA decode attention core's form. Unset or `1` is the shipped split-D + dimension-merge core (the official's tensor-core body: 32-key tiles staged with `cp.async`, `ldmatrix`/`mma_f16` QK and PV, the D-warps-share-logits split, and a programmatic-dependent dimension-merge consumer). `0` selects the previous core (the per-lane BF16 products with a five-level shuffle tree plus the A1 split-reduce), which is bitwise-stable but slower. The two forms differ in the reduction order and therefore in rounding; the statistical score gate, not a bitwise diff, decides between them. Diagnostic switch for A/B campaigns; unset in production is the split-D form. |
| `NINFER_D1_TRACE` | `1` prints one `D1TRACE` line per ordinary decode token to stderr: `gap_us` (the device-time distance between the previous round's graph end and this round's first stream work), `submit_us` (host submit before the launch), `launch_us` (the `cudaGraphLaunch` call) and `wait_us` (the round's device wait). The three add to the token boundary as the GPU sees it, without a profiler. Two extra event records per token; unset in production. |
| `NINFER_ROUND_TRACE` | `1` prints the round-dispatch trace: every executor `submit` (ticket, frame kind; each rank's frame-enqueue enter/return/throw with the rank and CUDA device index; then the phased stage-machine progress, which runs concurrently per rank), every per-rank `poll` result (event kind and ticket, or none; whether a failure is recorded), every per-rank `commit`, and one-time gate lines naming the phased dispatch and where a single rank's event releases the next round. Poll lines are throttled: the first 8 per rank print in full, then at most one per rank per 500 ms; an event or a recorded failure always prints, and every throttled line states the throttle. Read once; unset in production. `start.progress.end` is a SINGLE-RANK-ONLY point: it sits inside `RankProgramImpl::start()`, the single-rank entry point (program/lifecycle.cpp:227-246), so it never fires in two-rank mode, where the equivalents are `submit.progress.begin` and `submit.progress.end`. Its absence from a two-rank trace is by construction, not a missing anchor, and it must not be re-anchored. |
| `NINFER_COLLECTIVE_AUDIT` | `1` makes every collective call record its call site's label per rank, and compares the two ranks' label-to-count maps: per frame after the enqueue phase (a frame whose branches differ between the ranks) and per round cumulatively at each frame boundary (a frame LAG -- one rank a frame ahead -- which leaves every frame's own maps equal). The failure prints BOTH maps, for example `rank0 {columns:128, decision.decode.1col:1} rank1 {columns:128}`. Debug builds only: `NDEBUG` compiles it out, so a release build pays nothing, and unset changes no behaviour. See `src/core/collective_audit.h`. |
| `NINFER_STATUS_FILE` | a path: makes each exchange kernel write FOUR WORDS PER RANK into a MAP_SHARED, page-locked file at that path, readable from a separate process while a stream is hung. `[0]` entry counter (how many exchange kernels have STARTED on this rank), `[1]` published target (this launch's target epoch), `[2]` last peer value seen (written every 4096 probes), `[3]` exit counter (how many launches have EXITED). Read it as: entry did not advance means the kernel never started, so the question becomes what is ahead of it on the stream; entry advanced with last-seen below target and the peer's own word showing a target means the write is not visible (fence, mapping or stale load); entry and exit both advanced means the kernel ran to completion and the publish was lost; entry advanced with last-seen never changing means the kernel is stuck BEFORE the spin, in the publish sequence. It is the only exchange diagnostic that works in both observed failure surfaces -- a round that hangs with no give-up and a round that gives up at the spin budget -- because it is written from the kernel and read from another process. Debug-only in effect (it is diagnostic code, not a production path); unset allocates nothing, maps nothing and the kernel writes nothing. The words are observational and are not the exchange flags, which stay in the mailbox's mapped slab. |
| `NINFER_FOLD_TRACE` | unset or `1`: when set, the commit path's replay-fold loop prints, per row, the fold predicate's two operands -- `accepted_tokens` and `host_egress->counts[i]` -- for each rank, so a per-rank difference in the predicate is visible rather than inferred. The predicate `backend == Mtp || accepted < counts[i]` selects whether the row issues a device-to-device continuation copy and sets `device_work`, and `device_work` is what decides whether the frame parks in `ComputeStage::Retiring` or retires immediately; a per-rank difference therefore desynchronises the round boundaries by one. Diagnostic only, off by default, host-side read of data the readback already copied. On the plain width-2 lane this prints NOTHING, because the give-up happens at the round's first exchange in the traversal, before the commit stage runs -- that silence is the measurement, and it exonerates the fold for that failure. |

`tools/check_docs.py` runs as the `ninfer_docs_guard_test` CTest and fails when a serve flag, a
CLI flag, a benchmark flag or an environment variable is read without a line here or in the
serving, CLI or benchmark reference. It also checks the preset names, the binary paths and that
every source file is compiled by a CMake target.

## 4. Starting the server

The canonical GB10 production profile (full model context, two lanes, FP8 KV,

```bash
build/dgx-spark-dev/apps/ninfer-serve "$ART" \
  --host 127.0.0.1 --port 8000 \
  --max-context 262144 \
  --max-concurrency 2 \
  --kv-dtype fp8 \
  --spec mtp --draft-tokens 3 --proposal-head optimized \
  --vision \
  --preserve-thinking \
  --request-log-jsonl "$LOG_DIR/requests.jsonl" \
  >"$LOG_DIR/server.log" 2>&1 &
```

Startup is a memory check first: if free unified memory cannot hold the load
(weights plus workspace, about 73.7 GiB), the process exits during startup
with `weights exceed free GPU memory`. With a warm page cache the server is
healthy about 23–25 s after launch (measured 24.2 s with vision; log line
`engine ready | ... | weights 70.5 GiB`). Healthy means `GET /health`
returns 200.

```bash
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do sleep 5; done
curl -sf "http://127.0.0.1:$PORT/v1/models"
```

`/v1/models` reports the advertised model alias (the artifact's `metadata.name`,
`qwen3.8-flash-next-125b-a6b`) and the effective `max_model_len` (262,144).

Operational flag subset (defaults in the right column; the full table is in
[serving.md](serving.md#server-options)):

| Option | Effect | Default / GB10 value |
|---|---|---|
| `--max-context N` | per-sequence logical ceiling | 8192 → **262144** (the model's native context) |
| `--kv-capacity N\|auto` | shared KV pool; `auto` maximizes from free memory | `--max-context` (≈147,456 tokens with `auto` on GB10) |
| `--rope-yarn-factor F` | opt-in YaRN NTK-by-parts RoPE scaling; `F>1` raises the ceiling above to the native window times `F` (`F` in `[0,4]`, so at most 1,048,576). Costs quality past the native window unless the checkpoint was tuned for it, and is refused together with a draft backend whose own position capacity is smaller | `0` (off) |
| `--rope-original-max-position N` | the checkpoint's trained window for the YaRN ramp; `0` uses the artifact's native window. Does not raise the ceiling (that stays the native window times the factor), is refused without `--rope-yarn-factor` above `1`, and is refused when `N` times the factor is below `--max-context` | `0` (the artifact's window) |
| `--max-concurrency N` | concurrent requests, `1..8`, startup-fixed | 1 → **2** |
| `--max-pending-requests N` | requests allowed to wait for admission | 16 |
| `--pending-timeout DURATION` | max preparation-plus-admission wait; `30s` or `30000ms` | `30s` |
| `--prefill-chunk N` | prefill chunk (multiple of 128) | device default **4096** on GB10; do not override |
| `--long-prefill-wait-ms N` | a multi-chunk prefill waits this long for running requests before admitting anyway; must be below `--pending-timeout` | 20000 |
| `--prefill-decode-share PCT` | decode time owed to running requests per prefill chunk | 50 |
| `--kv-dtype` | KV storage | bf16 → **fp8** |
| `--spec mtp --draft-tokens N --proposal-head optimized` | MTP speculation (Flash-Next cap K=3) | off → **mtp, 3** |
| `--request-log-jsonl FILE` | full-precision JSON-lines request log | disabled → **on** |
| `--api-key KEY` | required bearer / `x-api-key`; `/health` stays open | unset |
| `--vision` | media input (extra weights and workspace) | off → **on** |
| `--no-thinking` / `--preserve-thinking` | thinking default / closed-turn reasoning | thinking on / off |
| `--ignore-eos` | suppress the model's end-of-sequence stop tokens for every request on the instance; benchmark/measurement knob for decode-rate runs — every stream decodes to its output budget | off |

Long-prefill policy (the three behaviors above interact; measured on GB10):

- A prompt that needs more than one prefill chunk is **deferred** up to 20 s
  while a running request decodes; the running request keeps decoding at the
  50% share (about 25 tok/s during a 60K prefill; the newcomer's first token
  comes 46% later than solo).
- A short (one-chunk) request **yields** a staged prefill at a chunk boundary
  (first token about 1.7 s) and **backfills** past a deferred long request
  (first token about 1.5 s while the held 60K prompt waits the full 20 s).
- The request log's `context_cache` counters name each event:
  `admission_deferred_long_prefill`, `admission_prefill_yields`,
  `admission_short_backfills`.

Stop:

```bash
kill "$PID"        # SIGTERM: admitted requests drain up to 30 s, then the process exits
wait "$PID"
```

## 5. Monitoring

```bash
# readiness (poll every 5 s during startup; every 30 s in steady state)
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && echo OK

# liveness
pgrep -f 'ninfer-serve .*\.ninfer'

# GPU telemetry
nvidia-smi --query-gpu=utilization.gpu,power.draw,clocks.sm,temperature.gpu --format=csv

# request log: one JSON object per line (server_start, request_done, per-request records)
tail -f "$LOG_DIR/requests.jsonl"
```

- The server log (`$LOG_DIR/server.log`, stderr) carries startup milestones,
  per-request errors, and an aggregate throughput line every 5 s
  (`--stats-interval`).
- Each per-request log record carries `context_cache` (admission counters,
  blocked categories `no_feasible_plan`, `no_free_lane`,
  `unsettled_state_fork`, `context_transaction`, KV transfers), the
  `speculative` object (drafts/accepts per position), and
  `request_done.timings_seconds` (`prepare`, `ttft`, `vision`, `prefill`,
  `decode`, `total`).

Operational baselines on GB10 (measured on the 73,728 text profile, MTP K=3,
FP8 KV, greedy — full numbers and method in the [performance doc](performance/qwen3.8-flash-next-125b-a6b.md)):

| Quantity | Value |
|---|---:|
| weights resident | 70.2 GiB |
| startup to healthy (warm page cache) | ≈ 23–25 s |
| prefill rate | ≈ 2,150 tok/s |
| TTFT, 15K / 60K prompt | 7.2 s / 28.3 s |
| decode, solo 1K–8K MTP | 56–57 tok/s |
| decode, natural text, 16 streams | ≈ 49 tok/s |
| decode, script-heavy answer | ≈ 74 tok/s |

Expect requests to time out (HTTP 504 on the OpenAI/Anthropic surface) when
all lanes are busy and the wait exceeds 30 s — under fleet load that is
admission backpressure, not a fault. Check the blocked counters before
escalating.

## 6. Failure modes and response

| Symptom | Evidence | Action |
|---|---|---|
| Startup exit, `weights exceed free GPU memory` | server log tail | Another allocation holds the pool. Find it (`nvidia-smi --query-compute-apps`), stop it, verify the memory is actually released, then start. Never launch a second copy to "make one work". |
| Startup exit, missing Vision component | server log tail | `--vision` selected but the artifact has no `vision` component (check with `tools/artifact/inspect`, section 2). Drop `--vision` or supply the production (vision) artifact. |
| `Something already answers on <url>` / bind failure | tool exit 2 or server log | Stop the old server or change `PORT`. Verify with `/health` and `pgrep` that exactly one server exists. |
| Requests 504 / queue timeouts under load | request log: `pending` waits, `no_free_lane` | Normal at `--max-concurrency` saturation. Raise `--max-concurrency` (≤ 8) or `--kv-capacity` if the reservation math (`no_feasible_plan`) is the bottleneck, then restart. |
| Decode stalls while a long prompt prefills | counters: `deferred_long_prefill`, `prefill_yields`, `short_backfills` | Expected policy behavior (20 s wait, 50% share). Act only if the running request outlives the wait *and* the stall exceeds the newcomer's whole prefill. |
| First load after a reboot is very slow | startup log: materialization time | Cold page cache (up to 119 GiB read from storage). Accept it or issue one warm start after reboots. |
| Node rebooted, NVRM errors in `dmesg` | `dmesg` tail | OOM class: an allocation exceeded free unified memory and the driver tore down. Verify every device process is dead and the memory is released before the next start; start exactly one server. |
| Server dead, unknown cause | server log tail (last 40 lines) | Build/commit mismatch → rebuild and re-verify (section 7). Otherwise restart and watch the startup; if it dies at the memory check, the node is short of free memory. |

Hard rules (the incident history is in the plan doc's ncu section):

- **Pre-launch free-memory check before every device allocation**: a full
  second load needs about 73.7 GiB free unified memory. Any ad-hoc diagnostic
  that reserves large memory is subject to the same check.
- **Never run `ncu` (Nsight Compute) against a large-model process.** Its
  replay allocations on top of a ~70 GiB model exhausted the pool and took the
  node down (driver state corruption, reboot). `nsys` trace-only is the
  profiling tool for real models; profile small targets if `ncu` is needed.
- **Verify a killed run is dead before the next large allocation**: process
  gone, memory released (an orphaned allocation outlives its launcher).
- Stop with SIGTERM (30 s drain). SIGKILL only after the drain, then verify
  release.
- Drop the page cache (`sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`)
  only to force a cold-load measurement; it needs root and stalls the node.

## 7. Verifying a node

Run after a fresh build, after every code or artifact change, and after any
reboot you are unsure about. Steps are sequential; each has a pass criterion.

1. **Build and tests** (about 21 min):
   `tools/gb10/step0_build_test.sh` → exit 0, `summary.md` shows
   `100% tests passed` out of **140** (ctest) and **4** Flash-Next
   real-artifact tests.
2. **Start** (section 4) → `/health` 200 within 60 s warm.
3. **Model advertisement**: `GET /v1/models` → alias
   `qwen3.8-flash-next-125b-a6b`, `max_model_len` 262,144.
4. **Smoke request** (short, greedy; thinking disabled so the 16-token
   budget is all answer):

   ```bash
   curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
     -H 'Content-Type: application/json' \
     -d '{"model": "qwen3.8-flash-next-125b-a6b",
          "messages": [{"role": "user", "content": "Return one sentence."}],
          "max_tokens": 16, "temperature": 0,
          "chat_template_kwargs": {"enable_thinking": false}}'
   ```

   Pass: HTTP 200 with content, and a `request_done` line appears in
   `$LOG_DIR/requests.jsonl`.
5. **Vision probe** (required — the canonical profile enables media input):
   a 64×64 solid-red image must be answered `Red`:

   ```bash
   B64=$(python3 -c 'import io, base64; from PIL import Image; b = io.BytesIO(); Image.new("RGB", (64, 64), (255, 0, 0)).save(b, "PNG"); print(base64.b64encode(b.getvalue()).decode())')
   curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
     -H 'Content-Type: application/json' \
     -d "{\"model\": \"qwen3.8-flash-next-125b-a6b\",
          \"messages\": [{\"role\": \"user\", \"content\": [
            {\"type\": \"text\", \"text\": \"What single color is this image? Reply with one word.\"},
            {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$B64\"}}
          ]}],
          \"max_tokens\": 200,
          \"chat_template_kwargs\": {\"enable_thinking\": false}}'"
   ```

   Pass: the response content is `Red` (measured 2026-10-05, GB10).
6. **Max-context probe** (required — the ceiling is the model's native
   262,144, not the old 73,728 test ceiling): a ~160K-token prompt must be
   admitted (about 70 s of prefill at the measured rate):

   ```bash
   P=$(python3 -c 'print(("The lighthouse keeper logged the weather each morning before the fog lifted, noting wind, swell, and the state of the two lamp wicks in the same slim ledger. ") * 4300, end="")')
   curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
     -H 'Content-Type: application/json' \
     -d "{\"model\": \"qwen3.8-flash-next-125b-a6b\",
          \"messages\": [{\"role\": \"user\", \"content\": \"$P What does the keeper do each morning? Reply in one short sentence.\"}],
          \"max_tokens\": 16, \"temperature\": 0,
          \"chat_template_kwargs\": {\"enable_thinking\": false}}'"
   ```

   Pass: HTTP 200 with a short answer (the same prompt was rejected at the old
   ceiling).
7. **Numerical gate** (only when a change could alter numerics — kernels,
   quantization, state): the fixed-corpus perplexity protocol from
   [perplexity.md](perplexity.md) against the previous-build baseline before
   trusting the outputs.

## 8. Upgrades

Code (new commit on the shared branch):

```bash
git pull                          # record the commit: git rev-parse --short HEAD
tools/gb10/step0_build_test.sh    # section 7, steps 1 + 5 as applicable
kill "$OLD_PID"                   # SIGTERM, drain up to 30 s
# start per section 4, then steps 2-4
```

The old `build/` directory is the rollback: if the new server misbehaves,
stop it and start the previous binary (kept as `build/dgx-spark-dev/apps/ninfer-serve.old`)
or re-checkout the previous commit and rebuild. Artifacts are immutable; an
artifact change is its own operation: verify the five files and sizes (section
2), point `ART` at the new directory, run the real-artifact test
(`NINFER_QWEN38_FLASH_NEXT_WEIGHTS="$ART" ctest --test-dir build/dgx-spark-dev -R
'ninfer_qwen3_8_flash_next_(real|load_plan|frontend|fault)_test'`), restart.

## 9. Fleet operations

The node is self-contained; an orchestrator needs only the node contract:

- **Start** is idempotent: probe `/health` first; a live healthy server is the
  "started" state.
- **State machine**: absent → building → built → starting (healthy within
  60 s warm) → serving → draining (≤ 30 s) → absent. Any step that fails stays
  where it is; the orchestrator retries the step, not a fresh node.
- **Requests** go only through `127.0.0.1:$PORT` (`/v1/*`, Anthropic
  routes); routing between nodes is external to the engine.
- **Collection on incident**: `git rev-parse --short HEAD` at the repo, the
  last 200 server-log lines, the request JSONL since startup, one
  `nvidia-smi` snapshot, and the `dmesg` tail. That set is enough for every
  failure mode in section 6.

Node readiness checklist (agent-executable, in order):

```bash
set -e
: "${PORT:=8000}"          # production port
cd "$NINFER_ROOT"
test -f "$ART"                                     # 1. artifact entry present
test -x build/dgx-spark-dev/apps/ninfer-serve      # 2. built
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null \
  || ( build/dgx-spark-dev/apps/ninfer-serve "$ART" --host 127.0.0.1 --port "$PORT" \
        --max-context 262144 --max-concurrency 2 --kv-dtype fp8 \
        --spec mtp --draft-tokens 3 --proposal-head optimized --vision --preserve-thinking \
        --request-log-jsonl "$LOG_DIR/requests.jsonl" \
        >"$LOG_DIR/server.log" 2>&1 & echo $! >"$LOG_DIR/serve.pid" ; \
       for i in $(seq 1 12); do sleep 5; curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; done )
curl -sf "http://127.0.0.1:$PORT/v1/models"        # 3. model advertised
curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.8-flash-next-125b-a6b", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}'
B64=$(python3 -c 'import io, base64; from PIL import Image; b = io.BytesIO(); Image.new("RGB", (64, 64), (255, 0, 0)).save(b, "PNG"); print(base64.b64encode(b.getvalue()).decode())')
curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\": \"qwen3.8-flash-next-125b-a6b\", \"messages\": [{\"role\": \"user\", \"content\": [
       {\"type\": \"text\", \"text\": \"What single color is this image? Reply with one word.\"},
       {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$B64\"}}]}],
       \"max_tokens\": 200, \"chat_template_kwargs\": {\"enable_thinking\": false}}" \
  | python3 -c 'import json, sys; a = json.load(sys.stdin)["choices"][0]["message"]["content"].strip().lower(); assert a == "red", a'   # 4.5 vision probe: 'Red'
```

Artifact distribution between nodes: copy all five files (section 2) as one
atomic set (for example a tar of the directory), verify the five sizes on the
receiving node before the first start, and keep the conversion report
alongside.

## 10. Machine-readable contract

For orchestrators and agents. Same facts as above; commands assume
`$NINFER_ROOT` (repo), `$ART` (artifact entry), `$PORT`, `$LOG_DIR`.

```yaml
node:
  platform: GB10 (aarch64, sm_121a, CUDA 13.0)
  unified_memory_gib: 128        # ~121 visible to the host
  single_device_job: true        # one serve/bench/test process at a time
  auto_restart: false
artifact:
  files:
    - {name: qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer,              bytes: 32000000000}
    - {name: qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer.part-0001,    bytes: 32000000000}
    - {name: qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer.part-0002,    bytes: 32000000000}
    - {name: qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer.part-0003,    bytes: 30921610496}
    - {name: qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer.conversion.json, bytes: 103941}
  select: explicit entry path only (never glob or latest)
  vision: component required by the canonical profile (verify before start, section 2)
  weights_resident_gib: 70.5        # with vision (70.2 text-only)
build:
  verify: tools/gb10/step0_build_test.sh
  pass: {exit: 0, ctest: "100% out of 140", real_artifact_tests: "4/4"}
serve:
  binary: build/dgx-spark-dev/apps/ninfer-serve
  canonical_flags: [--max-context, "262144", --max-concurrency, "2", --kv-dtype, fp8,
                    --spec, mtp, --draft-tokens, "3", --proposal-head optimized, --vision,
                    --preserve-thinking, --request-log-jsonl, "$LOG_DIR/requests.jsonl"]
  health: {url: "http://127.0.0.1:$PORT/health", ok: 200}
  model: {alias: qwen3.8-flash-next-125b-a6b, max_model_len: 262144}
  ready_seconds_warm: 25
  stop: {signal: SIGTERM, drain_seconds: 30}
limits:
  concurrency: {min: 1, max: 8, fleet: 2}
  pending: {requests: 16, timeout_ms: 30000}
  long_prefill_wait_ms: 20000
  prefill_decode_share_pct: 50
memory:
  single_load_gib: 73.7
  prelaunch_free_memory_check: required
  ncu_on_large_models: forbidden      # nsys trace-only instead
monitor:
  liveness: pgrep -f 'ninfer-serve .*\.ninfer'
  gpu: nvidia-smi --query-gpu=utilization.gpu,power.draw,clocks.sm,temperature.gpu --format=csv
  request_log: $LOG_DIR/requests.jsonl
  counters: [admission_deferred_long_prefill, admission_prefill_yields, admission_short_backfills,
             admission_blocked.no_feasible_plan, admission_blocked.no_free_lane,
             admission_blocked.unsettled_state_fork, admission_blocked.context_transaction]
baselines_gb10:   # measured on the 73728 text profile, MTP K=3, FP8 KV, greedy
  prefill_tok_s: 2150
  ttft_s: {15k: 7.2, 60k: 28.3}
  decode_tok_s: {solo_1k_8k: 57, natural_16_stream: 49, script_heavy: 74}
```
