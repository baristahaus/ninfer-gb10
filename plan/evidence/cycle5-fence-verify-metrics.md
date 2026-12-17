# CYCLE 5 FENCE VERIFY — metrics (the raw runs)

Hypothesis: 1214-review finding #4 — the HC down→up bare PDL acquire
(`fp8_hc_stream.cuh:304`, `Fence=false` at `:266`) races the producer's L2 flush on the
completed-producer fast path (`pdl.cuh:45-54`).
Harness: `plan/evidence/cycle5fv_hc_up_stress.cu`, driver `cycle5fv_stress_matrix.sh`,
burn `cycle5fv_burn.cu`. Binary `/tmp/c5fv_stress` (CUDA 13.4.92, sm_120a), built against
wt-cycle5fv @ f13c93e53. GPU: RTX 5090, driver 615.78.08. Every run is bitwise-compared
(block_input 2048 bf16, next_injection 4, state 2048) against a fully synchronized producer
plus a plain non-PDL launch. Date 2026-12-17.

## SASS record (cuobjdump, the stress binary)

```
hc_up_stream_mma_kernel<Geometry<2048,256>, Combine=true, Fence=false>  ACQBULK=1 MEMBAR.SC.GPU=0
hc_up_stream_mma_kernel<Geometry<2048,256>, Combine=true, Fence=true >  ACQBULK=1 MEMBAR.SC.GPU=1
```

The bare wait itself compiles to ACQBULK (a bulk acquire) on sm_120a; the fence adds exactly
one MEMBAR.SC.GPU per kernel.

## The arms (raw RESULT lines; smoke runs included in the totals)

Smoke validation (5 reps/cell):
```
RESULT form=bare    mode=eager delay=0   evict=0   runs=225  mismatches=0
RESULT form=fence   mode=eager delay=0   evict=0   runs=225  mismatches=0
RESULT form=waitctl mode=eager delay=0   evict=0   runs=225  mismatches=0
RESULT form=nowait  mode=eager delay=0   evict=0   runs=225  mismatches=162   <- positive control fires
RESULT form=bare    mode=graph delay=0   evict=0   runs=225  mismatches=0
RESULT form=bare    mode=mix   delay=0   evict=0   runs=225  mismatches=0
RESULT form=bare    mode=eager delay=0   evict=256 runs=225  mismatches=0
RESULT form=bare    mode=eager delay=20  evict=0   runs=225  mismatches=0
```

Matrix (reps per (shape, spin) cell; cells = shapes × spins; shapes {1×256, 256×64, tiny 1×32},
spins {0…24000} unless noted):
```
E1  RESULT form=bare    mode=eager delay=0   evict=0   runs=2700 mismatches=0   (cold)
E2  RESULT form=fence   mode=eager delay=0   evict=0   runs=900  mismatches=0
E3  RESULT form=bare    mode=eager delay=5   evict=0   runs=900  mismatches=0
E3  RESULT form=bare    mode=eager delay=10  evict=0   runs=900  mismatches=0
E3  RESULT form=bare    mode=eager delay=20  evict=0   runs=900  mismatches=0
E3  RESULT form=bare    mode=eager delay=50  evict=0   runs=900  mismatches=0
E3  RESULT form=bare    mode=eager delay=100 evict=0   runs=900  mismatches=0
E3  RESULT form=bare    mode=eager delay=200 evict=0   runs=900  mismatches=0
E4  RESULT form=fence   mode=eager delay=20  evict=0   runs=900  mismatches=0
E4  RESULT form=fence   mode=eager delay=100 evict=0   runs=900  mismatches=0
E5  RESULT form=bare    mode=graph delay=0   evict=0   runs=900  mismatches=0
E6  RESULT form=bare    mode=mix   delay=0   evict=0   runs=900  mismatches=0
E7  RESULT form=bare    mode=eager delay=0   evict=256 runs=1800 mismatches=0   (concurrent 256 MiB L2-eviction stream, 237–248 W)
E7  RESULT form=fence   mode=eager delay=0   evict=256 runs=450  mismatches=0
E8  RESULT form=nowait  mode=eager delay=0   evict=0   runs=450  mismatches=330   <- detection canary
E8  RESULT form=waitctl mode=eager delay=0   evict=0   runs=450  mismatches=0
E9  RESULT form=bare    mode=eager delay=100 evict=256 runs=900  mismatches=0
E10 RESULT form=bare    mode=eager delay=0   evict=0   runs=900  mismatches=0   (CUDA_LAUNCH_BLOCKING=1)
E11 RESULT form=fence   mode=eager delay=0   evict=0   runs=450  mismatches=0   (CUDA_LAUNCH_BLOCKING=1)
E13 RESULT form=bare    mode=eager delay=500 evict=0   runs=900  mismatches=0
E14 RESULT form=bare    mode=eager delay=0   evict=256 runs=120  mismatches=0   (tiny producer only, spins 0/250/1000/4000)
E14b RESULT form=bare   mode=eager delay=100 evict=0   runs=120  mismatches=0   (tiny producer only, spins 0/250/1000/4000)
```

Hot arms (after the 300 s 1 GiB/stream heat soak; GPU 37–40 °C post-soak, clocks pinned
2550–2557 MHz — see the deviation note):
```
HOT RESULT form=bare    mode=eager delay=20  evict=0   runs=900  mismatches=0
HOT RESULT form=bare    mode=eager delay=100 evict=0   runs=900  mismatches=0
HOT RESULT form=bare    mode=eager delay=500 evict=0   runs=900  mismatches=0
HOT RESULT form=bare    mode=eager delay=0   evict=0   runs=900  mismatches=0   (CUDA_LAUNCH_BLOCKING=1)
HOT RESULT form=bare    mode=eager delay=0   evict=256 runs=1800 mismatches=0
HOT RESULT form=fence   mode=eager delay=100 evict=0   runs=900  mismatches=0
HOT RESULT form=nowait  mode=eager delay=0   evict=0   runs=450  mismatches=332  <- detection canary fires hot
```

## Totals

| form | runs | bitwise mismatches |
|---|---|---|
| **bare (shipped, Fence=false)** | **21,165** | **0** |
| fence (Fence=true control) | 4,725 | 0 |
| waitctl reader control | 675 | 0 |
| nowait reader (positive control) | 1,125 | **824 (73.2 %)** |

The brief's bar is 10k+ perturbed bare runs with a single stale read = confirmed:
**21,165 bare runs, 0 stale reads; the no-wait canary proves the same harness at the same
timing detects this race class at a 73 % incidence.**

## Perturbation coverage

- Producer spin sweep 0…24000 cycles across three shapes: 1×256, 256×64 (the real fan-out
  shape), and a 1×32 tiny producer (the October D2→D3a race's shape).
- Host-side consumer-launch delay 0/5/10/20/50/100/200/500 µs — the consumer dispatched after
  the producer completed, the completed-producer fast path, forced in 9,900+ bare runs.
- CUDA_LAUNCH_BLOCKING=1 arms — every launch completes before the next is issued; the pure
  fast path in every one of 1,800 bare runs.
- Concurrent second-stream 256 MiB L2-eviction stream (the moe-inmodel-anomaly cadence) in
  4,470 bare runs, including combined delay+eviction.
- Graph capture / eager / alternating mix launch modes (the shipped edge runs in graphs).
- Cold (29 °C) through heat-soaked (40 °C) GPU states.

## Deviations from the brief's method (recorded)

1. **Clock locking unavailable**: `nvidia-smi -lgc` is permission-denied for this user (no
   root). The throttle variation was implemented as cold/hot arms + a 300 s 1 GiB/stream
   heat soak + concurrent-load arms (236–256 W), with per-arm clock sampling
   (`cycle5fv-clock-samples.txt`). Observed DVFS envelope on this box: 2550–2557 MHz at
   29–40 °C — the 5090 does not meaningfully throttle in this envelope, so the producer/
   consumer timing skew was instead swept directly by the spin and delay dimensions, which
   dominate the skew any throttle change would produce.
2. The harness producer writes **all three** producer-owned arrays (partials, normalized,
   staged) rather than partials only — a superset of the real edge's race surface
   (cycle2d's producer wrote partials only).
