#!/bin/bash
# Cycle-5 fence verification — the perturbed 10k+ stress driver.
# Arm matrix: eager/graph/mix × delay sweep × concurrent L2 eviction × LAUNCH_BLOCKING ×
# cold/hot, forms bare/fence/nowait/waitctl. Clock locking needs root on this box, so the
# throttle variation is cold-start + sustained-load + under-load DVFS arms with per-arm
# clock sampling. Every arm compares bitwise per run; the nowait control proves detection.
set -u
export PATH=/opt/cuda/bin:$PATH
EV=/home/barista/qwen4/plan/evidence
OUT=/tmp/c5fv_matrix.txt
MET=/home/barista/qwen4/plan/evidence/cycle5fv-clock-samples.txt
BIN=/tmp/c5fv_stress
: > "$OUT"
: > "$MET"

clock() { nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv,noheader >> "$MET"; echo "$(date -u +%H:%M:%S) $1" >> "$MET"; }
arm() { # arm-label then command
  local label="$1"; shift
  clock "$label START"
  echo "== ARM $label $(date -u +%H:%M:%SZ)" | tee -a "$OUT"
  "$@" >> "$OUT" 2>&1
  local rc=$?
  echo "== ARM $label rc=$rc $(date -u +%H:%M:%SZ)" | tee -a "$OUT"
  clock "$label END"
  return $rc
}

exec 9>/home/barista/qwen4/gpu.lock
flock -w 600 9 || { echo FLOCK_TIMEOUT; exit 4; }
clock GLOBAL-START

# E1 cold baseline (the c2d matrix upgraded to the 3-array publish set + tiny producer)
arm E1-bare-cold-eager    $BIN bare 60 eager 0
arm E2-fence-cold-eager   $BIN fence 20 eager 0
# E3 the fast-path forcing sweep: the consumer dispatched 5..200 us after the producer launch
arm E3-bare-delay5        $BIN bare 20 eager 5
arm E3-bare-delay10       $BIN bare 20 eager 10
arm E3-bare-delay20       $BIN bare 20 eager 20
arm E3-bare-delay50       $BIN bare 20 eager 50
arm E3-bare-delay100      $BIN bare 20 eager 100
arm E3-bare-delay200      $BIN bare 20 eager 200
arm E4-fence-delay20      $BIN fence 20 eager 20
arm E4-fence-delay100     $BIN fence 20 eager 100
# E5/E6 graph and mix (the real edge is graph-captured)
arm E5-bare-graph         $BIN bare 20 graph 0
arm E6-bare-mix           $BIN bare 20 mix 0
# E7 concurrent L2 eviction + thermal load (the anomaly-study cadence), hot GPU by now
arm E7-bare-evict256      env FV_EVICT_MB=256 $BIN bare 40 eager 0
arm E7-fence-evict256     env FV_EVICT_MB=256 $BIN fence 10 eager 0
# E8 detection canaries
arm E8-nowait             $BIN nowait 10 eager 0
arm E8-waitctl            $BIN waitctl 10 eager 0
# E9 combined: delay + evictor (fast path under L2 pressure)
arm E9-bare-delay100-evict env FV_EVICT_MB=256 $BIN bare 20 eager 100
# E10 CUDA_LAUNCH_BLOCKING: every launch completes before the next is issued —
# the producer is completed+flushed before the consumer is even dispatched, every run.
arm E10-bare-blocking     env CUDA_LAUNCH_BLOCKING=1 $BIN bare 20 eager 0
arm E11-fence-blocking    env CUDA_LAUNCH_BLOCKING=1 $BIN fence 10 eager 0
# E13 extreme delay
arm E13-bare-delay500     $BIN bare 20 eager 500
# E14 the October D2 shape (tiny producer) under eviction + delays
arm E14-bare-tiny-matrix  env FV_SHAPES=tiny env FV_SPINS=0,250,1000,4000 env FV_EVICT_MB=256 $BIN bare 30 eager 0
arm E14b-bare-tiny-delay  env FV_SHAPES=tiny env FV_SPINS=0,250,1000,4000 $BIN bare 30 eager 100

clock GLOBAL-END
echo "=== MATRIX DONE ==="
grep -c "^RESULT" "$OUT"
grep "^RESULT" "$OUT"
