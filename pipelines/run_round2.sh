#!/usr/bin/env bash
# pipelines/run_round2.sh: follow-up round 2 end to end. Results in results/final/followup2/<id>/.
#
#   bash pipelines/run_round2.sh                  # full: 4 midsem agents + scripted controller, reset seeds 1000-1049 (50 episodes)
#   bash pipelines/run_round2.sh --quick          # pipeline check: 1 agent, safety seed 0, 2 episodes, *_quick files
#   bash pipelines/run_round2.sh --jobs 4         # max parallel processes (default 4: more exhausts the Windows paging file)
#   bash pipelines/run_round2.sh --stages P1,P2   # subset of stages: P1 (S2 + noise floor), P2 (R4 offline + C2m/C3m),
#                                       #   P3 (scripted controller), P4 (CEM fallback), SUM (summary/tables/figures)
#   bash pipelines/run_round2.sh --force          # rerun configs whose result files exist
# Restartable: every job skips itself if its result file exists; shield runs also resume from <file>.partial
# (episodes are seeded per (safety seed, reset seed), so a resumed run equals an uninterrupted one).
# Logs: results/logs/round2[_quick]/<job>.log.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/Scripts/python.exe}"; [ -x "$PY" ] || PY=.venv/bin/python
QUICK=""; JOBS=4; FORCE=""; STAGES="P1,P2,P3,P4,SUM"
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK="--quick" ;;
    --jobs) JOBS="$2"; shift ;;
    --force) FORCE="--force" ;;
    --stages) STAGES="$2"; shift ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac; shift
done
Q=""; [ -n "$QUICK" ] && Q="_quick"
LOG=results/logs/round2$Q; mkdir -p "$LOG"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
has() { [[ ",$STAGES," == *",$1,"* ]]; }

MIN_FREE_MB=${MIN_FREE_MB:-2500}   # each simulator process peaks at ~1.9 GB commit (torch ~0.6 GB + MuJoCo textures ~1 GB)
free_mb() {  # free commit (virtual) memory in MB; a large number if it cannot be read
  powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1024)" 2>/dev/null | tr -d '\r' || echo 999999
}
run_pool() {  # run_pool <stage-name> <file with one "jobname|command" per line>
  local stage="$1" file="$2"
  echo "=== $(date +%H:%M:%S) stage $stage: $(wc -l < "$file") jobs, up to $JOBS in parallel (start only if >= ${MIN_FREE_MB} MB commit free)"
  while IFS='|' read -r name cmd; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done
    # memory guard: with other applications holding host memory, start a job only when its peak fits (1 job always may run)
    while [ "$(jobs -rp | wc -l)" -ge 1 ] && [ "$(free_mb)" -lt "$MIN_FREE_MB" ]; do sleep 30; done
    ( if bash -c "$cmd" > "$LOG/$name.log" 2>&1; then echo "   ok    $(date +%H:%M:%S) $name";
      elif sleep 60 && bash -c "$cmd" >> "$LOG/$name.log" 2>&1; then echo "   ok    $(date +%H:%M:%S) $name (after 1 retry)";
      else echo "   FAIL  $(date +%H:%M:%S) $name (see $LOG/$name.log)"; fi ) &
    sleep 25  # stagger start-up so the memory guard sees each process at its peak (env creation)
  done < "$file"
  wait
}

AGENTS="mb_kappa0_seed0 mb_kappa0_seed1 mb_kappa1_seed0 mb_kappa1_seed1"; SSEEDS="0 1 2"; JSEEDS="0 1 2 3 4"; NEP=50
RSEEDS="0 1 2 3 4"
if [ -n "$QUICK" ]; then AGENTS="mb_kappa0_seed0"; SSEEDS="0"; JSEEDS="0 1"; NEP=2; RSEEDS="0"; fi
SH="$PY scripts/shield_eval.py --episodes $NEP --reset_seed 1000 $QUICK $FORCE"
ag() { [ "$1" = scripted ] && echo scripted || echo checkpoints/$1.pt; }
T0=$(date +%s)
echo "=== pipelines/run_round2.sh ${QUICK:-full} | stages $STAGES | jobs $JOBS | episodes $NEP"

# ---- P1: S2_noise (C0 + 1e-6 jitter) and S2_stats (C0, C0s, C1, C3, C4) ----
if has P1; then
F=$(mktemp)
for a in $AGENTS; do for s in $SSEEDS; do for c in C1 C3 C4; do
  echo "S2_${a}_${c}_s$s$Q|$SH --exp_id S2_stats --agent $(ag $a) --cond $c --safety_seed $s" >> "$F"; done; done
  echo "S2_${a}_C0s$Q|$SH --exp_id S2_stats --agent $(ag $a) --cond C0s --safety_seed 0" >> "$F"
done
for a in $AGENTS; do
  echo "S2_${a}_C0$Q|$SH --exp_id S2_stats --agent $(ag $a) --cond C0" >> "$F"
  for j in $JSEEDS; do echo "S2noise_${a}_j$j$Q|$SH --exp_id S2_noise --agent $(ag $a) --cond C0 --action_jitter 1e-6 --jitter_seed $j" >> "$F"; done
done
run_pool P1 "$F"; rm -f "$F"
fi

# ---- P2: R4 offline (unit test first) + C2m / C3m closed loop ----
if has P2; then
$PY scripts/test_mondrian_mono.py > "$LOG/R4_unit_test.log" 2>&1 && echo "   ok    R4 unit test" || { echo "   FAIL  R4 unit test: no R4 runs"; exit 1; }
F=$(mktemp)
for a in $AGENTS; do for s in $SSEEDS; do for c in C2m C3m; do
  echo "R4_${a}_${c}_s$s$Q|$SH --exp_id R4_mondrian_mono --agent $(ag $a) --cond $c --safety_seed $s" >> "$F"; done; done; done
for s in $RSEEDS; do for m in D_aux PE_aux; do
  echo "R4off_${m}_s$s$Q|$PY scripts/partC_conformal.py --seed $s --model $m --exp_id R4_mondrian_mono --methods plain,mondrian,mondrian_mono --scorers head,lidar --out_path results/final/followup2/R4_mondrian_mono/partC_${m}_seed${s}_H15$Q.json $QUICK $FORCE" >> "$F"
done; done
run_pool P2 "$F"; rm -f "$F"
fi

# ---- P3: scripted controller (gains frozen in scripts/scripted_controller.py) ----
if has P3; then
F=$(mktemp)
for s in $SSEEDS; do for c in C1 C2m C3 C4; do
  echo "S3_scripted_${c}_s$s$Q|$SH --exp_id S3_controller --agent scripted --cond $c --safety_seed $s" >> "$F"; done; done
echo "S3_scripted_C0s$Q|$SH --exp_id S3_controller --agent scripted --cond C0s --safety_seed 0" >> "$F"
echo "S3_scripted_C0$Q|$SH --exp_id S3_controller --agent scripted --cond C0" >> "$F"
run_pool P3 "$F"; rm -f "$F"
fi

# ---- P4: CEM fallback (iterations from the pre-run timing; C2m + cem only if R4 showed C2m <= C1 in mean cost) ----
if has P4; then
$PY scripts/shield_eval.py --timing_cem --agent checkpoints/mb_kappa1_seed1.pt $QUICK > "$LOG/S4_timing.log" 2>&1
IT=$($PY -c "import json; print(json.load(open('results/final/followup2/S4_cem/timing_cem$Q.json'))['decision_iters'])")
C2M=$($PY scripts/summarize_followup2.py --decide_c2m_cem $QUICK 2>/dev/null | tail -1)
echo "   CEM iterations: $IT | C2m + cem: $C2M"
F=$(mktemp)
CONDS4="C1 C3"; [ "$C2M" = yes ] && CONDS4="C1 C3 C2m"
for a in $AGENTS scripted; do for s in $SSEEDS; do for c in $CONDS4; do
  echo "S4_${a}_${c}_s$s$Q|$SH --exp_id S4_cem --agent $(ag $a) --cond $c --safety_seed $s --fallback cem --cem_iters $IT" >> "$F"
done; done; done
run_pool P4 "$F"; rm -f "$F"
fi

# ---- SUM: summary, tables, figures from logged files only ----
if has SUM; then
$PY scripts/summarize_followup2.py $QUICK > "$LOG/summarize_followup2.log" 2>&1 && echo "   ok    summarize_followup2" || echo "   FAIL  summarize_followup2"
fi
N_FAIL=$(grep -l "Traceback" "$LOG"/*.log 2>/dev/null | wc -l)
echo "=== done in $(( $(date +%s) - T0 ))s | logs with tracebacks: $N_FAIL"
