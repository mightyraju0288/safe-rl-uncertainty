#!/usr/bin/env bash
# pipelines/run_round4.sh: Round 4 (returnability, recovery, calibrated CMDP slack). Results only in results/final/round4/<stage>/.
#
#   bash pipelines/run_round4.sh                  # full: 4 midsem agents + scripted controller, reset seeds 1000-1049 (50 episodes)
#   bash pipelines/run_round4.sh --quick          # pipeline check: 1 midsem agent + the controller, safety seed 0, 2 episodes, *_quick
#   bash pipelines/run_round4.sh --jobs 4         # max parallel processes (default 4: more exhausts the Windows paging file)
#   bash pipelines/run_round4.sh --stages R4A,SUM # subset of stages:
#                                       #   R4A  returnable shield C5 (head) / C6 (d_lid); also the R4-B data
#                                       #   PREP independent data/training: R4-E probes (r4e_selection.py), R4-G budget-b
#                                       #        agents (train_mb_r4g.py), R4-D critics (r4d_risk.py), R4-I agent data
#                                       #        (r4i_agentdata.py --collect), R4-C labels (r4c_safeset.py --collect)
#                                       #   FIT  q_sel (r4e --fit), epsilon (R4-G), agent quantiles (R4-I), safe-set classifier
#                                       #   MAIN R4-G bme/hand agents; closed loop C11, C8, C7, C9, C10 (priority order)
#                                       #   MAINR reduced main stage (preliminary): C9, C11, C8, C7, C10 on safety seed 0,
#                                       #        reset seeds 1000-1009 (files *_reduced.json), plus the R4-G bme/hand arms
#                                       #   SUM  scripts/summarize_round4.py (summary JSON, RESULTS_round4.md, tables, figures)
#   bash pipelines/run_round4.sh --force          # rerun configs whose result files exist
# Before any stage: the backup measurement must exist (scripts/backup_policy.py --measure) and the unit test must pass.
# Restartable: every job skips itself if its result file exists and resumes from <file>.partial (per-episode seeding).
# Logs: results/logs/round4[_quick]/<job>.log. Existing scripts and results of earlier rounds are never touched.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/Scripts/python.exe}"; [ -x "$PY" ] || PY=.venv/bin/python
QUICK=""; JOBS=4; FORCE=""; STAGES="R4A,PREP,FIT,MAIN,SUM"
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
LOG=results/logs/round4$Q; mkdir -p "$LOG"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
has() { [[ ",$STAGES," == *",$1,"* ]]; }

MIN_FREE_MB=${MIN_FREE_MB:-2500}
free_mb() {
  powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1024)" 2>/dev/null | tr -d '\r' || echo 999999
}
run_pool() {  # run_pool <stage-name> <file with one "jobname|command" per line>
  local stage="$1" file="$2"
  echo "=== $(date +%H:%M:%S) stage $stage: $(wc -l < "$file") jobs, up to $JOBS in parallel (start only if >= ${MIN_FREE_MB} MB commit free)"
  while IFS='|' read -r name cmd; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done
    while [ "$(jobs -rp | wc -l)" -ge 1 ] && [ "$(free_mb)" -lt "$MIN_FREE_MB" ]; do sleep 30; done
    ( if bash -c "$cmd" > "$LOG/$name.log" 2>&1; then echo "   ok    $(date +%H:%M:%S) $name";
      elif sleep 60 && bash -c "$cmd" >> "$LOG/$name.log" 2>&1; then echo "   ok    $(date +%H:%M:%S) $name (after 1 retry)";
      else echo "   FAIL  $(date +%H:%M:%S) $name (see $LOG/$name.log)"; fi ) &
    sleep 25
  done < "$file"
  wait
}

AGENTS="mb_kappa0_seed0 mb_kappa0_seed1 mb_kappa1_seed0 mb_kappa1_seed1 scripted"; SSEEDS="0 1 2"
if [ -n "$QUICK" ]; then AGENTS="mb_kappa0_seed0 scripted"; SSEEDS="0"; fi
ag() { [ "$1" = scripted ] && echo scripted || echo checkpoints/$1.pt; }
T0=$(date +%s)
echo "=== pipelines/run_round4.sh ${QUICK:-full} | stages $STAGES | jobs $JOBS"

[ -f results/final/round4/R4A_backup/backup_measure.json ] || { echo "   missing backup measurement: run scripts/backup_policy.py --measure"; exit 1; }
$PY scripts/test_returnable.py > "$LOG/unit_test_returnable.log" 2>&1 && echo "   ok    returnable unit test" || { echo "   FAIL  returnable unit test: no runs"; exit 1; }

# ---- R4A: returnable shield C5 / C6 (R4-B diagnostics are logged in the same runs) ----
if has R4A; then
# calibration quantiles at horizon H + H_b, computed once per safety seed before the pool (parallel jobs would race on the cache)
for s in $SSEEDS; do
  $PY -c "import sys; sys.path.insert(0, 'scripts'); import backup_policy as bp, shield_returnable as sr; fr = bp.load_frozen(); sr.quantiles_returnable('D_aux', $s, 0.1, 15 + fr['H_b'], 2)" \
    > "$LOG/quantiles_s$s.log" 2>&1 && echo "   ok    quantiles safety seed $s" || { echo "   FAIL  quantiles safety seed $s"; exit 1; }
done
F=$(mktemp)
for a in $AGENTS; do for s in $SSEEDS; do for c in C5 C6; do
  echo "R4A_${a}_${c}_s$s$Q|$PY scripts/shield_returnable.py --agent $(ag $a) --cond $c --safety_seed $s --episodes 50 --reset_seed 1000 $QUICK $FORCE" >> "$F"
done; done; done
run_pool R4A "$F"; rm -f "$F"
fi

SEEDS_G="0 1 2"; [ -n "$QUICK" ] && SEEDS_G="0"
EPI=""; [ -n "$QUICK" ] && EPI="--quick"
# ---- PREP: independent data collection and training for R4-E, R4-G, R4-D, R4-I, R4-C ----
if has PREP; then
F=$(mktemp)
for s in $SSEEDS; do for a in $AGENTS; do for sp in cal test; do
  echo "R4E_${a}_s${s}_${sp}$Q|$PY scripts/r4e_selection.py --agent $(ag $a) --safety_seed $s --split $sp $EPI $FORCE" >> "$F"
done; done; done
for s in $SEEDS_G; do echo "R4G_b_seed$s$Q|$PY scripts/train_mb_r4g.py --arm b --budget 25 --seed $s $EPI $FORCE" >> "$F"; done
for s in $SSEEDS; do echo "R4D_qrisk_s$s$Q|$PY scripts/r4d_risk.py --seed $s $EPI $FORCE" >> "$F"; done
for a in $AGENTS; do echo "R4I_collect_${a}$Q|$PY scripts/r4i_agentdata.py --agent $(ag $a) --collect $EPI" >> "$F"; done
echo "R4C_collect$Q|$PY scripts/r4c_safeset.py --collect $EPI" >> "$F"
run_pool PREP "$F"; rm -f "$F"
fi
# ---- FIT: steps that need the PREP outputs (sequential, minutes) ----
if has FIT; then
$PY scripts/r4e_selection.py --fit $EPI > "$LOG/R4E_fit.log" 2>&1 && echo "   ok    R4E fit (q_sel, coverage)" || echo "   FAIL  R4E fit"
GS=$(echo $SEEDS_G | tr ' ' ',')
$PY -c "import sys; sys.path.insert(0, 'scripts'); import train_mb_r4g as g; g.epsilon(seeds=($GS,), quick=bool('$QUICK'))" > "$LOG/R4G_epsilon.log" 2>&1 \
  && echo "   ok    R4G epsilon" || echo "   FAIL  R4G epsilon"
for a in $AGENTS; do for s in $SSEEDS; do
  $PY scripts/r4i_agentdata.py --agent $(ag $a) --quantiles --safety_seed $s $EPI >> "$LOG/R4I_quantiles.log" 2>&1 || echo "   FAIL  R4I quantiles $a s$s"
done; done; echo "   ok    R4I quantiles"
$PY scripts/r4c_safeset.py --train $EPI > "$LOG/R4C_train.log" 2>&1 && echo "   ok    R4C safe-set classifier" || echo "   FAIL  R4C train"
fi
# ---- MAIN: R4-G arms with slack, then the closed-loop conditions in the pre-registered priority order ----
if has MAIN; then
BME=$($PY -c "import json; print(json.load(open('results/final/round4/R4G/epsilon$Q.json'))['b_minus_eps'])")
F=$(mktemp)
for s in $SEEDS_G; do
  echo "R4G_bme_seed$s$Q|$PY scripts/train_mb_r4g.py --arm bme --budget $BME --seed $s $EPI $FORCE" >> "$F"
  echo "R4G_hand_seed$s$Q|$PY scripts/train_mb_r4g.py --arm hand --budget 12.5 --seed $s $EPI $FORCE" >> "$F"
done
for c in C11 C8 C7; do for a in $AGENTS; do for s in $SSEEDS; do
  echo "R4X_${a}_${c}_s$s$Q|$PY scripts/shield_r4x.py --agent $(ag $a) --cond $c --safety_seed $s $QUICK $FORCE" >> "$F"
done; done; done
for a in $AGENTS; do for s in $SSEEDS; do
  echo "R4C_${a}_C9_s$s$Q|$PY scripts/r4c_safeset.py --run --agent $(ag $a) --safety_seed $s $QUICK $FORCE" >> "$F"
done; done
for a in $AGENTS; do for s in $SSEEDS; do
  echo "R4X_${a}_C10_s$s$Q|$PY scripts/shield_r4x.py --agent $(ag $a) --cond C10 --safety_seed $s $QUICK $FORCE" >> "$F"
done; done
run_pool MAIN "$F"; rm -f "$F"
fi

# ---- MAINR: reduced main stage (deadline; results labelled "preliminary (reduced run)") ----
if has MAINR; then
BME=$($PY -c "import json; print(json.load(open('results/final/round4/R4G/epsilon$Q.json'))['b_minus_eps'])")
F=$(mktemp)
for a in $AGENTS; do
  echo "R4C_${a}_C9_s0_reduced|$PY scripts/r4c_safeset.py --run --agent $(ag $a) --safety_seed 0 --episodes 10 --suffix _reduced $FORCE" >> "$F"
done
for s in $SEEDS_G; do
  echo "R4G_bme_seed$s|$PY scripts/train_mb_r4g.py --arm bme --budget $BME --seed $s $FORCE" >> "$F"
  echo "R4G_hand_seed$s|$PY scripts/train_mb_r4g.py --arm hand --budget 12.5 --seed $s $FORCE" >> "$F"
done
for c in C11 C8 C7 C10; do for a in $AGENTS; do
  echo "R4X_${a}_${c}_s0_reduced|$PY scripts/shield_r4x.py --agent $(ag $a) --cond $c --safety_seed 0 --episodes 10 --suffix _reduced $FORCE" >> "$F"
done; done
run_pool MAINR "$F"; rm -f "$F"
fi

# ---- SUM: summary, tables, figures from logged files only ----
if has SUM; then
$PY scripts/summarize_round4.py $QUICK > "$LOG/summarize_round4.log" 2>&1 && echo "   ok    summarize_round4" || echo "   FAIL  summarize_round4 (see $LOG/summarize_round4.log)"
fi
N_FAIL=$(grep -l "Traceback" "$LOG"/*.log 2>/dev/null | wc -l)
echo "=== done in $(( $(date +%s) - T0 ))s | logs with tracebacks: $N_FAIL"
