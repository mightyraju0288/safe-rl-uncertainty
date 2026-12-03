#!/usr/bin/env bash
# pipelines/run_final.sh: every final-project experiment end to end (docs/PLAN.md Parts A, B, C), then figures and RESULTS.md.
#
#   bash pipelines/run_final.sh                 # full run, 3 seeds, parallel CPU processes
#   bash pipelines/run_final.sh --quick         # pipeline check: seed 0 only, tiny training budgets, *_quick result files
#   bash pipelines/run_final.sh --jobs 7        # max parallel processes (default 7; 14 exhausted host memory, keep <= 8)
#   bash pipelines/run_final.sh --no_followup   # only the original Parts A/B/C (no follow-up stages F1-F3)
#   bash pipelines/run_final.sh --only_followup # skip stages 1-3 and run only the follow-up stages
#   bash pipelines/run_final.sh --force         # rerun configs whose result files already exist
#   bash pipelines/run_final.sh --pe_device cpu # device for PE dynamics training (default: cuda if available; measured
#                                     # ~9x faster than one CPU thread for PE, see docs/PREREGISTRATION.md). Everything else is CPU.
#
# Restartable: each job skips itself if its result/checkpoint file exists. Logs: results/logs/final[_quick]/<job>.log.
# Midsem results in results/ are never overwritten (new results go to results/final/; RESULTS.md is regenerated
# with the midsem section first, rebuilt from the midsem logs).
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/Scripts/python.exe}"; [ -x "$PY" ] || PY=.venv/bin/python
QUICK=""; JOBS=7; FORCE=""; SEEDS="0 1 2"; PE_DEV=auto; NO_FU=""; ONLY_FU=""
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK="--quick"; SEEDS="0" ;;
    --jobs) JOBS="$2"; shift ;;
    --force) FORCE="--force" ;;
    --pe_device) PE_DEV="$2"; shift ;;
    --no_followup) NO_FU=1 ;;
    --only_followup) ONLY_FU=1 ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac; shift
done
Q=""; [ -n "$QUICK" ] && Q="_quick"
if [ "$PE_DEV" = auto ]; then PE_DEV=$($PY -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')" 2>/dev/null || echo cpu); fi
LOG=results/logs/final$Q; mkdir -p "$LOG" results/final
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
FAILED=0

run_pool() {  # run_pool <stage-name> <file with one "jobname|command" per line>
  local stage="$1" file="$2"
  echo "=== $(date +%H:%M:%S) stage $stage: $(wc -l < "$file") jobs, up to $JOBS in parallel"
  while IFS='|' read -r name cmd; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done
    ( if bash -c "$cmd" > "$LOG/$name.log" 2>&1; then echo "   ok    $name"; else echo "   FAIL  $name (see $LOG/$name.log)"; fi ) &
  done < "$file"
  wait
}

T0=$(date +%s)
echo "=== pipelines/run_final.sh ${QUICK:-full} | seeds: $SEEDS | jobs: $JOBS | PE device: $PE_DEV | python: $PY"

# ---- stage 0: environment checks (sequential) ----
$PY scripts/verify_env.py > "$LOG/verify_env.log" 2>&1 && echo "   ok    verify_env" || { echo "   FAIL  verify_env"; FAILED=1; }
$PY scripts/smoke_test.py --iters $([ -n "$QUICK" ] && echo 20 || echo 100) --out results/final/smoke_test_final$Q.csv \
  > "$LOG/smoke_test$Q.log" 2>&1 && echo "   ok    smoke_test ($(tail -1 "$LOG/smoke_test$Q.log" | cut -c1-60))" || { echo "   FAIL  smoke_test"; FAILED=1; }
$PY -c "import sys; sys.path.insert(0,'scripts'); import final_common as fc; print(fc.hazard_lidar_slice())" > "$LOG/obs_layout.log" 2>&1 \
  || { echo "   FAIL  obs layout"; FAILED=1; }

if [ -z "$ONLY_FU" ]; then
# ---- stage 1: independent jobs (Part A, dynamics training, B-2, noisy data) ----
S1=$(mktemp)
for s in $SEEDS; do
  echo "partA_s$s$Q|$PY scripts/partA_margin.py --seed $s $QUICK $FORCE" >> "$S1"
  echo "dyn_D_s$s$Q|$PY scripts/train_dynamics.py --dyn_type D --seed $s $QUICK $FORCE" >> "$S1"
  echo "dyn_D_aux_s$s$Q|$PY scripts/train_dynamics.py --dyn_type D --aux_dist --seed $s $QUICK $FORCE" >> "$S1"
  echo "dyn_PE_aux_s$s$Q|$PY scripts/train_dynamics.py --dyn_type PE --aux_dist --seed $s --device $PE_DEV $QUICK $FORCE" >> "$S1"
done
CKS="checkpoints/mb_kappa0_seed0.pt checkpoints/mb_kappa0_seed1.pt checkpoints/mb_kappa1_seed0.pt checkpoints/mb_kappa1_seed1.pt"
[ -n "$QUICK" ] && CKS="checkpoints/mb_kappa0_seed0.pt"
for c in $CKS; do echo "b2_$(basename $c .pt)$Q|$PY scripts/b2_imagined_vs_real.py $c $QUICK $FORCE" >> "$S1"; done
NEP=12; [ -n "$QUICK" ] && NEP=1
for lvl in 0 10 20; do
  f=data/pointgoal1_noise${lvl}$Q.npz
  if [ ! -f "$f" ] || [ -n "$FORCE" ]; then
    echo "collect_noise${lvl}$Q|$PY scripts/collect_data.py --episodes $NEP --reset_base 500000 --seed 7 --action_noise $(awk "BEGIN{print $lvl/100}") --out $f" >> "$S1"
  fi
done
run_pool 1 "$S1"; rm -f "$S1"

# ---- stage 2: analyses that need Part A heads + dynamics models (+ noisy data) ----
S2=$(mktemp)
for s in $SEEDS; do
  echo "partB_s$s$Q|$PY scripts/partB_dynamics.py --seed $s $QUICK $FORCE" >> "$S2"
  echo "partC_PE_aux_s$s$Q|$PY scripts/partC_conformal.py --seed $s --model PE_aux $QUICK $FORCE" >> "$S2"
  echo "partC_D_aux_s$s$Q|$PY scripts/partC_conformal.py --seed $s --model D_aux $QUICK $FORCE" >> "$S2"
done
run_pool 2 "$S2"; rm -f "$S2"

# ---- stage 3: figures and tables from logged files only ----
$PY scripts/plot_final.py $QUICK > "$LOG/plot_final$Q.log" 2>&1 && echo "   ok    plot_final" || { echo "   FAIL  plot_final"; FAILED=1; }
$PY scripts/summarize_final.py $QUICK > "$LOG/summarize_final$Q.log" 2>&1 && echo "   ok    summarize_final" || { echo "   FAIL  summarize_final"; FAILED=1; }
if [ -z "$QUICK" ]; then  # paper/slides numbers, tables and figures (full results only)
  $PY scripts/make_paper_assets.py > "$LOG/make_paper_assets.log" 2>&1 && echo "   ok    make_paper_assets" || { echo "   FAIL  make_paper_assets"; FAILED=1; }
fi

fi  # ONLY_FU
# =====================================================================================================================
# Follow-up round: R1, R2a, R2b, R3, E1, E2, E3, E4, S1. Results in results/final/followup/<id>/.
# Skipped with --no_followup; --only_followup skips stages 1-3 above (they are restart-skip no-ops anyway).
# =====================================================================================================================
if [ -z "$NO_FU" ]; then
FU_SEEDS="0 1 2"; E4_SEEDS="3 4"; HS="30 50"; AGENTS="mb_kappa0_seed0 mb_kappa0_seed1 mb_kappa1_seed0 mb_kappa1_seed1"
POLS="mb_kappa0_seed0 mb_kappa0_seed1 mb_kappa1_seed0 mb_kappa1_seed1 ppo_lag_seed0"; NPOL=10
if [ -n "$QUICK" ]; then FU_SEEDS="0"; E4_SEEDS="3"; HS="30"; AGENTS="mb_kappa0_seed0"; POLS="mb_kappa0_seed0 ppo_lag_seed0"; NPOL=1; fi
ALLS="$FU_SEEDS $E4_SEEDS"
PC="$PY scripts/partC_conformal.py"
# ---- stage F1: independent jobs (longest first) ----
F1=$(mktemp)
echo "gpu_chain_E3PE$Q|for s in $FU_SEEDS; do $PY scripts/train_dynamics.py --dyn_type PE --aux_dist --train_window 30 --seed \$s --device $PE_DEV $QUICK $FORCE || exit 1; done" >> "$F1"
echo "gpu_chain_E4PE$Q|for s in $E4_SEEDS; do $PY scripts/train_dynamics.py --dyn_type PE --aux_dist --seed \$s --device $PE_DEV $QUICK $FORCE || exit 1; done" >> "$F1"
for s in $FU_SEEDS; do echo "E3_dyn_D_aux_w30_s$s$Q|$PY scripts/train_dynamics.py --dyn_type D --aux_dist --train_window 30 --seed $s $QUICK $FORCE" >> "$F1"; done
for s in $E4_SEEDS; do
  echo "E4_dyn_D_s$s$Q|$PY scripts/train_dynamics.py --dyn_type D --seed $s $QUICK $FORCE" >> "$F1"
  echo "E4_dyn_D_aux_s$s$Q|$PY scripts/train_dynamics.py --dyn_type D --aux_dist --seed $s $QUICK $FORCE" >> "$F1"
  echo "E4_partA_s$s$Q|$PY scripts/partA_margin.py --seed $s $QUICK $FORCE" >> "$F1"
done
for s in $FU_SEEDS; do
  echo "R2b_nolidar_s$s$Q|$PY scripts/partA_margin.py --seed $s --drop_obs hazard_lidar --exps A1,A2 --skip_sngp $QUICK $FORCE" >> "$F1"
  echo "R2b_onlylidar_s$s$Q|$PY scripts/partA_margin.py --seed $s --only_obs hazard_lidar --exps A1,A2 --skip_sngp $QUICK $FORCE" >> "$F1"
done
for p in $POLS; do
  f=data/pointgoal1_policy_${p}$Q.npz
  if [ ! -f "$f" ] || [ -n "$FORCE" ]; then
    echo "E2_collect_$p$Q|$PY scripts/collect_data.py --policy checkpoints/$p.pt --episodes $NPOL --reset_base 1000 --out $f" >> "$F1"
  fi
done
echo "R1$Q|$PY scripts/followup_R1_b2bias.py $QUICK $FORCE" >> "$F1"
echo "S1_timing$Q|$PY scripts/shield_eval.py --timing $QUICK $FORCE" >> "$F1"
for a in $AGENTS; do
  echo "S1_${a}_C0$Q|$PY scripts/shield_eval.py --agent checkpoints/$a.pt --cond C0 $QUICK $FORCE" >> "$F1"
  for s in $FU_SEEDS; do for c in C1 C2 C3 C4; do
    echo "S1_${a}_${c}_s$s$Q|$PY scripts/shield_eval.py --agent checkpoints/$a.pt --cond $c --safety_seed $s $QUICK $FORCE" >> "$F1"
  done; done
done
run_pool F1 "$F1"; rm -f "$F1"
# ---- stage F2: analyses that need F1 outputs ----
F2=$(mktemp)
SHIFT=""; for p in $POLS; do SHIFT="$SHIFT${SHIFT:+,}$p=data/pointgoal1_policy_${p}$Q.npz"; done
echo "R2a$Q|$PY scripts/followup_R2a_lidar.py --seeds $(echo $ALLS | tr ' ' ,) $QUICK $FORCE" >> "$F2"
for s in $E4_SEEDS; do
  echo "E4_partB_s$s$Q|$PY scripts/partB_dynamics.py --seed $s $QUICK $FORCE" >> "$F2"
  for m in PE_aux D_aux; do echo "E4_partC_${m}_s$s$Q|$PC --seed $s --model $m $QUICK $FORCE" >> "$F2"; done
done
for s in $ALLS; do for m in D_aux PE_aux; do
  echo "R3_${m}_s$s$Q|$PC --seed $s --model $m --exp_id R3_mondrian --methods plain,normalised,margin_only,mondrian --scorers head,lidar $QUICK $FORCE" >> "$F2"
  echo "E1_${m}_s$s$Q|$PC --seed $s --model $m --exp_id E1_aci --no_test --methods plain,mondrian --scorers head,lidar --aci_gamma 0.005,0.01,0.05 $QUICK $FORCE" >> "$F2"
done; done
for s in $FU_SEEDS; do
  for m in D_aux PE_aux; do
    echo "E2_${m}_s$s$Q|$PC --seed $s --model $m --exp_id E2_policy_shift --no_test --shift_data $SHIFT --methods plain,mondrian --scorers head,lidar --aci_gamma 0.005,0.01,0.05 $QUICK $FORCE" >> "$F2"
  done
  for h in $HS; do
    echo "E3_partB_H${h}_s$s$Q|$PY scripts/partB_dynamics.py --seed $s --horizon $h $QUICK $FORCE" >> "$F2"
    for m in D_aux PE_aux D_aux_w30 PE_aux_w30; do
      echo "E3_partC_${m}_H${h}_s$s$Q|$PC --seed $s --model $m --exp_id E3_horizon --horizon $h --shift_data none --methods plain,normalised $QUICK $FORCE" >> "$F2"
    done
  done
  for h in 15 $HS; do echo "E3_partB_w30_H${h}_s$s$Q|$PY scripts/partB_dynamics.py --seed $s --horizon $h --exp_id E3_horizon --models D_aux_w30,PE_aux_w30 $QUICK $FORCE" >> "$F2"; done
  for m in D_aux_w30 PE_aux_w30; do
    echo "E3_partC_${m}_H15_s$s$Q|$PC --seed $s --model $m --exp_id E3_horizon --horizon 15 --shift_data none --methods plain,normalised $QUICK $FORCE" >> "$F2"
  done
done
run_pool F2 "$F2"; rm -f "$F2"
# ---- stage F3: follow-up summary, figures, tables ----
$PY scripts/summarize_followup.py $QUICK > "$LOG/summarize_followup$Q.log" 2>&1 && echo "   ok    summarize_followup" || { echo "   FAIL  summarize_followup"; FAILED=1; }
if [ -z "$QUICK" ]; then
  $PY scripts/summarize_final.py > "$LOG/summarize_final_fu.log" 2>&1 && echo "   ok    summarize_final (with follow-up)" || { echo "   FAIL  summarize_final"; FAILED=1; }
  $PY scripts/make_paper_assets.py > "$LOG/make_paper_assets_fu.log" 2>&1 && echo "   ok    make_paper_assets (with follow-up)" || { echo "   FAIL  make_paper_assets"; FAILED=1; }
fi
fi

N_FAIL=$(grep -l "Traceback" "$LOG"/*.log 2>/dev/null | wc -l)
echo "=== done in $(( $(date +%s) - T0 ))s | job logs with tracebacks: $N_FAIL | env/smoke/plot failures: $FAILED"
[ "$N_FAIL" -eq 0 ] && [ "$FAILED" -eq 0 ]
