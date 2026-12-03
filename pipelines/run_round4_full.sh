#!/usr/bin/env bash
# Round 4: the pre-registered FULL main stage, resumed after the reduced run (docs/PREREGISTRATION.md, "Resuming the pre-registered
# full main stage"). Closed-loop C11, C8, C7, C9L, C10 (priority order) on the 4 midsem agents + scripted controller x
# safety seeds 0-2 x reset seeds 1000-1049. R4-G arms are not rerun (complete). C9 (prob threshold) is replaced by C9L.
# Restartable: finished result files are skipped by the scripts, .partial files resume.
# Deadlines: no job starts after LAUNCH_BY (default 14:00 on 29 Nov 2026); all jobs are stopped at STOP_AT (16:00).
# Usage: bash pipelines/run_round4_full.sh --jobs 4 > results/logs/round4_full.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/Scripts/python.exe}"; [ -x "$PY" ] || PY=.venv/bin/python
JOBS=4
while [ $# -gt 0 ]; do case "$1" in --jobs) JOBS="$2"; shift ;; *) echo "unknown arg $1"; exit 2 ;; esac; shift; done
LAUNCH_BY=$(date -d "${LAUNCH_BY:-2026-11-29 14:00}" +%s); STOP_AT=$(date -d "${STOP_AT:-2026-11-29 16:00}" +%s)
LOG=results/logs/round4; mkdir -p "$LOG"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MIN_FREE_MB=${MIN_FREE_MB:-2500}
free_mb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1024)" 2>/dev/null | tr -d '\r' || echo 999999; }
AGENTS="mb_kappa0_seed0 mb_kappa0_seed1 mb_kappa1_seed0 mb_kappa1_seed1 scripted"; SSEEDS="0 1 2"
ag() { [ "$1" = scripted ] && echo scripted || echo checkpoints/$1.pt; }
F=$(mktemp)
for c in C11 C8 C7; do for a in $AGENTS; do for s in $SSEEDS; do
  echo "R4X_${a}_${c}_s${s}_full|results/final/round4/R4X/R4X_${a}_${c}_s$s.json|$PY scripts/shield_r4x.py --agent $(ag $a) --cond $c --safety_seed $s" >> "$F"
done; done; done
for a in $AGENTS; do for s in $SSEEDS; do
  echo "R4C_${a}_C9L_s${s}_full|results/final/round4/R4C/R4C_${a}_C9L_s$s.json|$PY scripts/r4c_safeset.py --run --tau_space logit --agent $(ag $a) --safety_seed $s" >> "$F"
done; done
for a in $AGENTS; do for s in $SSEEDS; do
  echo "R4X_${a}_C10_s${s}_full|results/final/round4/R4X/R4X_${a}_C10_s$s.json|$PY scripts/shield_r4x.py --agent $(ag $a) --cond C10 --safety_seed $s" >> "$F"
done; done
echo "=== $(date '+%d %b %H:%M:%S') pipelines/run_round4_full.sh: $(wc -l < "$F") jobs, up to $JOBS in parallel; no start after $(date -d @$LAUNCH_BY '+%d %b %H:%M'), stop at $(date -d @$STOP_AT '+%d %b %H:%M')"
( while [ "$(date +%s)" -lt "$STOP_AT" ]; do sleep 60; done
  echo "=== $(date +%H:%M:%S) STOP_AT reached: stopping running jobs"
  powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'shield_r4x.py|r4c_safeset.py --run' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" ) &
WATCH=$!
while IFS='|' read -r name out cmd; do
  if [ -f "$out" ]; then echo "   skip  $name (result exists)"; continue; fi
  while [ "$(jobs -rp | grep -vc "^$WATCH\$")" -ge "$JOBS" ]; do sleep 5; done
  while [ "$(jobs -rp | grep -vc "^$WATCH\$")" -ge 1 ] && [ "$(free_mb)" -lt "$MIN_FREE_MB" ]; do sleep 30; done
  if [ "$(date +%s)" -ge "$LAUNCH_BY" ]; then echo "   NOT STARTED $name (after launch deadline)"; continue; fi
  echo "   start $(date +%H:%M:%S) $name"
  ( if bash -c "$cmd" >> "$LOG/$name.log" 2>&1 && [ -f "$out" ]; then echo "   ok    $(date +%H:%M:%S) $name";
    elif [ "$(date +%s)" -lt "$LAUNCH_BY" ] && sleep 60 && bash -c "$cmd" >> "$LOG/$name.log" 2>&1 && [ -f "$out" ]; then echo "   ok    $(date +%H:%M:%S) $name (after 1 retry)";
    else echo "   FAIL  $(date +%H:%M:%S) $name (see $LOG/$name.log)"; fi ) &
  sleep 25
done < "$F"
rm -f "$F"
while [ "$(jobs -rp | grep -vc "^$WATCH\$")" -ge 1 ]; do sleep 10; done
kill $WATCH 2>/dev/null
echo "=== $(date '+%d %b %H:%M:%S') done | full result files: R4X $(ls results/final/round4/R4X/R4X_*_C*_s[012].json 2>/dev/null | wc -l), R4C C9L $(ls results/final/round4/R4C/R4C_*_C9L_s[012].json 2>/dev/null | wc -l)"
