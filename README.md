# Predict the Margin, Not the Label
### Calibrated safety margins for imagined rollouts in model-based safe RL

**Authors:** Aditya Bhardwaj & Rajat Garg
**Course:** CS F317 Reinforcement Learning, BITS Pilani · **Instructor-in-charge:** Dr. Prashant Trivedi

📄 **Paper:** [`paper/main.pdf`](paper/main.pdf) · 🖥️ **Slides:** [`slides/slides.pdf`](slides/slides.pdf)

---

## Overview

Model-based safe RL agents (such as SafeDreamer) decide whether a plan is safe by predicting cost *inside a learned world
model's imagination*. We study when those predictions can be trusted, on Safety-Gymnasium `SafetyPointGoal1`, with
layout-held-out evaluation and 5 seeds.

Our starting point was a SafeDreamer-style agent with a 5-head bootstrapped ensemble on the binary cost, planning with the
pessimistic cost μ_c + κ·σ_c. On hazards never touched in training, this ranked contacts *below chance*. That led to four
findings:

1. **Predict a margin, not a label.** A signed-distance-to-hazard head trained with **zero** contacts ranks unseen contacts at
   AUROC **0.936 ± 0.019**, against 0.261 for binary labels on the same data and 0.790 for a binary head that saw ~1,000
   contacts.
2. **Dynamics uncertainty did not help here.** Imagined dynamics error grows with the horizon but stays below the margin head's
   own error; a probabilistic dynamics ensemble neither reduces it nor gives a better error signal.
3. **Conformal bounds hold on average, not at contact.** A split-conformal lower bound on the future margin keeps per-step
   coverage on unseen layouts (0.9965 vs a 0.9933 target) but under-covers contact states (0.957); Mondrian calibration by
   predicted margin raises this to 0.978 with a narrower bound. Action noise and policy shift still erode it.
4. **Shields fail at recovery.** Used as a closed-loop shield (paired against a matched baseline over 50 episodes per agent),
   the bound did not detectably change real episode cost for trained agents, and 91–100 % of the shields' contacts happen on
   steps with no certified plan. We give a recursively feasible "returnable" certificate built on a measured brake backup and test it.

Every number in the paper and slides is generated from logged results by a script. Nothing is typed by hand, and
`scripts/check_paper.py` enforces this.

## Repository layout

```
├── models/          PyTorch models: world model, ensemble cost / margin heads, dynamics ensemble, actor-critic, Lagrangian
├── scripts/         Data collection, experiments (Parts A–C, follow-ups, Round 4), summaries, plotting, paper assets
├── pipelines/       End-to-end entry points (run_all.sh, run_final.sh, run_round2.sh, run_round4.sh)
├── configs/         Default hyper-parameters
├── data/            Logged Safety-Gymnasium transitions (random, action-noise and trained-policy data)
├── checkpoints/     Trained midsem agents (model-based κ = 0 / 1, PPO-Lagrangian)
├── results/         Raw per-seed JSON/CSV logs and generated summaries (start with results/RESULTS.md)
├── artifacts/       Generated figures
├── paper/           LaTeX source of the paper, generated tables and number macros
├── slides/          LaTeX source of the presentation
└── docs/            Research plan, theory, pre-registrations, verdicts, environment notes
```

| Document | Contents |
|---|---|
| [`docs/PLAN.md`](docs/PLAN.md) | Research plan: claims, theory and experiment designs |
| [`docs/THEORY_NOTE.md`](docs/THEORY_NOTE.md) | Theory behind the conformal bound and the returnable shield |
| [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) | Success criteria written before each round of runs |
| [`docs/VERDICTS.md`](docs/VERDICTS.md) | Per-claim verdicts against those criteria, with numbers |
| [`docs/MIDSEM_EXPERIMENTS.md`](docs/MIDSEM_EXPERIMENTS.md) | Mid-semester experiments (noise floor, ensemble uncertainty) |
| [`docs/ENVIRONMENT_NOTES.md`](docs/ENVIRONMENT_NOTES.md) | Verified facts about the environment, data, lidar and actuators |
| [`results/RESULTS.md`](results/RESULTS.md) | All results, generated from the logs |

## Installation

`pip install safety-gymnasium` does **not** work on Python ≥ 3.11 (pinned packages lack 3.12 wheels and a dataclass default
crashes the import). We patch it instead. Tested on Python 3.12.

**Linux / macOS / WSL2**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch                       # CPU-only: --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
git clone --depth 1 https://github.com/PKU-Alignment/safety-gymnasium.git third_party/safety-gymnasium
python scripts/patch_safety_gymnasium.py third_party/safety-gymnasium   # fixes 48 dataclass fields
pip install --no-deps -e third_party/safety-gymnasium
pip install --no-deps gymnasium==0.28.1 gymnasium-robotics==1.2.2 pettingzoo==1.23.1
python scripts/verify_env.py            # rendering needs MUJOCO_GL=egl (GPU) or osmesa (CPU)
python scripts/smoke_test.py --iters 50 --out results/smoke_check.csv
```

**Windows 11 (Git Bash):** `bash scripts/setup_windows.sh cu124` does all of the above in `.venv` (use `cpu` for the CPU torch
wheel).

**LaTeX (optional, for the paper and slides):** any TeX Live with `pdflatex` and `bibtex`, or on Windows
`winget install --id MiKTeX.MiKTeX -e --scope user --silent`. Build with `bash scripts/build_latex.sh`.

## Reproducing the results

Everything runs on CPU. Each pipeline has a `--quick` mode that checks the whole chain in minutes, and every job skips
results that already exist, so an interrupted run can simply be restarted.

```bash
bash pipelines/run_all.sh                     # mid-semester experiments (~1.5 h on one core)

bash pipelines/run_final.sh --quick --jobs 4  # pipeline check
bash pipelines/run_final.sh --jobs 4          # Parts A–C (seeds 0–4) + follow-up studies and closed-loop shield

bash pipelines/run_round2.sh --jobs 4         # matched baselines, paired statistics, monotone Mondrian, CEM fallback
bash pipelines/run_round4.sh --jobs 4         # returnable shield, recovery, calibrated CMDP slack

bash scripts/build_latex.sh                   # paper/main.pdf and slides/slides.pdf from the generated numbers
python scripts/check_paper.py                 # macros, citations, compile, and no hand-typed numbers
```

Use about 4 parallel jobs per 24 GB of RAM (each simulator process commits ~1.7 GB), and set `OPENBLAS_NUM_THREADS=1`.

### What each stage tests

| Stage | Question | Main script |
|---|---|---|
| A-1…A-4 | Does a distance margin detect hazards never touched in training? | `scripts/partA_margin.py` |
| B-1…B-4 | How does imagined dynamics error grow, and does dynamics uncertainty predict it? | `scripts/partB_dynamics.py` |
| C1 | Does a conformal lower bound on the future margin keep coverage? | `scripts/partC_conformal.py` |
| R1–R3, E1–E4 | Selection bias, lidar baseline, Mondrian / adaptive conformal, policy shift, longer horizons, more seeds | `scripts/followup_*.py`, `scripts/partC_conformal.py` |
| S1–S4 | Does the bound work as a closed-loop shield? | `scripts/shield_eval.py` |
| Round 4 | Returnable shield, recovery critics, learned safe set, selection-aware bounds | `scripts/shield_returnable.py`, `scripts/shield_r4x.py`, `scripts/r4*.py` |

## Scope and limitations

* The world model is a small MLP latent model on 60-D vector observations, not DreamerV3's RSSM on pixels; results are a
  CPU-scale study of the idea, not a SafeDreamer reproduction.
* In this environment the margin can also be computed exactly from the hazard lidar, so the learned head matters most where
  no such sensor exists (for example, pixel observations).
* Safety-Gymnasium budgets are undiscounted per-episode costs; discounted cost values are compared with
  d = (b/T)(1−γ^T)/(1−γ) ≈ b/10 (γ = 0.99, T = 1000).
