# Cost-Only Uncertainty Is Not Enough: Combined Research Plan

Nov 19, 2026 · Aditya Bhardwaj & Rajat Garg

## Title, thesis and claims

Working title: **Cost-Only Uncertainty Is Not Enough: Safety Margins and Dynamics Uncertainty in Learned World Models.**

**Thesis.** Safety predictions made in imagination fail for two separate reasons: *what* the model predicts (a binary contact label carries no warning before contact) and *where* the imagined future goes (dynamics error compounds over the horizon, and uncertainty placed only on the cost head cannot see it). Fixing both, with a continuous safety margin plus uncertainty over the dynamics, and calibrating the combined bound, gives a safety signal that is informative and trustworthy within limits we measure.

**The three claims.**

1. **Axis 1, unseen hazards.** Cost-only uncertainty fails on unseen hazards because binary labels carry no information before contact. A signed-distance margin gives a warning signal even with zero contacts in training.
2. **Axis 2, dynamics.** Cost-only uncertainty is blind to dynamics error, which compounds with horizon. Dynamics uncertainty predicts real safety errors along imagined rollouts better than cost-head disagreement.
3. **Joint, calibrated margin.** A conformal lower bound on the future safety margin, scaled by both uncertainties, keeps its coverage on unseen layouts. We measure where it breaks: far from known data, at long horizons, and under action noise.

**Positioning.** ActSafe and CERL (Krause group) and MUARL improve *how uncertainty is estimated*; CAP penalises cost by model uncertainty. We show that *what is predicted* (label vs margin) and *which component carries uncertainty* (cost vs dynamics) decide whether the signal is useful, and we test the calibration assumption those methods rely on.

## What we know and why midsem failed

The midsem 5-head cost ensemble with pessimistic cost μ + κσ did not flag unseen hazards (AUROC 0.29, below chance), but its disagreement did predict model error (AUROC up to 0.86). All numbers below are logged ground truth on SafetyPointGoal1-v0, 60k transitions, 60 layouts, 2.98% contact rate.

| Experiment | Result | Meaning |
| --- | --- | --- |
| Integration test | Buggy loop 3/300 checks; fixed loop 300/300 | Divergence was an optimiser bug; pipeline sound |
| Single cost head, unseen layouts (3 seeds) | AUROC 0.78 (1.00 on training layouts); max hazard-lidar alone AUROC 1.0 | Poor generalisation; current-state detection is already solved by lidar |
| 2A: hazards never seen (3 seeds) | μ 0.28, μ+σ 0.29–0.30; logit σ 0.66–0.73 | Additive pessimism fails; heads saturate at "safe" |
| 2B: data scarcity (2 seeds) | Detection 0.42 → 0.77 with data; κ changes ≤ 0.003; σ predicts error AUROC 0.80–0.86 | Disagreement is an error signal, not a danger signal |
| Online pilot (30k steps, 2 seeds per κ) | No consistent κ effect on violations | Too small to rank methods |

**Diagnosis, axis 1 (labels).** Trained only on safe states, every binary target is 0. The model learns nothing about where danger is, so its prediction in unseen regions comes from its inductive bias, which says "safe". Five heads share that bias, so they agree while wrong. Novelty is not danger.

**Diagnosis, axis 2 (dynamics).** Only the cost head was replicated. If the imagined state is wrong, every head judges the same wrong state, so cost disagreement cannot see dynamics error, which grows with horizon.

**Diagnosis, problem choice.** Detecting contact *now* is trivial from lidar. The hard and useful problem is predicting the safety margin k steps ahead under a planned action sequence.

## Theoretical setup

The goal is a lower bound on the true future safety margin that holds with probability at least 1 − δ on unseen layouts, built from two error terms we can measure and calibrate.

**Definitions.**

- d(s): true signed distance from the robot to the nearest hazard boundary; positive outside, negative inside. Cost fires when d(s) < 0. (Check the logged definition so the threshold matches exactly when the environment charges cost.)
- d̂: learned margin predictor (5-head ensemble on observations or latents), with disagreement σ\_m.
- f̂: learned dynamics model (probabilistic ensemble), with disagreement σ\_dyn. Rolling f̂ forward from a real state s\_t under a planned action sequence gives imagined states ŝ\_{t+1}, …, ŝ\_{t+H}.

**Problem statement.** For any current state and any planned sequence of H actions, construct L\_1, …, L\_H such that

```latex
\Pr\big( d(s_{t+k}) \ge L_k \ \text{for all } k = 1,\dots,H \big) \ge 1 - \delta
```

on unseen layouts, while keeping L\_k as large (non-conservative) as possible. A plan is accepted as safe if min\_k L\_k ≥ 0.

**Error decomposition.** Add and subtract d̂ applied to the real future state:

```latex
\underbrace{\hat d(\hat s_k) - d(s_k)}_{\text{total error}} = \underbrace{\hat d(\hat s_k) - \hat d(s_k)}_{\text{dynamics part}} + \underbrace{\hat d(s_k) - d(s_k)}_{\text{margin part}}
```

By the triangle inequality, if the total error at step k is at most q\_k, then d(s\_k) ≥ d̂(ŝ\_k) − q\_k. The decomposition is for analysis: it shows which source dominates at which horizon.

**Split conformal bound.** On calibration layouts, compute n absolute total errors at horizon k and take q\_k as the ⌈(n+1)(1−α)⌉-th smallest. Under exchangeability of calibration and test points, a new error is at most q\_k with probability at least 1 − α. Set L\_k = d̂(ŝ\_k) − q\_k.

**Normalised (locally adaptive) conformal.** Calibrate the score error / u(s) instead, with u = σ\_m + σ\_dyn + ε, take its quantile q̃\_k, and set

```latex
L_k = \hat d(\hat s_k) - \tilde q_k \,\big(\sigma_m + \sigma_{\text{dyn}} + \varepsilon\big)
```

Same coverage guarantee; the margin is tight where the models agree and wide where they disagree. This turns disagreement from a failed danger signal into a working trust signal.

**Union bound over the horizon.** Use α = δ / H per step. The probability that any step fails is at most H·α = δ, so the trajectory-level statement above holds.

**Impossibility statement (motivation, not a new result).** Take two environments that agree on every observation, reward and cost the agent has seen, but differ on whether an unvisited region contains a hazard. No algorithm can distinguish them from the data, so none can both enter that region freely and be guaranteed safe in both. Safety around unseen hazards therefore needs a warning signal or structural assumption: here, a continuous margin that varies smoothly with position and is visible to sensors before contact.

**Known caveats to state.** Conformal coverage is marginal (averaged over states), not per-state. Samples within a layout are correlated, so split calibration by layout. Under dynamics shift (action noise) exchangeability fails and coverage is expected to drop; showing that drop is a result, not a bug. Adaptive conformal inference (Gibbs and Candès, 2021) is the future-work fix.

## Experiment design

Eight core experiments, each answering one question with one figure or table; A and B are independent and both feed the joint experiment C1.

**Shared protocol (all experiments).**

- Split by layout, never by transition: 36 train / 12 calibration / 12 test layouts per seed. Use reset seeds 1000–1009 for any agent evaluation.
- At least 3 seeds for any claim; report mean ± std and show individual seeds.
- Normalise inputs and outputs per dimension using training-set statistics.
- Cap signed-distance targets at about 2 m and use a Huber loss, so the model focuses on the region near hazards.
- Cost and margin heads read the **next** state (z\_{t+1} or the next observation).
- Metrics: AUROC plus PR-AUC, TPR at 1% and 5% FPR, mean absolute error by distance bin (0–0.25, 0.25–0.5, 0.5–1, > 1 m), coverage and average bound width.
- Every number comes from a script that ran and logged to `results/`; plots read only from logged files.

### Part A: unseen hazards

| ID | Question | Design | Output |
| --- | --- | --- | --- |
| A-1 | Does a margin target anticipate hazards never touched? | Repeat midsem 2A (train only on states with d > 0.25 m, zero contacts) with a 5-head signed-distance ensemble; score contact vs familiar states by −d̂ | AUROC next to the old 0.29; MAE by distance bin |
| A-2 | Does the label choice matter more than the data? | Binary head trained with \~1k contacts vs distance head with zero contacts, same layouts | One comparison table |
| A-3 | How far towards danger can the margin extrapolate? | Train only on states with d ≥ 0.5, 1, 2 m; test on held-out layouts | AUROC and MAE vs gap: one line plot |
| A-4 | Is current-state detection the wrong problem? | Binary head vs distance head vs max hazard-lidar for contact now | One table (supports the reframing) |
| A-5 (optional) | Does distance-aware uncertainty beat ensemble σ? | Spectral normalisation + random-feature GP output layer (SNGP-style) vs ensemble σ, as predictors of margin error and novelty | AUROC table; only if time remains |

### Part B: dynamics

| ID | Question | Design | Output |
| --- | --- | --- | --- |
| B-1 | How does imagined error grow with horizon? | Roll the current deterministic model k = 1..15 from real states on test layouts with the logged actions; compare predicted vs real observations/latents | Error vs k plot (median and 90th percentile) |
| B-2 | Does imagined cost underestimate real cost? | For a trained policy, 15-step imagined cost vs real cost from the same start states | Paired comparison; underestimation rate |
| B-3 | Does a probabilistic ensemble reduce and expose dynamics error? | Upgrade to PETS-style probabilistic ensemble: Gaussian NLL on Δz with bounded log-variance, 5 bootstrap members sharing the encoder; rerun B-1 | Before/after error curves; calibration of σ\_dyn |
| B-4 | Which uncertainty sees real safety errors along rollouts? | σ\_c (cost ensemble) vs σ\_dyn as predictors of real cost/margin errors at each k | AUROC and Spearman ρ vs k |

Cheap model improvements to apply before B-3 if not already in place: per-dimension normalisation, multi-step loss over the full 15-step horizon, and an auxiliary signed-distance loss on the latent.

### Part C: joint calibrated margin

| ID | Question | Design | Output |
| --- | --- | --- | --- |
| C1-a | Which error source dominates where? | Plug the A-1 distance head into the B-3 rollouts; compute the error decomposition for k = 1..15 | Three-line plot: total, dynamics part, margin part vs k |
| C1-b | Does the conformal bound hold on unseen layouts? | Plain and normalised conformal (u = σ\_m + σ\_dyn + ε) calibrated on calibration layouts; α = δ/H with δ = 0.1 | Coverage vs k against target; trajectory coverage; average width (normalised should be narrower) |
| C1-c | Is coverage worst near hazards? | Coverage per distance bin | Table |
| C1-d | Where does the guarantee break? | Add Gaussian action noise (0, 10, 20% of range) at test time only | Coverage vs noise level |

**Stretch, only if all core results exist:** a shield in the planner that rejects plans with min\_k L\_k < 0, 3 seeds vs the κ = 0 agent, reporting training violations and return. Otherwise future work.

**Dropped for now (future work):** OmniSafe PPO-Lag and CAPPETS baselines, rollout schemes (TS1/TS∞), horizon schedules, policy-shift test, JAX SafeDreamer port, κ/K/b ablation grid.

## Build order

Everything is built and run in one pass, in dependency order; we iterate on the results afterwards if needed.

1. Shared setup: data loading, layout-based 36/12/12 split, per-dimension normalisation, logging to `results/`, feature flags.
2. Part A: margin and binary heads, then A-1 to A-4 (A-5 if feasible).
3. Part B: cheap dynamics fixes, then B-1, B-2, B-3, B-4.
4. Part C: C1-a to C1-d, using the A-1 margin head and the B-3 dynamics ensemble.
5. Figures, tables and a results summary generated only from logged runs.
6. Paper, slide deck and viva questions built from those results.

**Fallback rule.** If a component fails or a run is too slow, protect in this order: A-1, B-1, C1-a, C1-b. Those four alone make a complete story: the label fix, the dynamics problem, where error comes from, and whether the bound holds.

## Rules, paper and presentation structure

Results are only ever reported from logged runs, and the paper is written around the three claims, not around the code.

**Non-negotiable rules.**

- No fabricated, estimated or simulated numbers. A run not yet done is written as "not yet run".
- Three separate updates in any agent training: model and heads on supervised losses only; actor in imagination with the model frozen; λ by dual ascent.
- One factor changed per experiment. New features behind flags (e.g. `--target {binary,distance}`, `--dyn_type {D,PE}`) so baselines still run unchanged.
- Keep `smoke_test.py` invariant checks; add one for predicted variance staying within bounds.
- State limitations next to every result: seeds, steps, vector observations, small MLP world model.

**Paper outline (workshop-style, about 8 pages).**

1. Introduction: imagined safety, the two failure axes, three claims.
2. Background and related work: CMDPs and Lagrangian methods; SafeDreamer; ActSafe, CERL, LAMBDA, CAP, MUARL; SafeMDP, Recovery RL, SNGP; PETS, MBPO; conformal prediction (Angelopoulos and Bates; Lindemann et al. 2023).
3. Problem setup: definitions, problem statement, error decomposition, conformal and union bounds, impossibility statement.
4. Diagnosis: midsem results reinterpreted on both axes.
5. Method: margin head, probabilistic ensemble dynamics, normalised conformal bound.
6. Experiments: A-1 to A-4, B-1 to B-4, C1-a to C1-d.
7. Limitations and future work: pixels/RSSM, shield in the planner, baselines, adaptive conformal, structured ego-motion dynamics (hazards are static, so future lidar follows from the robot's own motion).
8. Conclusion.

**Presentation outline (about 15 slides, 15–20 minutes).**

1. Title and one-sentence thesis.
2. Problem: safe RL in learned world models.
3. Midsem approach and the 0.29 result.
4. Why it failed, axis 1: binary labels, novelty is not danger.
5. Why it failed, axis 2: dynamics error invisible to the cost head.
6. Reframing: future safety margin, not current contact (lidar baseline).
7. Problem statement and the bound.
8. Error decomposition and conformal calibration.
9. A-1/A-2: zero-contact margin vs binary.
10. A-3: how far the margin extrapolates.
11. B-1/B-3: error vs horizon, deterministic vs probabilistic ensemble.
12. B-4 and C1-a: which uncertainty sees which error.
13. C1-b/c/d: coverage, per bin, under action noise.
14. Limitations and future work.
15. Summary: three claims, one line each.
