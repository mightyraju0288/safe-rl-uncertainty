# Pre-registrations and amendments

Each block below was written **before** the runs it governs and frozen from that point on; amendments and deviations
are recorded with the date they were made. The verdicts against these criteria are in `docs/VERDICTS.md`.

## Pre-registration (written before any full follow-up run; settings frozen from here)
Seeds 0, 1, 2 (E4 adds 3, 4) with their existing layout splits; δ = 0.1, H = 15, α = δ/H unless stated; cap 2.
"Learned head" = the A-1 zero-contact distance ensemble from `heads_seed{S}.pt`.

| id | question | exact metrics | supports | weakens |
|---|---|---|---|---|
| R1 | Is the B-2 "imagination underestimates cost" (96.8 %) a selection effect? | per policy + pooled, closed and open loop: mean signed error (imag − real) over all / real=0 / real>0 windows; Σimag/Σreal; P(imag<real \| real>0); mirror P(imag>real \| real=0); 10-bin reliability table | "imagination is optimistic" holds if pooled mean signed error over ALL windows < 0 and Σimag/Σreal < 1 for ≥ 3 of 4 policies | if Σimag/Σreal ≥ 1 or the mirror statistic is as large as the original, the 96.8 % is (mostly) selection; claim rewritten as "imagined cost is not sharp/regresses to the mean" |
| R2a | Does an analytic lidar distance `d_lid` match or beat the learned margin? | validation MAE by bin + agreement; A-1/A-2/A-4 AUROC of −d_lid; C1-a/b/c on decoded imagined obs (D_aux, PE_aux): per-step and trajectory coverage, width, safe-/unsafe-accept, per-bin coverage | learned head is useful beyond the sensor if it has narrower bounds or higher safe-accept at equal coverage | `d_lid` matching or beating the head on every metric ⇒ the learned head's value is limited to settings without such a sensor (pixels) |
| R2b | Is the A-1 zero-contact result driven by the hazard lidar? | A-1 AUROC (−d̂, contact vs d>0.25), A-2 AUROC (contact vs non-contact), binary-head reference, for inputs {all, without hazard lidar, only hazard lidar} | "the margin extrapolates from lidar" if dropping lidar collapses AUROC towards 0.5 and lidar-only ≈ all | if AUROC without lidar stays high, other inputs carry the signal |
| R3 | Does Mondrian (group-conditional by d̂_k bin) conformal fix coverage at contact? | per-true-distance-bin coverage incl. contact steps, min per-step coverage over k, trajectory coverage, mean width, safe-/unsafe-accept; test layouts and noise 0/10/20 %; head and d_lid | supports conditional calibration if contact-step coverage ≥ 0.95 under Mondrian with width increase < 25 % vs plain | if contact-step coverage stays below plain's or below 0.95, binning on d̂ does not target the failure (the failure is in states where d̂ is high) |
| E1 | Does ACI restore per-step coverage under action noise? | γ ∈ {0.005, 0.01, 0.05} on plain and Mondrian: long-run per-step coverage per k, contact-step coverage, mean width, width over time; vs non-adaptive | supports if long-run min per-step coverage ≥ 1 − α − 0.002 at 10 % and 20 % noise | if coverage stays below target or width explodes (> 2× non-adaptive) |
| E1 selection | best γ for E2 | chosen on noise data only: smallest mean width among γ whose pooled (10 %, 20 %) min per-step coverage ≥ 1 − α − 0.002 for Mondrian+ACI; if none qualifies, the γ with highest min per-step coverage | | |
| E2 | Do the margin and its bound survive trained-policy distribution shift? | per policy, no retraining/recalibration: A-1-style AUROC (contact vs d>0.25), MAE by bin (head, d_lid); C1-b/c coverage, width, accept rates for plain, Mondrian, Mondrian+ACI(best γ) | supports if min per-step coverage ≥ 1 − α − 0.005 for plain on ≥ 4 of 5 policies | coverage below that ⇒ the guarantee does not transfer to policy shift |
| E3 | Does dynamics error overtake margin error at longer H, and does σ_dyn then beat σ_c? | H ∈ {15, 30, 50}: B-1 obs RMSE and margin error (median, p90) vs k; B-4 Spearman of σ_c, σ_m, σ_dyn, σ_m+σ_dyn vs total error and dynamics part at k = 15/30/50 (all, d>0.5); C1-a parts vs k; C1-b with α = δ/H; plus D_aux/PE_aux trained with window 30 | Claim 2 revived if the dynamics part exceeds the margin part at some k ≤ 50 AND σ_dyn's ρ (vs total error) exceeds σ_c's at that k | Claim 2 stays negative if neither happens |
| E4 | Are headline numbers stable with 5 seeds? | 5-seed mean ± std of every headline; flag if the 5-seed mean lies outside 3-seed mean ± std | stable if no headline flips sign/ordering | any ordering flip is reported |
| S1 | Does a conformal-margin shield reduce real cost of trained agents? | per agent + pooled: episode cost and return (mean ± std), intervention rate, contacts during interventions vs actor steps, "no safe candidate" rate, time per step; C0 unshielded, C1 head+plain, C2 head+Mondrian, C3 d_lid+plain, C4 head with q = 0 | shield useful if pooled cost(C1) < cost(C0) with return drop < 25 %; calibration matters if cost(C1) < cost(C4); head beats sensor if cost(C1) < cost(C3) at similar return | otherwise reported as negative |

## Round 2 pre-registration (written before any full round-2 run; settings frozen from here)
Episode set: reset seeds 1000-1049, 50 episodes per agent, for every closed-loop run of this round
(the run-time projection rule was set aside to keep the full episode count).
Safety model: D_aux of safety seeds 0, 1, 2 with their cached S1 calibration quantiles; H = 15; delta = 0.1.
All comparisons use `paired_stats`; "meets the mean-cost criterion" = CI of the mean paired difference excludes 0 AND
Wilcoxon p < 0.05 (direction as stated).

| id | question | runs | supports | otherwise |
|---|---|---|---|---|
| S2_noise | how chaotic is episode cost? | C0 + N(0, (1e-6)^2) action jitter, jitter seeds 0-4, 4 agents x 50 episodes | (descriptive) per-episode spread (max - min over jitter seeds), share of episodes whose cost changes, pooled within-episode std | - |
| S2 | does the shield reduce real cost vs a matched baseline? | 4 agents x 50 episodes: C0, C0s (safety seed 0), C1/C3/C4 (safety seeds 0-2) | **reduces mean cost**: C1 - C0s meets the criterion (negative); **reduces the tail**: CVaR90(C1) - CVaR90(C0s) CI excludes 0 (negative); **calibration matters**: C1 - C4 meets the criterion (negative); **head differs from d_lid**: C1 - C3 meets it in either direction; **return preserved**: CI of the mean return difference (C1 - C0s) includes 0, or the mean return loss < 25 % of abs(return(C0s)) | each statement reported as not supported; wording follows the statistics only |
| R4 | does a monotone Mondrian bound fix Mondrian? | offline: seeds 0-4 x {D_aux, PE_aux} x {head, d_lid}, test + noise 0/10/20 % (plain, mondrian, mondrian_mono); closed loop: C2m, C3m, 4 agents x 50 episodes x safety seeds 0-2 | offline: mondrian_mono keeps contact-step coverage >= Mondrian's (guaranteed pointwise) - reported with width and accept rates; closed loop: C2m/C3m vs C0s by the S2 mean-cost / tail / return rules; C2m vs C1 and C3m vs C1 reported with the same statistics | - |
| S3 | does the shield cost return for a goal-reaching agent? | scripted controller (gains frozen from the 2000-2019 grid), 50 episodes: C0, C0s, C1/C2m/C3/C4 x safety seeds 0-2 | S2 rules applied to the controller, plus **favourable trade-off**: return(C1) >= 75 % of return(C0s) AND C1 - C0s meets the mean-cost criterion | not favourable |
| S4 | what does CEM buy over random candidates? | `--fallback cem` (pop 64, 8 elites, 3 iterations unless the 100-step timing exceeds 150 ms per fallback step -> 2; H 15; mean = actor's imagined plan; std 0.5; executed: best of the 65 candidates and all CEM samples): C1, C3 (and C2m if R4 pooled mean cost C2m - C1 <= 0) for 4 agents + controller x 50 episodes x safety seeds 0-2 | **CEM helps** (per condition and agent group) if, vs the random fallback of the same condition, mean cost meets the criterion (negative) OR the "no certified plan" rate drops by >= 10 percentage points with no significant cost increase (no CI-above-0-and-p<0.05) | does not help |

"No certified plan" rate: random fallback = steps where neither the actor plan nor any of the 65 candidates is certified;
CEM = fallback steps where the best of the candidates and CEM samples is still not certified (min_k L_k < 0).

## Pre-registration: R4-A returnable shield (conditions C5 = head, C6 = d_lid), written before any C5/C6 run
Design (frozen):
- Candidates at each real step: the actor plan, 32 noisy actor plans, 32 random held-action plans (as C1), each followed for
  H = 15 steps and then by pi_b for H_b steps (certified horizon H_tot = H + H_b); plus two returnability candidates:
  "brake now" (pi_b from step 1) and the *tail* of the candidate executed at the previous step (its remaining open-loop
  actions, then pi_b, padded with pi_b to H_tot). pi_b inside the model reads the decoded observation.
- Bound: plain split conformal on the 12 calibration layouts of the safety seed, horizon H_tot, alpha = delta / H_tot,
  delta = 0.1, made non-decreasing in k (q_k <- max_{j<=k} q_j; still valid, needed for the shift argument of Theorem A).
- Returnable-certified: min_{k<=H_tot} L_k >= 0 AND L_{H_tot} >= r_res (the creep after the backup cannot reach a hazard).
- Decision: actor certified -> actor; else any certified -> the certified candidate with the largest min_k L_k; else
  (recovery) -> the candidate with the largest min(min_k L_k, L_{H_tot} - r_res).
- Runs: 4 midsem agents and the scripted controller x reset seeds 1000-1049 x safety seeds 0-2, CPU, 1 thread, per-episode
  seeding as S2. Baselines C0s, C1, C3 are the logged Round-2 runs (same episodes, same seeding; read only).
Hypotheses and criteria (pairs = (agent, reset seed), safety seeds averaged; bootstrap CI of the mean paired difference,
10,000 resamples, seed 0; Wilcoxon (pratt); a difference is claimed only if the CI excludes 0 and p < 0.05, Holm-adjusted p
reported over the Round-4 family listed at the end):
- A1 (primary): returnability removes most "no certified plan" steps: no-certified-plan rate C5 < C1 and C6 < C3.
- A2: certified-step contacts stay rare: contact rate on certified steps <= alpha (one-sided 95 % Clopper-Pearson upper
  bound reported; pass if the point estimate <= alpha).
- A3: episode cost C5 vs C0s and C6 vs C0s (reduction claimed only under the criterion); also vs C1 / C3.
- A4: return C5 vs C0s, C6 vs C0s (cost of returnability in return).
- Descriptive: intervention rate, share of contacts on recovery steps, CVaR90.

## Pre-registration: R4-B empirical check of Theorem A
- B1 (recursive feasibility): among steps t+1 that follow a returnable-certified executed step t, the fraction at which the
  tail candidate is NOT certified. Theorem A (under exact, deterministic model rollouts and coverage) predicts 0.
  "Holds in practice" if this fraction is below 5 %. Each break is classified: model inconsistency (the tail's min L
  recomputed from the re-encoded real state is lower than the value it had at step t, so the model's own prediction moved)
  vs terminal/creep failure (only the terminal condition fails); logged per step.
- B2 (episode bound): per-episode probability of any contact vs the union bound T * alpha with T = number of certified
  steps; reported for alpha = delta / H_tot; plus the calibration windows needed for alpha = delta / T (no pass/fail; the
  bound is expected to be vacuous at T = 1000, which is the trade-off the theory note discusses).

## Amendment to the R4-A design (28 Nov 2026, after the unit test, before any C5/C6 run)
`scripts/test_returnable.py` (exact toy model) showed that with a constant creep allowance r_res the shifted plan can fail
the terminal check after an extra brake step although it is still safe (the creep uses up margin while r_res stays
fixed). Change: when no candidate is certified but a certified candidate was executed earlier in the episode, the shield
keeps executing that *committed* plan (its remaining open-loop actions, then pi_b on the real observation) instead of
entering recovery; the certificate issued when it was chosen covers its whole future. Logged as `kind_committed`;
"recovery" now means no certificate was ever issued in the episode or the committed plan was abandoned. Committed
steps are reported separately (steps and contacts), and A2 (certified-step contact rate <= alpha) is evaluated on
fresh-certificate steps and, separately, on certified + committed steps. Everything else is unchanged.

## Pre-registration: R4-E, R4-G, R4-D, R4-C, R4-I (28 Nov 2026, written before any quick or full run of these stages)
Common to all closed-loop conditions below: the 4 midsem agents and the scripted controller x safety seeds 0-2 x reset
seeds 1000-1049, CPU, 1 thread, per-episode seeding as S2 (`--exp_id` style), so episodes pair with the Round-2 C0s/C1 logs
and with R4-A. Checked before any run: with the new component disabled, C7 reproduces the logged C0s episode and C10 (fed
the plain quantiles) the logged C1 episode bit for bit (mb_kappa0_seed0, safety seed 0, reset seed 1000). Statistics and
the claim criterion as in R4-A (CI of the mean paired difference excludes 0 and Wilcoxon p < 0.05; Holm over every Round-4
test, the R4-A tests included). Every number is written by `scripts/summarize_round4.py` / `scripts/verdicts_round4.py`.

R4-E (winner's curse; `scripts/r4e_selection.py`, condition C11 in `scripts/shield_r4x.py`)
- Data: the C1 shield (unchanged decision rule) drives each of the 5 agents on new layouts, reset seeds 2000-2009 ("cal")
  and 2100-2109 ("test"), per safety seed; every 5th step the true signed distances of all 65 candidates over the next 15
  steps are measured in the simulator (`scripts/sim_probe.py`; verified: an episode with probes is bit-identical to one
  without, and probing the executed actions reproduces the real distances exactly).
- q_sel_k = plain split-conformal quantile of |d_hat_k - min(d_true_k, cap)| of the SELECTED plan over the cal probes
  (pooled over drivers, per safety seed), alpha = delta / 15.
- E1 (winner's curse exists): on the test probes, per-cell miscoverage (d_true_k < L_k) of the selected plan under the
  plain q exceeds alpha: two-sided 95 % Clopper-Pearson lower bound > alpha, pooled over seeds; reported separately on
  recovery probes. Also selected minus a uniformly drawn candidate (cluster bootstrap over driver x episode, 95 % CI):
  positive and excluding 0 = the selection causes it.
- E2 (fix): under q_sel the selected plan's per-cell miscoverage on the test probes is <= alpha (point estimate), overall
  and on recovery probes.
- E3 (closed loop, C11 = C1 with q_sel): cost vs C1 and vs C0s under the criterion; return reported.

R4-G (calibrated CMDP slack; `scripts/train_mb_r4g.py`)
- Three arms x seeds 0, 1, 2, identical to train_mb_safe.py (kappa = 0, 30,000 steps) except that lambda is updated on the
  model's estimated episode cost C_hat (imagined, see the script docstring) against b_eff: "b" (25), "bme"
  (max(0, 25 - epsilon)), "hand" (12.5 = b / 2, a hand-tuned margin).
- epsilon = split-conformal (1 - delta) quantile of C - C_hat over the last 10 learning episodes of each b-arm run (30
  residuals, delta = 0.1, rank ceil((n + 1)(1 - delta))): the latest policy phase (the exchangeability caveat of Theorem B).
- Evaluation: final agents unshielded, deterministic actor, reset seeds 1000-1049 (pairs = (seed, reset seed)).
- G1 (Theorem B coverage): on the b arm's evaluation episodes, P(C <= C_hat + epsilon) >= 1 - delta (point estimate);
  reported for every arm.
- G2: the b arm violates the budget in truth: 95 % bootstrap CI of the mean true evaluation cost lies above b.
- G3 (slack meets the budget): bme arm: share of evaluation episodes with C <= b >= 1 - delta, and the 95 % bootstrap CI
  upper bound of the mean true cost < b.
- G4: bme vs b, hand vs b: paired cost reduction under the criterion; return difference (the price of the slack).

R4-D (Recovery RL; `scripts/r4d_risk.py`, conditions C7 and C8 in `scripts/shield_r4x.py`)
- Critic, threshold eps_risk (Youden on calibration layouts) and grid recovery policy as in the r4d_risk.py docstring;
  offline AUROC on test layouts reported (descriptive).
- D1: C8 (C1 with pi_rec on recovery steps) vs C1: cost reduction under the criterion; also vs C0s; the Round-2 C1 + CEM
  numbers are quoted for comparison (descriptive).
- D2: C7 (Recovery RL alone) vs C0s: cost reduction under the criterion; return reported.

R4-C (learned safe set; `scripts/r4c_safeset.py`, condition C9)
- Labels, classifier, tau (alpha_term = 0.01 on non-returnable calibration states) and the C9 shield as in the
  r4c_safeset.py docstring; offline false-safe rate on test seeds reported.
- C-1: the per-episode no-certified-plan rate C9 < C5 (paired, criterion), and the share of episodes that never get a
  certificate (descriptive).
- C-2: contact rate on fresh-certificate steps <= alpha = delta / 15 (point estimate).
- C-3: cost C9 vs C5 and vs C0s under the criterion; return reported.

R4-I (agent-data calibration; `scripts/r4i_agentdata.py`, condition C10)
- Each agent drives unshielded on reset seeds 4000-4017 (12 calibration + 6 test episodes); q_agent = plain quantiles on
  its calibration episodes (D_aux + head of the safety seed, H = 15, alpha = delta / 15).
- I-1: the random-data q under-covers on agent data: pooled per-cell coverage on the agents' test episodes < 1 - alpha
  (95 % Clopper-Pearson upper bound below 1 - alpha), pooled over agents and seeds; per agent reported.
- I-2: C10 vs C1 and vs C0s: cost under the criterion; return reported.
Priority if time runs short: R4-E, R4-G, R4-D, R4-C, R4-I; the full runs are queued in this order.
- Clarification on "before any quick or full run": while writing the scripts, each was smoke-tested in --quick mode (1-2
  episodes or a few thousand steps, files *_quick); those outputs were only checked for crashes, not looked at as results,
  and no design choice above depends on them. The quick pass proper runs from pipelines/run_round4.sh after this entry.

## Deviation: reduced main stage (28 Nov 2026, 17:15, because of the deadline)
- The full main stage (81 jobs, ~12-14 h) was cancelled before it started. Instead (stage MAINR of pipelines/run_round4.sh):
  C9, C11, C8, C7, C10 on safety seed 0 and reset seeds 1000-1009 only (10 episodes per agent, files *_reduced.json),
  compared with the same cells of the Round-2 baselines and of C5 (summarize_round4.py `match`); and the R4-G bme / hand arms
  as pre-registered (3 seeds). Every reduced result is labelled "preliminary (reduced run)" with n; the pre-registered
  criteria are applied, but with 10 episodes per agent only large effects can be resolved, and none of these rows supports a
  claim in the paper. Holm is computed over all Round-4 tests including the preliminary ones.
- The first stage (R4-E probes, R4-G budget-b agents, critics, agent data, safe-set labels) and the fitting steps run in
  full as pre-registered. The orchestrator was restarted once (17:11) to drop the main stage; finished outputs were
  skipped, the 4 R4-E jobs that were running were restarted from scratch (deterministic, no partial files).
- Added after R4-A, descriptive only (no new runs): scripts/r4a_why.py (why C5 lowers cost; results/final/round4/R4A_why.md).

## Amendment R4-C (C9L): logit threshold for the safe set (28 Nov 2026, written before the logit threshold was computed)
- Problem (audit): `scripts/r4c_safeset.py` thresholds the safe-set classifier on sigmoid probabilities. In float32 the
  probability saturates at exactly 1.0 on more than 1 % of the non-returnable calibration states, so the order statistic is
  1.0 and tau = 1.0 + 1e-6 lies above every possible score: the safe set accepts no state and C9 never certifies
  (results/final/round4/R4C/safeset.json: tau 1.000001, test true-safe rate 0.000).
- Change (score scale only): new flag `--tau_space {prob,logit}` (default `prob` = old behaviour, bit-identical). With
  `logit` the score is the classifier logit (`SafeSet.net` on the normalised observation, no sigmoid); tau = the same order
  statistic as pre-registered (alpha_term = 0.01, rank ceil((n0 + 1)(1 - alpha_term)) over the n0 non-returnable calibration
  states), with the tie broken by `np.nextafter(score, +inf)` in float32 instead of + 1e-6; the shield uses
  Lterm = logit(o_hat_H) - tau. Same classifier weights (no retraining), same labels, same splits. Everything else exactly as
  C9. New condition name C9L; new files only: results/final/round4/R4C/safeset_logit.json,
  artifacts/final/round4/R4C/safeset_logit.pt, results/final/round4/R4C/R4C_{agent}_C9L_s{seed}[...].json. The C9 files are
  not touched and stay as the record of the bug.
- Gate (offline, before any closed-loop C9L run): the test true-safe rate under the logit tau must be > 0 (the test
  false-safe rate is reported next to it). If the logit threshold still accepts no returnable test state, C9L is not run;
  we report "the classifier cannot meet the false-safe requirement" and R4-C stops there.
- Tests, unchanged from the C9 pre-registration: C-1 per-episode no-certified-plan rate C9L < C5 (paired, criterion) and the
  share of never-certified episodes (descriptive); C-2 contact rate on fresh-certificate steps <= alpha = delta / 15 (point
  estimate); C-3 cost C9L vs C5 and vs C0s under the criterion (CI of the mean paired difference excludes 0 and Wilcoxon
  p < 0.05), return reported. Holm over all Round-4 tests (the C9L tests are added to the family; the old C9 rows stay in
  it as run).
- Checks: regression_round4.py before (tag before_c9l) and after (tag after_c9l) the code change; `--tau_space prob`
  reproduces safeset.json (threshold, rates) exactly.

## Amendment R4-C (C9L): code, gate and checks done (29 Nov 2026, early morning)
- `scripts/r4c_safeset.py`: `--tau_space {prob,logit}` (default prob) and `--rethreshold` (tau from the saved classifier, no
  retraining). Checks: regression_round4.py tags before_c9l and after_c9l both PASS; `--rethreshold --tau_space prob`
  reproduces every field of safeset.json (results/final/round4/R4C/safeset_prob_recheck.json; final_loss is only computed
  when training); a full retrain with `--tau_space prob` into a scratch folder gives the identical safeset.json, tau and
  weights; C9 (prob) on mb_kappa0_seed0, safety seed 0, reset seeds 1000-1001 reproduces the logged reduced episodes bit for bit
  (R4C_mb_kappa0_seed0_C9_s0_regcheck_quick.json).
- Gate (results/final/round4/R4C/safeset_logit.json): logit tau 84.62 (rank 205 of 206 non-returnable calibration states);
  test true-safe rate 0.0138 > 0 -> gate PASSES, C9L may run. Reported next to it: test false-safe rate 0.151, far above
  alpha_term = 0.01 (the calibration set has 206 non-returnable states; the order statistic does not transfer to the test
  layouts). Accepted share of test states 0.0185.
- Quick test: the quick classifier has no non-returnable calibration state (tau = inf), so `--quick` would test nothing;
  instead 2 full episodes with the real logit classifier were run under a quick name (R4C_mb_kappa0_seed0_C9L_s0_quick.json,
  never quoted): C9L certifies (no-certified-plan rate below 1, commitment used), unlike C9. Speed 84.6 ms/step with two
  other jobs running (C9 on the same episodes: about 31 ms/step).

