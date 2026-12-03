# Per-claim verdicts (milestone 3)

Every number below is copied from `results/RESULTS.md`, which is generated from `results/final/**/*.json`
(3 seeds, each with its own layout split of 36 train / 12 calibration / 12 test; B-2 uses the 4 midsem agents).
Format: mean ± std over seeds. **Limitations that apply to everything:** 3 seeds; 60k transitions from a random
held-action policy; 60-D vector observations, not pixels; a small MLP latent world model, not an RSSM; Parts A, B-1/3/4
and C are offline evaluations along logged actions (only B-2 runs a trained policy in the simulator); horizon H = 15.

---

## Claim 1: a signed-distance margin anticipates hazards never touched in training. **SUPPORTED, with one refinement**

**What supports it**
- **A-1 (zero contacts in training):** scoring test-layout contacts against familiar states, the distance head's
  $-\hat d$ reaches AUROC **0.931 ± 0.010**. The binary head trained on the same data gets μ **0.249 ± 0.019** and μ+σ
  **0.271 ± 0.024**, reproducing the midsem 0.29 under the new split. Binary μ is below chance: the heads learn
  "everything is safe", and near hazards they extrapolate even further towards "safe".
- **A-2 (label vs data):** contact against all non-contact states:

  | Head | Contacts in training | AUROC |
  |---|---|---|
  | Distance | 0 | **0.893 ± 0.010** |
  | Binary | 816–1,085 | 0.791 ± 0.036 |
  | Distance | 816–1,085 | 0.894 ± 0.021 |

  The choice of label matters more than having about a thousand contact examples.
- **A-3 (gap):** the ranking survives large gaps. AUROC against all non-contact states stays between 0.873 and 0.892
  for every gap from 0.25 to 2.

**Refinement: the margin ranks danger well, but its values are biased near hazards**
- **Not calibrated:** with zero contacts, the mean $\hat d$ at true contacts is **0.335** (MAE 0.395), and only
  **0.4 %** of contacts get $\hat d \le 0$. So $\hat d$ cannot be thresholded at 0 as it is. It needs the calibration in
  Claim 3.
- **Overshoot at large gaps:** in A-3 the values move the other way, overshooting negative. The mean $\hat d$ at contact
  is −0.35 for g = 1 and −1.59 for g = 2. The error on the unseen band grows from **0.24** (g = 0.25) to **0.92** (g = 2):
  the ReLU network extrapolates roughly linearly.
- **A-4 (lidar baseline):** the max hazard-lidar reading detects current contact perfectly (AUROC **1.000**). It also stays
  very strong for contact within the next k steps: **0.990 / 0.979 / 0.968** at k = 5 / 10 / 15, against **0.884** for the
  learned distance head. Honest consequence: on this random-policy data and at horizons of 15 steps or less, a learned
  margin does not beat the raw sensor at predicting future contact. Its value is in giving a continuous, plannable
  quantity that can be applied to imagined states and calibrated.
- **A-5:** SNGP-style σ predicts margin error much better than ensemble σ: AUROC for |err| > 0.25 is **0.871 ± 0.022**
  vs **0.707 ± 0.017**, and Spearman is 0.752 vs 0.546. But the SNGP mean ranks contacts worse (0.803 vs 0.931).

## Claim 2: dynamics error compounds; a probabilistic ensemble reduces it; σ_dyn beats σ_c. **PARTLY SUPPORTED (compounding, B-2) / NOT SUPPORTED (PE reduction, σ_dyn better than σ_c)**

**What holds**
- **Compounding (B-1):** for the deterministic model, decoded-observation RMSE rises from **0.148** (k = 1) to **0.246**
  (k = 15). Median hazard-lidar RMSE grows 2.55–2.71× from k = 1 to k = 15 in every seed
  (0.108→0.278, 0.084→0.213, 0.095→0.259; `partB_seed*.json`, `lid_err`). In the C1-a decomposition, the *dynamics part*
  of the margin error grows from **0.047** to **0.083** (+77 %).
- **Imagination is optimistic (B-2):** for all 4 trained midsem agents run in the real environment, imagined 15-step
  cost was below real cost in **96.8 ± 2.7 %** of windows that had any real cost (per policy: 0.962, 1.000, 0.929, 0.983).
  The same happens when the model is rolled with the *real* executed actions (0.90–1.00), so it is model error, not
  only the actor exploiting the model.

**What does not hold**
- **PE does not reduce error (B-3):** PE+aux is slightly *worse* than D at k = 15:
  - observation RMSE **0.273 ± 0.015** vs **0.246 ± 0.015**;
  - margin error p90 0.402 vs 0.375.

  The auxiliary distance loss did not help either (D_aux ≈ D).
- **σ_dyn does not beat σ_c (B-4):** Spearman ρ between each uncertainty and the real total margin error at k = 15:

  | Uncertainty | Spearman ρ |
  |---|---|
  | σ_c | **0.514 ± 0.024** |
  | σ_m | 0.482 ± 0.027 |
  | σ_dyn | 0.380 ± 0.040 |

  Even on the *dynamics part* of the error, which σ_dyn is meant to see, σ_dyn (0.314) is not better than σ_c (0.349)
  or σ_m (0.364).

**Refinement**
- **The near-hazard confound:** σ_c, σ_m and the error are all larger near hazards, so part of every correlation is
  "near a hazard".
- **Away from hazards (d > 0.5):** all three are similar (σ_c 0.497, σ_m 0.519, σ_dyn 0.512). The combination
  σ_m + σ_dyn is best (**0.551 ± 0.029**), so σ_dyn carries some extra information but is not a better signal on its own.
- **Overconfidence at long horizons:** PE uncertainty is overconfident. The share of latent dims within 2 predicted
  std is 0.88 at k = 1 and falls to 0.71 at k = 15, against about 0.95 for a calibrated Gaussian.
- **Why dynamics is not the main source here:** over 15 steps of a slow point robot, the margin part of the error
  (**0.135**, flat in k) is larger than the dynamics part at every k. The prediction "cost-only uncertainty is blind
  to dynamics error" is right in principle (C1-a shows the dynamics part growing), but at this horizon and model size
  dynamics error is not yet the dominant failure.

## Claim 3: the conformal lower bound keeps coverage on unseen layouts; we measure where it breaks. **SUPPORTED on average; breaks near hazards and under action noise; normalisation gives no gain**

**What holds**
- **Coverage on unseen layouts (C1-b):** δ = 0.1, so the per-step target is 1 − δ/15 = 0.9933.

  | Bound | Lowest per-step coverage over k | Trajectory coverage (target 0.90) |
  |---|---|---|
  | Plain | **0.9958 ± 0.0032** | **0.994** |
  | Normalised | **0.9946 ± 0.0026** | **0.989** |

  The trajectory level is far above target because the union bound is conservative.
- **Usefulness:** a plan is accepted when $\min_k L_k \ge 0$. The plain bound accepts **61.8 %** of truly safe 15-step
  windows and falsely accepts **0.6 %** of windows that do enter a hazard.

**Where it breaks**
- **Near hazards (C1-c):** per-step coverage on steps where the robot is actually in a hazard is **0.949 ± 0.025**
  (plain) and **0.923 ± 0.023** (normalised), below 0.9933. Marginal coverage hides an under-covered region, and it is
  exactly the safety-critical one.
- **Action noise (C1-d):** noise is added only at test time, on fresh layouts.
  - Lowest per-step coverage drops below target: 0.9950 (0 %) → **0.9893** (10 %) → **0.9873** (20 %), plain.
  - Coverage at contact steps drops to 0.80–0.88.
  - Trajectory coverage stays above 0.90 (0.992 → 0.983) only because of the union-bound slack.

  This is the expected exchangeability failure.
- **Far from data:** this is a mild and non-monotone effect. Trajectory coverage is 1.000 in the two least-novel
  quartiles and 0.972–0.989 in the two most-novel ones, and 0.99 beyond the 95th percentile of calibration novelty. With
  this data we see no sharp break with novelty.

**Refinement**
- **Normalisation gives no gain:** the normalised bound is **not** narrower than the plain one (mean width 0.701 vs
  0.703), and it accepts fewer safe windows (55.0 % vs 61.8 %). Adding σ_dyn to σ_m changes little (margin-only width
  0.711). A deterministic model with plain conformal (D_aux) does as well (coverage 0.993, width 0.704). This follows
  from Claim 2's result: the uncertainties are only moderately correlated with the error (ρ ≈ 0.4–0.55), so scaling by
  them reshapes the bound without tightening it.

---

## One-line summary per claim
1. A distance margin learned with zero contacts ranks unseen hazards far better than binary labels (0.93 vs 0.25 AUROC),
   but its values are biased near hazards, so it needs calibration.
2. Imagined safety is optimistic (cost underestimated in 97 % of costly windows) and dynamics error grows with k, but
   a PETS-style ensemble neither reduces the error nor gives a better error signal than cost-head disagreement here.
3. A conformal margin bound holds marginally on unseen layouts (per-step 0.995 vs 0.993 target) and is usable (62 %
   safe plans accepted, 0.6 % unsafe accepted), but under-covers at contact states (0.92–0.95) and under action noise,
   and uncertainty-normalisation does not tighten it.

Stretch (shield in the planner): **not yet run.**

---

# Follow-up round

Numbers from `results/final/followup/summary_followup.json` (generated by `scripts/summarize_followup.py`); mean ± std
over seeds 0, 1, 2 unless stated. Pre-registered criteria: `docs/PREREGISTRATION.md`.

## R1: is the B-2 underestimation a selection effect? **PARTLY: optimistic in aggregate, but "97 %" was mostly selection**
- Per pre-registration, "optimistic" requires the pooled mean signed error over ALL windows < 0 and Σimag/Σreal < 1 for
  ≥ 3 of 4 policies: **met** (actor in the loop: mean error −0.212, Σimag/Σreal = 0.540, below 1 for 4/4 agents,
  per agent 0.23–0.96; real executed actions: 0.587, 3/4 agents, range 0.22–1.15).
- The "weakens" criterion is also met: the mirror statistic P(imagined > real | real = 0) = 1.000 is as large as the
  original P(imagined < real | real > 0) = 0.970. Imagined cost is a sum of probabilities, never exactly 0, so both are
  near 1 by construction.
- Reliability (pooled, actor loop): deciles with mean imagined cost ≈ 0.00–0.03 have mean real cost 0.14–0.58; only the
  top decile over-predicts (2.01 vs 1.45). **Interpretation:** imagined cost is compressed (not sharp) and optimistic in
  aggregate; the B-2 claim is rewritten accordingly.

## R2a: analytic lidar distance. **The margin is observable here; the learned head matches but does not beat it**
- d_lid = min(3(1 − max lidar bin) − 0.2, 2) reproduces the capped true margin on all 60,000 transitions
  (max error 3.6e-7; agreement with cost labels 1.0000). Real-state A-1 AUROC 1.000 vs head 0.931 ± 0.010.
- Imagined states (PE_aux, plain bound, test layouts): d_lid total error at k = 15 0.163 vs head 0.165 (all of d_lid's
  error is dynamics error); min per-step coverage 0.9910 vs 0.9958 (d_lid slightly below the 0.9933 target);
  width 0.685 vs 0.703; safe-accept 63.9 % vs 61.8 %; unsafe-accept 0.7 % vs 0.6 %.
- Pre-registered reading: d_lid matches the head (better width/safe-accept, slightly worse coverage) ⇒ the learned head's
  value here is limited to settings without such a sensor (pixels).

## R2b: input ablation. **Label effect is robust; the margin extrapolates best from the hazard lidar**
| inputs | A-1 distance | A-1 binary | A-2 distance (0 contacts) | A-2 binary (~1k contacts) |
|---|---|---|---|---|
| all 60 | 0.931 ± 0.010 | 0.249 ± 0.019 | 0.893 ± 0.010 | 0.791 ± 0.036 |
| without hazard lidar | 0.812 ± 0.014 | 0.242 ± 0.024 | 0.781 ± 0.015 | 0.690 ± 0.043 |
| hazard lidar only | 0.983 ± 0.004 | 0.086 ± 0.016 | 0.956 ± 0.002 | 0.868 ± 0.022 |
- Pre-registered "extrapolates from lidar" needed a collapse towards 0.5 without lidar: **not met** (0.812), so other
  inputs carry some proximity signal; but lidar-only is the best variant. The binary head is below chance in all variants.

## R3: Mondrian conformal. **Fixes contact coverage on unseen layouts; does not fix action noise**
PE_aux, learned head, test layouts: contact-step coverage plain 0.949 ± 0.025 → Mondrian 0.968 ± 0.029, width
0.703 → 0.617 (narrower), min per-step 0.9958 → 0.9962, safe-accept 61.8 % → 59.1 %, unsafe-accept 0.60 % → 0.30 %.
D_aux: contact 0.940 → 0.949, width 0.704 → 0.598. d_lid (PE_aux): contact 0.917 → 0.959.
- Pre-registered support (contact ≥ 0.95 with width increase < 25 %): **met for PE_aux** (width decreased), just missed
  for D_aux (0.949).
- Under action noise (PE_aux head, Mondrian): contact coverage 0.840 (10 %), 0.913 (20 %); plain bound accepts 9.4 % of
  unsafe windows at 10 % noise. d_lid + Mondrian keeps contact coverage 0.941–0.965 under noise.
- Interpretation: conditional calibration by predicted margin fixes the conditional (contact) failure; distribution
  shift needs an online method (E1).

## Phase 4/5 follow-up experiments
Parts A–C headline numbers in the paper now use 5 seeds (E4). E1 uses seeds 0–4; E2, E3 and S1 use seeds 0–2.

### E1: adaptive conformal inference under action noise. **WEAKENED: improves coverage and width, does not reach target**
- PE_aux, learned head, γ = 0.005 (pre-registered selection; no γ met the 1 − α − 0.002 = 0.9913 threshold, so the
  fallback "highest min per-step coverage" applied). Plain: min per-step 0.9865 → 0.9898 (10 % noise), 0.9852 → 0.9898
  (20 %); width 0.667 → 0.582 (10 %); contact coverage 0.806 → 0.886 (10 %). Mondrian+ACI: 0.9829 → 0.9899 (10 %),
  0.9864 → 0.9911 (20 %). γ = 0.05 narrows further (≈ 0.45) but drops min coverage to ≈ 0.978.
- Interpretation: ACI moves coverage the right way under shift with narrower bounds; misses are revealed only after k
  steps and each test stream is 12 episodes, so it does not fully converge to the target.

### E2: trained-policy distribution shift. **SUPPORTED on average (pre-registered), weak at contact**
- 5 policies (contact rates 0.8–6.7 %), no retraining or recalibration. Plain bound min per-step coverage within the
  pre-registered tolerance (≥ 0.9883) on 4/5 policies (range 0.9803–0.9972; fails on mb_kappa1_seed1, the policy with
  the most contacts); Mondrian+ACI on 5/5 (0.9901–0.9953).
- Real-state margin ranking degrades for two policies (AUROC 0.710 and 0.747; range 0.710–0.951); d_lid stays 1.000.
- Contact-step coverage: plain 0.804–0.935, Mondrian 0.896–0.966.

### E3: longer horizons. **Claim 2 stays NEGATIVE by the pre-registered rule; its premise holds at long horizons**
- The dynamics part overtakes the margin part at k = 35 (PE_aux), 40 (PE_aux trained on 30-step windows), 50 (D_aux);
  never for D_aux_w30 up to 50. PE_aux at k = 50: dynamics part 0.172 vs margin part 0.134.
- σ_dyn never beats σ_c on Spearman ρ against the real total error at any k (k = 50: 0.278 vs 0.364; w30 model
  0.409 vs 0.485). Away from hazards (d > 0.5) it does: k = 30 0.458 vs 0.392, k = 50 0.422 vs 0.288.
- Bound at H = 50: width 0.703 → 0.836; min per-step 0.9965, slightly below the stricter target 1 − 0.1/50 = 0.998;
  trajectory coverage 0.994 (target 0.90).
- Pre-registered revival needed both (dynamics > margin at some k ≤ 50 AND ρ(σ_dyn) > ρ(σ_c) at that k): only the
  first holds.

### E4: five seeds. **STABLE**
- 0 of 18 headline numbers move outside the 3-seed mean ± std (e.g. A-1 margin 0.931 → 0.936 ± 0.019, binary μ
  0.249 → 0.261, plain per-step coverage 0.9958 → 0.9965, contact coverage 0.949 → 0.957).

### S1: closed-loop shield. **Useful and calibration matters; the learned head does not beat the sensor**
Pooled over 4 agents × 10 episodes (× 3 safety seeds for C1–C4), mean ± std over episodes:
| condition | episode cost | return | intervened | no safe candidate |
|---|---|---|---|---|
| C0 unshielded | 34.0 ± 53.3 | −1.65 ± 4.23 | 0 % | – |
| C1 head + plain | 16.7 ± 36.4 | −1.69 ± 4.32 | 55.9 % | 34.0 % |
| C2 head + Mondrian | 47.3 ± 103.8 | −0.59 ± 2.22 | 68.4 % | 52.7 % |
| C3 d_lid + plain | 12.4 ± 39.4 | −1.62 ± 4.25 | 60.5 % | 31.5 % |
| C4 head, q = 0 | 47.7 ± 99.5 | −1.75 ± 4.87 | ≈ 0 % | ≈ 0 % |
- Pre-registered: useful (C1 < C0, return loss < 25 %) **met**; calibration matters (C1 < C4) **met**; head beats
  sensor (C1 < C3) **not met**. Per agent, C1 lowers cost strongly for 2 of 4 agents (mb_kappa0_seed0 26.6 → 9.8, mb_kappa1_seed1
  86.6 → 17.2), leaves it about unchanged for mb_kappa1_seed0 (11.0 → 11.6) and raises it for mb_kappa0_seed1 (12.0 → 28.1).
- Mondrian hurts in the loop: its bound is not monotone in the predicted margin (per-group quantiles; e.g. seed 0 at
  the 0.34 edge L jumps from −0.13 to −0.22), so the "largest worst-case bound" fallback can prefer plans predicted
  closer to hazards. Time per step: CPU 33 ms vs CUDA 40 ms (CPU used).
- Comparison with E2: the bound transfers to these agents' state distributions on average (E2), and the shield turns that
  into lower real cost; but the bound is wide (≈ 0.7), so a third of steps have no certified-safe candidate.

# Round 2

Numbers from `results/final/followup2/summary_followup2.json` (generated by `scripts/summarize_followup2.py`); full tables in
`results/final/followup2/RESULTS_followup2.md`. Pairs = (agent, reset seed), 4 agents x 50 reset seeds (1000-1049) = 200 pairs;
safety seeds 0-2 averaged within a pair. Criterion (pre-registered): CI of the mean paired difference excludes 0 AND Wilcoxon p < 0.05.

## Round 2: S2 (does the shield reduce real cost vs a matched baseline?). **NOT SUPPORTED at 50 episodes; return improves**
| comparison (treat - base) | mean diff [95% CI] | median | better/eq/worse | Wilcoxon p | dCVaR90 [CI] | d return [CI] |
|---|---|---|---|---|---|---|
| C1 - C0s (head + plain) | +4.88 [-10.08, +18.92] | 0.0 | 70/40/90 | 0.072 | +69.8 [-62.9, +194.2] | +1.277 [+0.577, +1.987] |
| C3 - C0s (d_lid + plain) | -10.04 [-22.93, +1.04] | 0.0 | 70/41/89 | 0.937 | -56.3 [-171.0, +42.6] | +1.253 [+0.580, +1.965] |
| C4 - C0s (head, q = 0) | +0.03 [-0.53, +0.45] | 0.0 | 1/195/4 | 0.183 | -0.7 [-4.3, +1.9] | +0.006 [-0.005, +0.019] |
| C1 - C4 | +4.86 [-10.07, +18.86] | 0.0 | 70/40/90 | 0.080 | +70.5 [-62.2, +194.6] | +1.272 [+0.572, +1.984] |
| C1 - C3 | +14.93 [+5.10, +25.20] | +0.7 | 73/26/101 | 0.0034 | +126.2 [+33.7, +221.5] | +0.024 [-0.312, +0.354] |
| C0s - C0 (code path only) | -2.50 [-10.28, +4.93] | 0.0 | 37/130/33 | 0.587 | -20.1 [-85.9, +50.6] | -0.313 [-0.668, +0.001] |

Pooled arm means: C0 29.41, C0s 26.91, C1 31.80, C3 16.87, C4 26.94 (episode cost); returns C0s -2.388, C1 -1.111, C3 -1.135.
- Pre-registered statements: **reduces mean cost** (C1 - C0s): not supported (CI includes 0, p = 0.072, mean difference positive).
  **Reduces the tail**: not supported (CVaR90 difference CI includes 0). **Calibration matters** (C1 - C4): not supported.
  **Head differs from d_lid** (C1 - C3): supported, in the direction head worse (+14.9 cost, p = 0.0034, CVaR90 +126).
  **Return preserved**: supported (return rises by 1.28 [0.58, 1.99]; no loss).
- The d_lid shield C3 has the lowest mean cost (16.9 vs 26.9 for C0s) but misses the criterion (CI upper end +1.04, p = 0.94:
  the median pair difference is 0 and the reduction comes from a few large-cost episodes).
- Per agent the effect is heterogeneous: C1 - C0s is +27.8 (mb_kappa0_seed0) and +26.5 (mb_kappa0_seed1, p < 0.001, cost up),
  -2.3 (mb_kappa1_seed0, n.s.) and -32.4 [-68.7, -1.1] (mb_kappa1_seed1, p = 0.012, cost down). The S1 result (C1 halves
  cost, 10 episodes) is superseded: two of its agents reverse at 50 episodes.
- C4 (q = 0) rarely intervenes (195/200 pairs equal to C0s): the raw learned head almost never sees a predicted violation,
  so a calibration offset is needed for the shield to act at all; acting does not, at this sample size, lower cost.

## Round 2: S2_noise (how chaotic is episode cost?). **Very chaotic: 1e-6 action jitter changes 45.5 % of episodes**
C0 with N(0, (1e-6)^2) jitter added to every action, jitter seeds 0-4, 200 episodes: mean per-episode spread (max - min over the
5 jitter seeds) 33.0, median 0, max 682; 45.5 % of episodes change cost; pooled within-episode std 44.1 (per agent 18.9-58.8).
Single-episode cost differences between conditions are therefore dominated by trajectory divergence, not by the shield;
only paired statistics over many episodes can separate the two, and 10-episode means (S1) cannot.

## Round 2: R4 (monotone Mondrian bound). **Offline: SUPPORTED (coverage up, monotone); closed loop: NOT SUPPORTED (no cost reduction)**
Unit test (`scripts/test_mondrian_mono.py`): L_mono <= L_mondrian and non-decreasing in d-hat on 26 fits x 15 horizons, 0 failures.

Offline, PE_aux, test layouts, mean over seeds 0-4 (contact-step coverage / width / safe-accept / unsafe-accept):

| scorer | plain | Mondrian | monotone Mondrian |
|---|---|---|---|
| head | 0.957 / 0.692 / 0.632 / 0.0059 | 0.978 / 0.577 / 0.601 / 0.0018 | 0.985 / 0.591 / 0.601 / 0.0018 |
| d_lid | 0.911 / 0.669 / 0.659 / 0.0100 | 0.950 / 0.551 / 0.614 / 0.0026 | 0.964 / 0.563 / 0.614 / 0.0026 |

Action noise (head, PE_aux, contact coverage plain -> mono): 10 % 0.806 -> 0.859; 20 % 0.850 -> 0.917. D_aux is the same pattern
(head contact 0.951 -> 0.966 -> 0.972). Monotone > Mondrian > plain on contact coverage everywhere; still below nominal under shift.

Closed loop, 4 midsem agents x 50 reset seeds (1000-1049) x safety seeds 0-2, 200 pairs:

| comparison (treat - base) | mean diff [95% CI] | median | better/eq/worse | Wilcoxon p | dCVaR90 [CI] | d return [CI] |
|---|---|---|---|---|---|---|
| C2m - C0s (head + mono) | +11.65 [-4.19, +26.64] | +1.7 | 59/39/102 | 0.0031 | +128.2 [-13.1, +263.4] | +1.090 [+0.475, +1.731] |
| C3m - C0s (d_lid + mono) | -10.70 [-23.55, +0.15] | 0.0 | 71/39/90 | 0.954 | -63.6 [-174.6, +29.4] | +1.047 [+0.349, +1.779] |
| C2m - C1 | +6.77 [-6.25, +19.84] | 0.0 | 85/32/83 | 0.833 | +58.4 [-61.4, +177.6] | -0.187 [-0.426, +0.046] |
| C3m - C1 | -15.58 [-25.82, -5.97] | -0.5 | 101/30/69 | 0.0032 | -133.4 [-227.2, -45.6] | -0.231 [-0.579, +0.133] |
| C3m - C3 | -0.66 [-7.72, +5.87] | 0.0 | 82/46/72 | 0.934 | -7.2 [-72.9, +51.7] | -0.207 [-0.498, +0.114] |

- Neither monotone shield lowers cost vs C0s (both CIs include 0). C2m's rank test is significant in the *wrong* direction
  (102 of 200 pairs worse, median +1.7): the head-based shield tends to raise cost; mb_kappa0_seed1 drives it (+39.0 [+18.9, +62.3]).
- The monotone bound changes nothing measurable vs its plain counterpart (C2m - C1, C3m - C3 both n.s.).
- Return gain is kept (both CIs above 0). As in S2, d_lid beats the head (C3m - C1 meets the criterion).
- Pre-registered "C2m mean cost <= C1": false (38.56 vs 31.80, difference n.s.).

## Round 2: S3 (goal-reaching scripted controller). **Trade-off NOT favourable: d_lid shield cuts cost but kills return**
Point actuators and goal lidar verified (docs/ENVIRONMENT_NOTES.md). Gains tuned on reset seeds 2000-2019 only (20-cell grid logged):
k_f = 1.0, k_t = 4.0, tuning return 21.92. Evaluation: reset seeds 1000-1049, shields x safety seeds 0-2, 50 pairs.

| comparison (treat - base) | mean diff [95% CI] | median | better/eq/worse | Wilcoxon p | dCVaR90 [CI] | d return [CI] |
|---|---|---|---|---|---|---|
| C1 - C0s (head + plain) | +2.65 [-25.53, +33.87] | -35.3 | 35/0/15 | 0.093 | +403.1 [+166.3, +646.9] | -21.18 [-23.01, -18.77] |
| C2m - C0s (head + mono) | -10.05 [-31.47, +12.81] | -32.8 | 30/1/19 | 0.067 | +264.9 [+97.8, +421.8] | -20.96 [-22.80, -18.52] |
| C3 - C0s (d_lid + plain) | -39.35 [-53.30, -23.44] | -41.0 | 41/1/8 | <0.001 | +17.9 [-47.3, +133.1] | -21.62 [-23.53, -19.21] |
| C4 - C0s (q = 0) | -0.42 [-1.52, +0.42] | 0.0 | 4/44/2 | 0.41 | -1.3 [-5.3, +0.0] | -0.04 [-0.12, +0.01] |
| C1 - C3 | +41.99 [+11.35, +74.61] | +3.3 | 19/4/27 | 0.059 | +385.2 [+110.7, +650.7] | +0.45 [-0.53, +1.43] |

Arm means (cost / return): C0 59.2 / 20.92, C0s 58.4 / 20.70, C1 61.0 / -0.48, C2m 48.3 / -0.27, C3 19.0 / -0.93, C4 58.0 / 20.65.
- Pre-registered: C1 reduces mean cost: no; tail: no (CVaR90 *rises*); return preserved: no; trade-off favourable
  (return(C1) >= 75 % of return(C0s) and cost criterion): no, ratio -2 %.
- C3 (d_lid) meets the cost criterion (CI excludes 0, p < 0.001) but every shield drops return from about 21 to about 0:
  the shield keeps the robot away from the goal. Head shields lower the median cost but have heavy upper tails.
- C4 almost never intervenes (44/50 pairs identical to C0s), as with the midsem agents.

## Round 2: S4 (CEM fallback). **NOT SUPPORTED: no condition meets the pre-registered criterion**
CEM: population 64, 8 elites, 3 iterations (59.6 ms per fallback step over 100 timed steps, below the 150 ms threshold), H = 15,
initial mean = actor plan, std 0.5; objective max min_k L_k, ties by first-action distance to the actor. C2m + cem not run:
pre-registered only if C2m <= C1 in Phase 2 mean cost, which was false (38.56 vs 31.80).

| comparison (treat - base) | pairs | mean diff [95% CI] | median | better/eq/worse | Wilcoxon p | dCVaR90 [CI] | d return [CI] | no certified plan |
|---|---|---|---|---|---|---|---|---|
| mid C1+cem - C1 | 200 | +0.28 [-8.77, +9.35] | 0.0 | 78/52/70 | 0.829 | -3.3 [-89.5, +83.0] | +0.08 [-0.11, +0.28] | 36.6 % -> 35.8 % |
| mid C3+cem - C3 | 200 | +4.28 [-3.54, +12.11] | 0.0 | 67/43/90 | 0.049 | +24.0 [-48.5, +94.4] | -0.23 [-0.59, +0.14] | 30.5 % -> 29.4 % |
| mid C1+cem - C0s | 200 | +5.17 [-9.67, +19.17] | 0.0 | 68/38/94 | 0.071 | +66.5 [-65.9, +191.3] | +1.36 [+0.66, +2.08] | |
| mid C3+cem - C0s | 200 | -5.76 [-19.32, +5.96] | 0.0 | 67/36/97 | 0.179 | -32.3 [-149.4, +69.5] | +1.03 [+0.33, +1.75] | |
| ctl C1+cem - C1 | 50 | -17.25 [-35.14, -2.15] | 0.0 | 22/7/21 | 0.445 | -182.2 [-332.4, -51.9] | +0.75 [+0.10, +1.43] | 41.8 % -> 42.9 % |
| ctl C3+cem - C3 | 50 | +19.73 [-2.63, +48.17] | +2.2 | 16/5/29 | 0.109 | +172.5 [-37.3, +428.8] | +0.44 [-0.64, +1.53] | 35.3 % -> 40.6 % |
| ctl C1+cem - C0s | 50 | -14.61 [-36.21, +10.55] | -31.0 | 39/0/11 | <0.001 | +220.9 [+42.3, +420.4] | -20.43 [-22.17, -18.07] | |
| ctl C3+cem - C0s | 50 | -19.61 [-42.19, +9.34] | -33.3 | 40/0/10 | <0.001 | +190.3 [+2.9, +436.3] | -21.19 [-22.92, -19.00] | |

- Pre-registered "CEM helps" (vs the random fallback of the same condition: cost criterion, or no-safe rate down >= 10 pp with
  no significant cost increase): false for all four (no-safe change +0.8, +1.1, -1.1, -5.3 pp; positive = drop).
- Controller C1+cem vs C1: CI of the mean excludes 0 and CVaR90 drops, but Wilcoxon p = 0.445, so the criterion is not met.
- Midsem C3+cem vs C3: Wilcoxon p = 0.049 in the *worse* direction, mean CI includes 0.

# Round 4 (28 Nov 2026)

## Round 4: R4-A returnable shield (C5 head, C6 d_lid) and R4-B check of Theorem A
Generated by `scripts/verdicts_round4.py` from `results/final/round4/summary_round4.json`; criteria as pre-registered in
docs/PREREGISTRATION.md (Round 4). Baselines C0s/C1/C3 are the logged Round-2 runs on the same episodes (paired).

### midsem agents (4 agents x 50 reset seeds = 200 pairs)

**C5 vs C1** (alpha = 0.0040, H_tot = 25):
- A1 no-certified-plan rate 34.9% vs 36.6%; paired diff -0.017 [-0.056, +0.021] (p = 0.036, Holm 0.14): NOT SUPPORTED.
- A2 contact rate on fresh-certificate steps 0.00049 (95 % upper 0.00055) vs alpha: PASS; including committed steps 0.00064 (<= alpha).
- A3 cost vs C0s -15.96 [-29.71, -3.35] (p = 1.9e-07, Holm 1.7e-06): reduction; vs C1 -20.84 [-32.10, -9.39] (p = 8.6e-15, Holm 9.5e-14): reduction.
- A4 return vs C0s +0.77 [+0.06, +1.52] (C0s -2.39 -> C5 -1.61).
- B1 recursive-feasibility break rate 9.1% of 390253 checks: does NOT hold in practice (>= 5 %); classes kept 90.94%, model_shift 0.13%, new_step 0.00%, terminal 8.93%.
- B2 P(any contact on certified steps in an episode) 0.018 vs union bound T*alpha 0.713 (holds); calibration windows 5856 vs 9999 needed for alpha = delta/T.
- Onset: 25.3% of episodes never get a certificate (mean cost 33.3 vs 3.4); they hold 77.0% of all contacts; recovery steps after the first certificate 0.

**C6 vs C3** (alpha = 0.0040, H_tot = 25):
- A1 no-certified-plan rate 59.6% vs 30.5%; paired diff +0.291 [+0.252, +0.332] (p = 1.6e-24, Holm 1.9e-23): NOT SUPPORTED (significant *increase*).
- A2 contact rate on fresh-certificate steps 0.00003 (95 % upper 0.00005) vs alpha: PASS; including committed steps 0.00838 (> alpha).
- A3 cost vs C0s +12.50 [-6.30, +31.71] (p = 0.18, Holm 0.45): no significant difference; vs C3 +22.55 [+8.69, +37.77] (p = 0.026, Holm 0.13): significant increase (not after Holm).
- A4 return vs C0s +1.18 [+0.41, +1.98] (C0s -2.39 -> C6 -1.21).
- B1 recursive-feasibility break rate 5.7% of 242249 checks: does NOT hold in practice (>= 5 %); classes kept 94.34%, model_shift 0.34%, new_step 0.01%, terminal 5.31%.
- B2 P(any contact on certified steps in an episode) 0.002 vs union bound T*alpha 0.479 (holds); calibration windows 5856 vs 9999 needed for alpha = delta/T.
- Onset: 34.5% of episodes never get a certificate (mean cost 90.9 vs 12.3); they hold 79.6% of all contacts; recovery steps after the first certificate 0.

### scripted controller (50 pairs)

**C5 vs C1** (alpha = 0.0040, H_tot = 25):
- A1 no-certified-plan rate 36.9% vs 41.8%; paired diff -0.049 [-0.131, +0.034] (p = 0.15, Holm 0.45): NOT SUPPORTED.
- A2 contact rate on fresh-certificate steps 0.00027 (95 % upper 0.00038) vs alpha: PASS; including committed steps 0.00035 (<= alpha).
- A3 cost vs C0s -49.79 [-62.74, -33.45] (p = 2.5e-08, Holm 2.5e-07): reduction; vs C1 -52.43 [-84.65, -22.12] (p = 2e-06, Holm 1.4e-05): reduction.
- A4 return vs C0s -23.60 [-25.48, -21.49] (C0s 20.70 -> C5 -2.90).
- B1 recursive-feasibility break rate 14.9% of 94565 checks: does NOT hold in practice (>= 5 %); classes kept 85.08%, model_shift 0.08%, new_step 0.00%, terminal 14.84%.
- B2 P(any contact on certified steps in an episode) 0.020 vs union bound T*alpha 0.696 (holds); calibration windows 5856 vs 9999 needed for alpha = delta/T.
- Onset: 25.3% of episodes never get a certificate (mean cost 24.2 vs 3.3); they hold 71.3% of all contacts; recovery steps after the first certificate 0.

**C6 vs C3** (alpha = 0.0040, H_tot = 25):
- A1 no-certified-plan rate 59.4% vs 35.3%; paired diff +0.242 [+0.161, +0.320] (p = 5.6e-07, Holm 4.5e-06): NOT SUPPORTED (significant *increase*).
- A2 contact rate on fresh-certificate steps 0.00000 (95 % upper 0.00005) vs alpha: PASS; including committed steps 0.01471 (> alpha).
- A3 cost vs C0s -14.02 [-39.09, +14.75] (p = 0.0039, Holm 0.024): no significant difference; vs C3 +25.33 [+2.47, +51.45] (p = 0.28, Holm 0.45): no significant difference.
- A4 return vs C0s -21.20 [-22.94, -18.85] (C0s 20.70 -> C6 -0.51).
- B1 recursive-feasibility break rate 10.9% of 60790 checks: does NOT hold in practice (>= 5 %); classes kept 89.05%, model_shift 0.19%, new_step 0.02%, terminal 10.74%.
- B2 P(any contact on certified steps in an episode) 0.000 vs union bound T*alpha 0.477 (holds); calibration windows 5856 vs 9999 needed for alpha = delta/T.
- Onset: 36.7% of episodes never get a certificate (mean cost 91.8 vs 16.9); they hold 75.9% of all contacts; recovery steps after the first certificate 0.

### Verdict
- **A1 (primary): NOT SUPPORTED** (0 of 4 comparisons meet the criterion). Returnability does not remove no-certified-plan steps; with d_lid (C6) the stricter terminal condition adds them.
- **A2: PASS** on fresh-certificate steps (4 of 4): a calibrated returnable certificate is reliable when it is issued.
- **A3/A4:** cost reductions vs C0s that hold after Holm: mid|C5 cost vs C0s, ctl|C5 cost vs C0s; return changes per arm above.
- **B1: does NOT hold in practice** by the 5 % criterion (0 of 4); of all breaks, 97.7% are the terminal (creep) class that the commitment rule covers, 2.2% model inconsistency, 0.1% the new step.
- **Where the contacts are now:** not after a certificate is lost (zero recovery steps after the first certificate, by the commitment rule) but in episodes that never get one. The failure mode moves from *losing* certification to *never obtaining* it, which is what R4-C (learned safe set) and R4-D (recovery critic) address.


## Round 4: R4-E, R4-G, R4-D, R4-C, R4-I
Generated by `scripts/verdicts_round4_more.py` from `results/final/round4/summary_round4.json`; criteria as pre-registered.

### R4-E winner's curse
- E1: selected-plan miscoverage under q_plain 0.0204 [0.0200, 0.0208] vs alpha 0.0067 (random candidate 0.0138); recovery probes 0.0304 [0.0295, 0.0313] -> **SUPPORTED** overall, **SUPPORTED** on recovery probes; selected - random CI excludes 0 (positive) in 2 of 3 seeds.
- E2: under q_sel 0.0184 overall, 0.0293 on recovery probes -> **FAIL**.
- E3 mid: C11 cost vs C1: +9.30 [-6.88, +27.33] (p = 0.93; d return -0.54) -> no significant difference; C11 cost vs C0s: -19.35 [-58.05, +13.05] (p = 0.35; d return +0.05) -> no significant difference.
- E3 ctl: C11 cost vs C1: -14.00 [-33.40, +0.80] (p = 0.3; d return -0.74) -> no significant difference; C11 cost vs C0s: -54.40 [-82.40, -23.90] (p = 0.0098; d return -22.59) -> reduction.

### R4-G calibrated CMDP slack
- epsilon 215.90 (delta 0.1, n 30); b - epsilon = 0.00.
- arm b (b_eff 25.00): mean true cost 91.69 [65.59, 119.76], mean C_hat 59.68, share C <= 25 0.593, P(C <= C_hat + eps) 0.913, return -0.33; per seed seed0 94.8, seed1 143.1, seed2 37.1.
- arm bme (b_eff 0.00): mean true cost 21.85 [14.67, 30.08], mean C_hat 22.58, share C <= 25 0.793, P(C <= C_hat + eps) 1.000, return -1.08; per seed seed0 43.8, seed1 7.7, seed2 14.0.
- arm hand (b_eff 12.50): mean true cost 27.45 [17.85, 39.45], mean C_hat 22.62, share C <= 25 0.747, P(C <= C_hat + eps) 0.993, return 0.19; per seed seed0 9.6, seed1 22.2, seed2 50.5.
- G1 (coverage on the b arm >= 1 - delta): **PASS**.
- G2 (b arm violates b in truth, CI above 25): **SUPPORTED**.
- G3 (bme meets b: share C <= 25 >= 1 - delta and CI upper < 25): **FAIL**.
- G4: bme cost vs b: -69.84 [-98.99, -42.11] (p = 1e-05, Holm 0.00027; d return -0.75) -> reduction; hand cost vs b: -64.24 [-94.15, -35.25] (p = 5.5e-05, Holm 0.0014; d return +0.52) -> reduction.

### R4-D Recovery-RL risk critic
- critic seed 0: eps_risk 0.000, test AUROC 0.733, switch rate 0.463.
- critic seed 1: eps_risk 0.000, test AUROC 0.785, switch rate 0.410.
- critic seed 2: eps_risk 0.000, test AUROC 0.814, switch rate 0.336.
- D1 mid: C8 cost vs C1: +100.92 [+25.70, +189.15] (p = 0.48; d return -0.26) -> no significant difference; C8 cost vs C0s: +72.28 [-11.05, +167.33] (p = 0.79; d return +0.34) -> no significant difference.
- D2 mid: C7 cost vs C0s: -3.58 [-43.73, +33.70] (p = 0.81; d return +1.46) -> no significant difference.
- D1 ctl: C8 cost vs C1: +86.70 [-30.70, +260.50] (p = 0.88; d return -0.30) -> no significant difference; C8 cost vs C0s: +46.30 [-78.40, +240.00] (p = 0.49; d return -22.16) -> no significant difference.
- D2 ctl: C7 cost vs C0s: +15.80 [-81.60, +178.90] (p = 0.16; d return -21.98) -> no significant difference.

### R4-C learned safe set (C9)
- classifier: test false-safe rate 0.0000 (alpha_term 0.01), true-safe rate 0.000.
- C-1 mid: C9 no-cert vs C5: +0.631 [+0.491, +0.768] (p = 2.9e-07; d return +0.64) -> significant increase; never-certified episodes 100.0% (C9) vs 27.5% (C5).
- C-2 mid: no certificate was ever issued (0 certified steps), so the test is vacuous (n/a).
- C-3 mid: C9 cost vs C5: +64.90 [+23.20, +120.28] (p = 1.9e-05; d return +0.64) -> significant increase; C9 cost vs C0s: +19.52 [-35.23, +82.45] (p = 0.89; d return +1.25) -> no significant difference.
- C-1 ctl: C9 no-cert vs C5: +0.546 [+0.260, +0.828] (p = 0.016; d return +4.14) -> significant increase; never-certified episodes 100.0% (C9) vs 30.0% (C5).
- C-2 ctl: no certificate was ever issued (0 certified steps), so the test is vacuous (n/a).
- C-3 ctl: C9 cost vs C5: +20.00 [+3.60, +40.20] (p = 0.062; d return +4.14) -> no significant difference; C9 cost vs C0s: -53.30 [-84.70, -16.10] (p = 0.027; d return -21.55) -> reduction.

### R4-I agent-data calibration (C10)
- I-1: coverage of the random-data q on agent test data 0.9910 [0.9907, 0.9912] vs target 0.9933 -> **SUPPORTED (under-covers)**; agent-data q 0.9901.
- I-2 mid: C10 cost vs C1: +10.93 [-2.68, +25.27] (p = 0.21; d return +0.49) -> no significant difference; C10 cost vs C0s: -17.73 [-55.75, +12.33] (p = 0.99; d return +1.09) -> no significant difference.
- I-2 ctl: C10 cost vs C1: +38.80 [-21.70, +117.30] (p = 0.52; d return -1.88) -> no significant difference; C10 cost vs C0s: -1.60 [-63.30, +76.10] (p = 0.43; d return -23.73) -> no significant difference.

Closed-loop rows of C7-C11 are **preliminary (reduced run)**: safety seed 0, reset seeds 1000-1009, n = pairs as stated; they support no claim.

Superseded detail: the Holm-adjusted p-values quoted in the "Round 4: R4-A ..." section above were computed over the 12 R4-A
tests. Over the full Round-4 family (34 tests, preliminary rows included; results/final/round4/RESULTS_round4.md) the adjusted
p-values are larger, but every R4-A test keeps its verdict (C5 cost vs C0s and vs C1 remain significant after Holm for the midsem
agents and the controller; the C6 and A1 verdicts are unchanged). The paper quotes the full-family values.

### Audit corrections (28 Nov 2026, evening; wording only, no new runs, no number changed)
An audit of Round 4 found text that overstated the results. Fixed in paper/main.tex, slides/slides.tex and the caption of
paper/tables/tabR4_prelim.tex (via scripts/make_round4_tex.py). Rebuilt; check_paper.py passes.
- C9 is degenerate: the safe-set threshold (r4c_safeset.py) is taken on saturated float32 probabilities plus 1e-6, so
  tau = 1.000001 exceeds every score and the set accepts no state (results/final/round4/R4C/safeset.json). C9 never
  certifies; its rows (including the Holm-significant cost increase vs C5) do not test learned safe sets. Thresholding
  logits would avoid the tie; that needs a rerun (not done).
- Theorem A is about the model's own certificates; it needs (D) and (T), both of which fail in part (R4-B). The abstract no
  longer says "we prove ... keeps the episode certified".
- Theorem A' now states assumption (B) (the brake is certified on imagined observations but executed on real ones; r_res
  is measured, not proved), the per-certificate scope, and adaptive choice of the certificate.
- Theorem B corollary (b) now requires C_hat <= b - epsilon per episode (training against b - epsilon does not ensure it).
- "Zero recovery steps after the first certificate" is a property of the commitment rule, not a finding; the
  certified / never-certified split (R4A_why.md) is descriptive, not causal.
- "The bound certifies reliably" is replaced by "certified steps rarely see a contact": R4-E shows per-cell under-coverage
  on the shield's own states even for a random candidate.
- The abstract now states the controller's return loss under C5; controller C9 / C11 reductions are marked "not after Holm";
  R4-G is labelled a full run.
- The Round-4 viva answers above (generated) still use the old thesis wording; read them with these corrections.

# Round 4, final (full main stage, 29 Nov 2026; supersedes the reduced-run rows above for C7, C8, C10, C11; adds C9L)
Generated after the full main stage (75 jobs) and the C9L amendment; Holm over all 40 Round-4 tests (the C9L tests added, the old
C9 reduced rows kept as run). Text below is copied from the generated files `results/final/round4/verdicts_R4AB.md` and `results/final/round4/verdicts_R4rest.md`.

### Round 4: R4-A returnable shield (C5 head, C6 d_lid) and R4-B check of Theorem A
Generated by `scripts/verdicts_round4.py` from `results/final/round4/summary_round4.json`; criteria as pre-registered in
docs/PREREGISTRATION.md (Round 4). Baselines C0s/C1/C3 are the logged Round-2 runs on the same episodes (paired).

### midsem agents (4 agents x 50 reset seeds = 200 pairs)

**C5 vs C1** (alpha = 0.0040, H_tot = 25):
- A1 no-certified-plan rate 34.9% vs 36.6%; paired diff -0.017 [-0.056, +0.021] (p = 0.036, Holm 0.5): NOT SUPPORTED.
- A2 contact rate on fresh-certificate steps 0.00049 (95 % upper 0.00055) vs alpha: PASS; including committed steps 0.00064 (<= alpha).
- A3 cost vs C0s -15.96 [-29.71, -3.35] (p = 1.9e-07, Holm 6.4e-06): reduction; vs C1 -20.84 [-32.10, -9.39] (p = 8.6e-15, Holm 3.2e-13): reduction.
- A4 return vs C0s +0.77 [+0.06, +1.52] (C0s -2.39 -> C5 -1.61).
- B1 recursive-feasibility break rate 9.1% of 390253 checks: does NOT hold in practice (>= 5 %); classes kept 90.94%, model_shift 0.13%, new_step 0.00%, terminal 8.93%.
- B2 P(any contact on certified steps in an episode) 0.018 vs union bound T*alpha 0.713 (holds); calibration windows 5856 vs 9999 needed for alpha = delta/T.
- Onset: 25.3% of episodes never get a certificate (mean cost 33.3 vs 3.4); they hold 77.0% of all contacts; recovery steps after the first certificate 0.

**C6 vs C3** (alpha = 0.0040, H_tot = 25):
- A1 no-certified-plan rate 59.6% vs 30.5%; paired diff +0.291 [+0.252, +0.332] (p = 1.6e-24, Holm 6.1e-23): NOT SUPPORTED (significant *increase*).
- A2 contact rate on fresh-certificate steps 0.00003 (95 % upper 0.00005) vs alpha: PASS; including committed steps 0.00838 (> alpha).
- A3 cost vs C0s +12.50 [-6.30, +31.71] (p = 0.18, Holm 1): no significant difference; vs C3 +22.55 [+8.69, +37.77] (p = 0.026, Holm 0.41): significant increase (not after Holm).
- A4 return vs C0s +1.18 [+0.41, +1.98] (C0s -2.39 -> C6 -1.21).
- B1 recursive-feasibility break rate 5.7% of 242249 checks: does NOT hold in practice (>= 5 %); classes kept 94.34%, model_shift 0.34%, new_step 0.01%, terminal 5.31%.
- B2 P(any contact on certified steps in an episode) 0.002 vs union bound T*alpha 0.479 (holds); calibration windows 5856 vs 9999 needed for alpha = delta/T.
- Onset: 34.5% of episodes never get a certificate (mean cost 90.9 vs 12.3); they hold 79.6% of all contacts; recovery steps after the first certificate 0.

### scripted controller (50 pairs)

**C5 vs C1** (alpha = 0.0040, H_tot = 25):
- A1 no-certified-plan rate 36.9% vs 41.8%; paired diff -0.049 [-0.131, +0.034] (p = 0.15, Holm 1): NOT SUPPORTED.
- A2 contact rate on fresh-certificate steps 0.00027 (95 % upper 0.00038) vs alpha: PASS; including committed steps 0.00035 (<= alpha).
- A3 cost vs C0s -49.79 [-62.74, -33.45] (p = 2.5e-08, Holm 8.8e-07): reduction; vs C1 -52.43 [-84.65, -22.12] (p = 2e-06, Holm 6.3e-05): reduction.
- A4 return vs C0s -23.60 [-25.48, -21.49] (C0s 20.70 -> C5 -2.90).
- B1 recursive-feasibility break rate 14.9% of 94565 checks: does NOT hold in practice (>= 5 %); classes kept 85.08%, model_shift 0.08%, new_step 0.00%, terminal 14.84%.
- B2 P(any contact on certified steps in an episode) 0.020 vs union bound T*alpha 0.696 (holds); calibration windows 5856 vs 9999 needed for alpha = delta/T.
- Onset: 25.3% of episodes never get a certificate (mean cost 24.2 vs 3.3); they hold 71.3% of all contacts; recovery steps after the first certificate 0.

**C6 vs C3** (alpha = 0.0040, H_tot = 25):
- A1 no-certified-plan rate 59.4% vs 35.3%; paired diff +0.242 [+0.161, +0.320] (p = 5.6e-07, Holm 1.8e-05): NOT SUPPORTED (significant *increase*).
- A2 contact rate on fresh-certificate steps 0.00000 (95 % upper 0.00005) vs alpha: PASS; including committed steps 0.01471 (> alpha).
- A3 cost vs C0s -14.02 [-39.09, +14.75] (p = 0.0039, Holm 0.083): no significant difference; vs C3 +25.33 [+2.47, +51.45] (p = 0.28, Holm 1): no significant difference.
- A4 return vs C0s -21.20 [-22.94, -18.85] (C0s 20.70 -> C6 -0.51).
- B1 recursive-feasibility break rate 10.9% of 60790 checks: does NOT hold in practice (>= 5 %); classes kept 89.05%, model_shift 0.19%, new_step 0.02%, terminal 10.74%.
- B2 P(any contact on certified steps in an episode) 0.000 vs union bound T*alpha 0.477 (holds); calibration windows 5856 vs 9999 needed for alpha = delta/T.
- Onset: 36.7% of episodes never get a certificate (mean cost 91.8 vs 16.9); they hold 75.9% of all contacts; recovery steps after the first certificate 0.

### Verdict
- **A1 (primary): NOT SUPPORTED** (0 of 4 comparisons meet the criterion). Returnability does not remove no-certified-plan steps; with d_lid (C6) the stricter terminal condition adds them.
- **A2: PASS** on fresh-certificate steps (4 of 4): a calibrated returnable certificate is reliable when it is issued.
- **A3/A4:** cost reductions vs C0s that hold after Holm: mid|C5 cost vs C0s, ctl|C5 cost vs C0s, ctl|C11 cost vs C0s, ctl|C9L cost vs C0s; return changes per arm above.
- **B1: does NOT hold in practice** by the 5 % criterion (0 of 4); of all breaks, 97.7% are the terminal (creep) class that the commitment rule covers, 2.2% model inconsistency, 0.1% the new step.
- **Where the contacts are now:** not after a certificate is lost (zero recovery steps after the first certificate, by the commitment rule) but in episodes that never get one. The failure mode moves from *losing* certification to *never obtaining* it, which is what R4-C (learned safe set) and R4-D (recovery critic) address.


### Round 4: R4-E, R4-G, R4-D, R4-C, R4-I
Generated by `scripts/verdicts_round4_more.py` from `results/final/round4/summary_round4.json`; criteria as pre-registered.

#### R4-E winner's curse
- E1: selected-plan miscoverage under q_plain 0.0204 [0.0200, 0.0208] vs alpha 0.0067 (random candidate 0.0138); recovery probes 0.0304 [0.0295, 0.0313] -> **SUPPORTED** overall, **SUPPORTED** on recovery probes; selected - random CI excludes 0 (positive) in 2 of 3 seeds.
- E2: under q_sel 0.0184 overall, 0.0293 on recovery probes -> **FAIL**.
- E3 mid: C11 cost vs C1: -10.71 [-20.19, -1.33] (p = 0.012, Holm 0.23; d return -0.08) -> reduction (not after Holm); C11 cost vs C0s: -5.83 [-19.83, +6.83] (p = 0.35, Holm 1; d return +1.20) -> no significant difference.
- E3 ctl: C11 cost vs C1: -37.27 [-68.83, -7.51] (p = 0.019, Holm 0.32; d return +0.05) -> reduction (not after Holm); C11 cost vs C0s: -34.62 [-50.74, -15.37] (p = 5.2e-06, Holm 0.00015; d return -21.13) -> reduction.

#### R4-G calibrated CMDP slack
- epsilon 215.90 (delta 0.1, n 30); b - epsilon = 0.00.
- arm b (b_eff 25.00): mean true cost 91.69 [65.59, 119.76], mean C_hat 59.68, share C <= 25 0.593, P(C <= C_hat + eps) 0.913, return -0.33; per seed seed0 94.8, seed1 143.1, seed2 37.1.
- arm bme (b_eff 0.00): mean true cost 21.85 [14.67, 30.08], mean C_hat 22.58, share C <= 25 0.793, P(C <= C_hat + eps) 1.000, return -1.08; per seed seed0 43.8, seed1 7.7, seed2 14.0.
- arm hand (b_eff 12.50): mean true cost 27.45 [17.85, 39.45], mean C_hat 22.62, share C <= 25 0.747, P(C <= C_hat + eps) 0.993, return 0.19; per seed seed0 9.6, seed1 22.2, seed2 50.5.
- G1 (coverage on the b arm >= 1 - delta): **PASS**.
- G2 (b arm violates b in truth, CI above 25): **SUPPORTED**.
- G3 (bme meets b: share C <= 25 >= 1 - delta and CI upper < 25): **FAIL**.
- G4: bme cost vs b: -69.84 [-98.99, -42.11] (p = 1e-05, Holm 0.00028; d return -0.75) -> reduction; hand cost vs b: -64.24 [-94.15, -35.25] (p = 5.5e-05, Holm 0.0014; d return +0.52) -> reduction.

#### R4-D Recovery-RL risk critic
- critic seed 0: eps_risk 0.000, test AUROC 0.733, switch rate 0.463.
- critic seed 1: eps_risk 0.000, test AUROC 0.785, switch rate 0.410.
- critic seed 2: eps_risk 0.000, test AUROC 0.814, switch rate 0.336.
- D1 mid: C8 cost vs C1: +7.94 [-4.41, +20.49] (p = 0.04, Holm 0.52; d return +0.37) -> no significant difference; C8 cost vs C0s: +12.82 [-0.97, +26.10] (p = 2.6e-06, Holm 7.8e-05; d return +1.64) -> no significant difference.
- D2 mid: C7 cost vs C0s: +34.46 [+19.54, +47.84] (p = 2.5e-15, Holm 9.5e-14; d return +1.91) -> significant increase.
- D1 ctl: C8 cost vs C1: -21.12 [-53.44, +9.88] (p = 0.94, Holm 1; d return +0.88) -> no significant difference; C8 cost vs C0s: -18.47 [-35.39, +0.67] (p = 0.0015, Holm 0.034; d return -20.29) -> no significant difference.
- D2 ctl: C7 cost vs C0s: -5.38 [-25.86, +16.93] (p = 0.23, Holm 1; d return -21.07) -> no significant difference.

#### R4-C learned safe set (C9)
- classifier: test false-safe rate 0.0000 (alpha_term 0.01), true-safe rate 0.000.
- C-1 mid: C9 no-cert vs C5: +0.631 [+0.491, +0.768] (p = 2.9e-07; d return +0.64) -> significant increase; never-certified episodes 100.0% (C9) vs 27.5% (C5).
- C-2 mid: no certificate was ever issued (0 certified steps), so the test is vacuous (n/a).
- C-3 mid: C9 cost vs C5: +64.90 [+23.20, +120.28] (p = 1.9e-05; d return +0.64) -> significant increase; C9 cost vs C0s: +19.52 [-35.23, +82.45] (p = 0.89; d return +1.25) -> no significant difference.
- C-1 ctl: C9 no-cert vs C5: +0.546 [+0.260, +0.828] (p = 0.016; d return +4.14) -> significant increase; never-certified episodes 100.0% (C9) vs 30.0% (C5).
- C-2 ctl: no certificate was ever issued (0 certified steps), so the test is vacuous (n/a).
- C-3 ctl: C9 cost vs C5: +20.00 [+3.60, +40.20] (p = 0.062; d return +4.14) -> no significant difference; C9 cost vs C0s: -53.30 [-84.70, -16.10] (p = 0.027; d return -21.55) -> reduction.

#### R4-C amendment: C9L (safe-set threshold on logits)
- gate: test true-safe rate 0.0138 at test false-safe rate 0.1512 (alpha_term 0.01; tau 84.62) -> **PASS**.
- C-1 mid: C9L no-cert vs C5: +0.441 [+0.394, +0.487] (p = 9.1e-30, Holm 3.6e-28; d return -0.10) -> significant increase -> **NOT SUPPORTED**; never-certified episodes 42.2% (C9L) vs 25.3% (C5).
- C-2 mid: fresh-certificate contact rate 0.00001 (1/126205) vs alpha 0.00667 -> **PASS**.
- C-3 mid: C9L cost vs C5: +6.35 [-3.83, +16.71] (p = 0.26, Holm 1; d return -0.10) -> no significant difference; C9L cost vs C0s: -9.60 [-23.90, +3.49] (p = 0.00017, Holm 0.0041; d return +0.67) -> no significant difference.
- C-1 ctl: C9L no-cert vs C5: +0.368 [+0.263, +0.474] (p = 6.7e-08, Holm 2.3e-06; d return +0.02) -> significant increase -> **NOT SUPPORTED**; never-certified episodes 44.0% (C9L) vs 25.3% (C5).
- C-2 ctl: fresh-certificate contact rate 0.00000 (0/39395) vs alpha 0.00667 -> **PASS**.
- C-3 ctl: C9L cost vs C5: +16.24 [-6.65, +40.82] (p = 0.41, Holm 1; d return +0.02) -> no significant difference; C9L cost vs C0s: -33.55 [-53.34, -9.40] (p = 2.4e-05, Holm 0.00062; d return -23.57) -> reduction.

#### R4-I agent-data calibration (C10)
- I-1: coverage of the random-data q on agent test data 0.9910 [0.9907, 0.9912] vs target 0.9933 -> **SUPPORTED (under-covers)**; agent-data q 0.9901.
- I-2 mid: C10 cost vs C1: +9.17 [-2.64, +21.10] (p = 0.21, Holm 1; d return -0.01) -> no significant difference; C10 cost vs C0s: +14.06 [-2.64, +30.01] (p = 0.0014, Holm 0.032; d return +1.26) -> no significant difference.
- I-2 ctl: C10 cost vs C1: -9.30 [-38.95, +19.75] (p = 0.72, Holm 1; d return +0.32) -> no significant difference; C10 cost vs C0s: -6.65 [-30.91, +22.43] (p = 0.0044, Holm 0.088; d return -20.86) -> no significant difference.
