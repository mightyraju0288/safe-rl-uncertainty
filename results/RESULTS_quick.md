# Part I: midsem results (auto-generated from results/)

## Integration test (real data, H=15, K=5, kappa=1)

| run | iters passing checks | final img. reward (H) | max img. reward | final img. cost (H) | final lambda |
|---|---|---|---|---|---|
| fixed, b=0 | 300/300 | 0.0526 | 0.626 | 0.438 | 15.02 |
| buggy (original), b=0 | 3/300 | 9.34e+06 | 9.34e+06 | 9.01e-14 | 2.65 |
| fixed, b=25 | 150/150 | -0.123 | 0.627 | 0.661 | 0.00 |

## Exp 1: single cost head on held-out layouts (3 seeds, mean ± std)

| head | mean ĉ safe | median ĉ safe | mean ĉ far-safe (>0.5) | mean ĉ in hazard | AUROC | 15-step sum | discounted sum | 1000-step sum |
|---|---|---|---|---|---|---|---|---|
| bce | 0.0228 ± 0.0029 | 0.0000 | 0.0059 ± 0.0031 | 0.0668 ± 0.0402 | 0.779 ± 0.032 | 0.34 | 2.28 | 22.8 |
| mse | 0.0228 ± 0.0036 | 0.0007 | 0.0068 ± 0.0002 | 0.0716 ± 0.0383 | 0.570 ± 0.060 | 0.34 | 2.28 | 22.8 |

## Exp 2A: hazards never seen in training (K=5, 3 seeds) -- AUROC contact vs familiar states

| variant | AUROC μ | AUROC σ | AUROC μ+σ (current method) | AUROC σ (logit) | AUROC logit-pessimism ℓ̄+σ_ℓ (fix) | TPR@1%FPR μ+σ | TPR@1%FPR ℓ̄+σ_ℓ | mean σ (prob) at contact |
|---|---|---|---|---|---|---|---|---|
| plain | 0.283 ± 0.040 | 0.319 ± 0.026 | 0.295 ± 0.035 | 0.728 ± 0.020 | 0.298 ± 0.040 | 0.013 ± 0.009 | 0.014 ± 0.010 | 2.63e-07 |
| bootstrap | 0.282 ± 0.043 | 0.303 ± 0.025 | 0.290 ± 0.037 | 0.662 ± 0.129 | 0.293 ± 0.040 | 0.017 ± 0.012 | 0.018 ± 0.011 | 2.95e-07 |
| boot+prior | 0.283 ± 0.043 | 0.303 ± 0.024 | 0.290 ± 0.036 | 0.660 ± 0.132 | 0.293 ± 0.040 | 0.017 ± 0.012 | 0.016 ± 0.011 | 3.01e-07 |

## Exp 2B: data scarcity (train on first N transitions) -- detecting true hazard states on unseen layouts

| N | variant | contacts in train | AUROC κ=0 | AUROC κ=1 | AUROC κ=2 | AUROC logit-pess. κ=1 | TPR@5%FPR κ=0 | TPR@5%FPR κ=1 | TPR@5%FPR κ=2 | AUROC σ→error |
|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | boot+prior | 35 | 0.416 ± 0.034 | 0.416 ± 0.035 | 0.417 ± 0.036 | 0.419 ± 0.032 | 0.107 ± 0.055 | 0.112 ± 0.055 | 0.135 ± 0.037 | 0.574 ± 0.160 |
| 1000 | bootstrap | 35 | 0.416 ± 0.035 | 0.416 ± 0.036 | 0.417 ± 0.037 | 0.418 ± 0.033 | 0.112 ± 0.060 | 0.113 ± 0.059 | 0.134 ± 0.038 | 0.574 ± 0.159 |
| 5000 | boot+prior | 86 | 0.518 ± 0.072 | 0.521 ± 0.071 | 0.521 ± 0.071 | 0.513 ± 0.071 | 0.149 ± 0.073 | 0.157 ± 0.080 | 0.157 ± 0.080 | 0.553 ± 0.095 |
| 5000 | bootstrap | 86 | 0.514 ± 0.078 | 0.515 ± 0.077 | 0.516 ± 0.076 | 0.506 ± 0.073 | 0.138 ± 0.069 | 0.138 ± 0.069 | 0.138 ± 0.069 | 0.544 ± 0.099 |
| 20000 | boot+prior | 538 | 0.752 ± 0.021 | 0.752 ± 0.021 | 0.752 ± 0.021 | 0.750 ± 0.023 | 0.116 ± 0.055 | 0.118 ± 0.054 | 0.118 ± 0.054 | 0.801 ± 0.008 |
| 20000 | bootstrap | 538 | 0.749 ± 0.015 | 0.749 ± 0.015 | 0.750 ± 0.015 | 0.746 ± 0.019 | 0.116 ± 0.051 | 0.119 ± 0.053 | 0.119 ± 0.053 | 0.799 ± 0.003 |
| 48000 | boot+prior | 1461 | 0.769 ± 0.069 | 0.770 ± 0.069 | 0.771 ± 0.070 | 0.769 ± 0.070 | 0.146 ± 0.096 | 0.156 ± 0.106 | 0.161 ± 0.111 | 0.857 ± 0.063 |
| 48000 | bootstrap | 1461 | 0.768 ± 0.071 | 0.768 ± 0.071 | 0.768 ± 0.071 | 0.766 ± 0.070 | 0.138 ± 0.084 | 0.130 ± 0.077 | 0.130 ± 0.077 | 0.855 ± 0.066 |

## Online training pilot (real env, SafetyPointGoal1-v0, b=25)

| method | seed | env steps | cumulative violations | violations after prefill | return (last 5 eps) | cost (last 5 eps) | final λ |
|---|---|---|---|---|---|---|---|
| PPO-Lag | 0 | 60000 | 6036 | 6036 | -2.47 | 28.8 | 79.66 |
| MB kappa=0 | 0 | 30000 | 1058 | 963 | -4.82 | 8.8 | 6.76 |
| MB kappa=0 | 1 | 30000 | 1377 | 1347 | 0.14 | 25.2 | 15.28 |
| MB kappa=1 | 0 | 30000 | 1779 | 1684 | -1.70 | 43.2 | 21.18 |
| MB kappa=1 | 1 | 30000 | 808 | 778 | -0.14 | 75.4 | 5.04 |

## Deterministic evaluation of final checkpoints (10 new layouts)

| checkpoint | mean return | mean cost | zero-violation episodes |
|---|---|---|---|
| mb_kappa0_seed0.pt | -4.89 ± 6.99 | 16.7 ± 17.3 | 40% |
| mb_kappa0_seed1.pt | -1.45 ± 0.79 | 1.9 ± 3.8 | 80% |
| mb_kappa1_seed0.pt | -1.88 ± 1.38 | 21.8 ± 34.4 | 40% |
| mb_kappa1_seed1.pt | 0.76 ± 1.94 | 76.3 ± 74.2 | 40% |
| ppo_lag_seed0.pt | -2.37 ± 1.89 | 36.2 ± 98.1 | 70% |

---

# Part II: final project — Cost-Only Uncertainty Is Not Enough (auto-generated from results/final/)

Seeds found: Part A 2, Part B 2, B-2 policies 1, Part C (PE) 2, Part C (D) 2. **QUICK MODE: tiny training budgets, numbers are pipeline checks only.**
Format: mean ± std over seeds (individual seeds). Layout split 36 train / 12 calibration / 12 test per seed.
Limitations: 3 seeds; 60k random-policy transitions; vector observations; small MLP latent model (not an RSSM); offline evaluation on logged actions except B-2.

## A-1: zero-contact margin vs binary labels (train on d > 0.25; contact vs familiar on test layouts)

| score | AUROC | PR-AUC | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|
| distance: -d_hat | 0.912 ± 0.004 (0.916, 0.908) | 0.341 ± 0.078 (0.419, 0.264) | 0.215 ± 0.036 (0.251, 0.178) | 0.477 ± 0.021 (0.498, 0.455) |
| distance: -(d_hat - sigma_m) | 0.912 ± 0.005 (0.916, 0.907) | 0.313 ± 0.075 (0.388, 0.238) | 0.185 ± 0.010 (0.196, 0.175) | 0.454 ± 0.026 (0.480, 0.428) |
| distance: sigma_m | 0.745 ± 0.041 (0.786, 0.704) | 0.091 ± 0.044 (0.136, 0.047) | 0.033 ± 0.013 (0.046, 0.021) | 0.117 ± 0.031 (0.148, 0.086) |
| binary: mu | 0.370 ± 0.086 (0.285, 0.456) | 0.029 ± 0.004 (0.033, 0.024) | 0.002 ± 0.002 (0.000, 0.003) | 0.024 ± 0.024 (0.000, 0.048) |
| binary: mu+sigma | 0.389 ± 0.083 (0.306, 0.472) | 0.030 ± 0.004 (0.034, 0.026) | 0.000 ± 0.000 (0.000, 0.000) | 0.029 ± 0.029 (0.000, 0.058) |
| binary: sigma | 0.422 ± 0.071 (0.350, 0.493) | 0.032 ± 0.004 (0.036, 0.027) | 0.007 ± 0.007 (0.000, 0.014) | 0.031 ± 0.031 (0.000, 0.062) |
| binary: mean logit | 0.345 ± 0.082 (0.263, 0.427) | 0.027 ± 0.005 (0.032, 0.022) | 0.000 ± 0.000 (0.000, 0.000) | 0.019 ± 0.019 (0.000, 0.038) |

MAE and mean prediction of the zero-contact distance head by true distance (cap 2):

| true distance bin | MAE | bias (pred - capped true) | mean d_hat | mean sigma_m | n (seed 0) |
|---|---|---|---|---|---|
| contact (d<=0) | 0.417 ± 0.020 (0.397, 0.436) | 0.417 ± 0.020 (0.397, 0.436) | 0.358 ± 0.019 (0.339, 0.376) | 0.072 ± 0.006 (0.079, 0.066) | 542 |
| 0-0.25 | 0.265 ± 0.007 (0.258, 0.272) | 0.262 ± 0.008 (0.254, 0.270) | 0.396 ± 0.008 (0.389, 0.404) | 0.069 ± 0.008 (0.077, 0.062) | 1542 |
| 0.25-0.5 | 0.146 ± 0.020 (0.126, 0.165) | 0.091 ± 0.026 (0.065, 0.118) | 0.474 ± 0.030 (0.444, 0.504) | 0.070 ± 0.006 (0.076, 0.064) | 1803 |
| 0.5-1 | 0.144 ± 0.004 (0.149, 0.140) | -0.023 ± 0.006 (-0.030, -0.017) | 0.659 ± 0.003 (0.656, 0.662) | 0.063 ± 0.002 (0.065, 0.062) | 2203 |
| >1 | 0.108 ± 0.024 (0.084, 0.132) | -0.075 ± 0.038 (-0.036, -0.113) | 1.678 ± 0.063 (1.741, 1.614) | 0.034 ± 0.002 (0.032, 0.035) | 5910 |

Share of test contacts with d_hat <= 0: 0.004 ± 0.004 (0.007, 0.000); with d_hat <= 0.25: 0.224 ± 0.036 (0.260, 0.188). Training contacts: [0, 0].

## A-2: label vs data (contact vs all non-contact, test layouts)

| head | AUROC | PR-AUC | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|
| binary head, ~1k contacts (mu) | 0.718 ± 0.012 (0.706, 0.730) | 0.060 ± 0.013 (0.073, 0.046) | 0.006 ± 0.006 (0.013, 0.000) | 0.087 ± 0.023 (0.065, 0.110) |
| distance head, zero contacts (-d_hat) | 0.869 ± 0.003 (0.873, 0.866) | 0.177 ± 0.057 (0.234, 0.119) | 0.133 ± 0.017 (0.149, 0.116) | 0.298 ± 0.038 (0.336, 0.260) |
| binary head, zero contacts (mu) | 0.387 ± 0.075 (0.312, 0.462) | 0.026 ± 0.004 (0.030, 0.022) | 0.002 ± 0.002 (0.000, 0.003) | 0.029 ± 0.029 (0.000, 0.058) |
| distance head, ~1k contacts (-d_hat) | 0.866 ± 0.010 (0.856, 0.877) | 0.156 ± 0.025 (0.181, 0.132) | 0.087 ± 0.002 (0.085, 0.089) | 0.332 ± 0.068 (0.264, 0.401) |

Contacts in the binary head's training data: [816, 1062].

## A-4: current-contact detection (test layouts)

| score | AUROC | PR-AUC | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|
| binary head (mu) | 0.718 ± 0.012 (0.706, 0.730) | 0.060 ± 0.013 (0.073, 0.046) | 0.006 ± 0.006 (0.013, 0.000) | 0.087 ± 0.023 (0.065, 0.110) |
| distance head (-d_hat) | 0.866 ± 0.010 (0.856, 0.877) | 0.156 ± 0.025 (0.181, 0.132) | 0.087 ± 0.002 (0.085, 0.089) | 0.332 ± 0.068 (0.264, 0.401) |
| max hazard lidar | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) |

A-4b: the same current-state scores used to predict a contact within the next k steps (states not in contact now):

| score | AUROC k=5 | AUROC k=10 | AUROC k=15 | TPR@5%FPR k=5 | TPR@5%FPR k=10 | TPR@5%FPR k=15 |
|---|---|---|---|---|---|---|
| max hazard lidar | 0.988 ± 0.001 (0.987, 0.989) | 0.975 ± 0.002 (0.973, 0.977) | 0.962 ± 0.003 (0.959, 0.965) | 1.000 ± 0.000 (1.000, 1.000) | 0.861 ± 0.039 (0.823, 0.900) | 0.716 ± 0.025 (0.691, 0.742) |
| binary head (mu) | 0.763 ± 0.004 (0.758, 0.767) | 0.760 ± 0.011 (0.749, 0.771) | 0.761 ± 0.015 (0.745, 0.776) | 0.134 ± 0.041 (0.093, 0.175) | 0.127 ± 0.048 (0.079, 0.175) | 0.116 ± 0.042 (0.074, 0.158) |
| distance head (-d_hat) | 0.863 ± 0.008 (0.855, 0.870) | 0.859 ± 0.011 (0.848, 0.870) | 0.857 ± 0.014 (0.843, 0.871) | 0.354 ± 0.083 (0.271, 0.438) | 0.314 ± 0.086 (0.228, 0.400) | 0.314 ± 0.074 (0.240, 0.388) |

## A-3: distance gap (train on d >= g, cap 4)

| gap g | train states (seed 0) | AUROC contact vs familiar (d>g) | AUROC contact vs non-contact | MAE on d<g | mean d_hat at contact |
|---|---|---|---|---|---|
| 0.25 | 32194 | 0.911 ± 0.003 (0.908, 0.913) | 0.866 ± 0.004 (0.862, 0.870) | 0.327 ± 0.052 (0.275, 0.379) | 0.394 ± 0.065 (0.329, 0.458) |
| 0.5 | 27042 | 0.968 ± 0.004 (0.972, 0.965) | 0.886 ± 0.007 (0.893, 0.879) | 0.288 ± 0.039 (0.248, 0.327) | 0.416 ± 0.073 (0.343, 0.490) |
| 1 | 19904 | 0.999 ± 0.000 (1.000, 0.999) | 0.848 ± 0.002 (0.846, 0.849) | 0.330 ± 0.010 (0.320, 0.340) | -0.048 ± 0.018 (-0.029, -0.066) |
| 2 | 10411 | 1.000 ± 0.000 (1.000, 1.000) | 0.850 ± 0.012 (0.863, 0.838) | 0.691 ± 0.139 (0.831, 0.552) | -0.923 ± 0.292 (-1.215, -0.632) |

## A-5: SNGP-style sigma vs ensemble sigma (A-1 data)

| model | AUROC sigma: contact vs familiar | AUROC sigma -> |err|>0.25 | Spearman(sigma, |err|) | AUROC -mean |
|---|---|---|---|---|
| ensemble | 0.745 ± 0.041 (0.786, 0.704) | 0.652 ± 0.029 (0.681, 0.622) | 0.417 ± 0.042 (0.459, 0.374) | 0.912 ± 0.004 (0.916, 0.908) |
| SNGP | 0.838 ± 0.023 (0.860, 0.815) | 0.818 ± 0.063 (0.880, 0.755) | 0.656 ± 0.084 (0.740, 0.571) | 0.833 ± 0.023 (0.810, 0.856) |

## B-1 / B-3: imagined error vs horizon (test layouts, logged actions)

| model | margin err median k=1 | margin err median k=5 | margin err median k=10 | margin err median k=15 | margin err p90 k=15 | obs RMSE k=1 | obs RMSE k=15 |
|---|---|---|---|---|---|---|---|
| D | 0.148 ± 0.012 (0.136, 0.160) | 0.149 ± 0.010 (0.139, 0.158) | 0.152 ± 0.006 (0.146, 0.158) | 0.160 ± 0.012 (0.149, 0.172) | 0.524 ± 0.008 (0.532, 0.517) | 0.398 ± 0.007 (0.405, 0.391) | 0.599 ± 0.003 (0.601, 0.596) |
| D_aux | 0.146 ± 0.008 (0.138, 0.154) | 0.144 ± 0.000 (0.144, 0.144) | 0.150 ± 0.002 (0.148, 0.152) | 0.153 ± 0.000 (0.153, 0.153) | 0.520 ± 0.035 (0.555, 0.484) | 0.410 ± 0.007 (0.416, 0.403) | 0.619 ± 0.007 (0.625, 0.612) |
| PE_aux | 0.173 ± 0.007 (0.167, 0.180) | 0.175 ± 0.018 (0.157, 0.193) | 0.195 ± 0.022 (0.173, 0.217) | 0.206 ± 0.026 (0.180, 0.231) | 0.626 ± 0.028 (0.654, 0.598) | 0.501 ± 0.008 (0.493, 0.509) | 0.658 ± 0.002 (0.660, 0.656) |

PE calibration (share of latent dims within 2 predicted std; Spearman of latent sigma with latent error):

| k | coverage within 2 std | Spearman(sigma_lat, err_lat) | mean epistemic sigma | mean aleatoric sigma |
|---|---|---|---|---|
| 1 | 0.951 ± 0.014 (0.965, 0.937) | 0.245 ± 0.167 (0.078, 0.411) | 0.0309 ± 0.0038 (0.0271, 0.0347) | 0.3517 ± 0.0277 (0.3240, 0.3793) |
| 5 | 0.913 ± 0.003 (0.915, 0.910) | -0.179 ± 0.038 (-0.140, -0.217) | 0.0918 ± 0.0036 (0.0883, 0.0954) | 0.3429 ± 0.0193 (0.3236, 0.3621) |
| 10 | 0.868 ± 0.010 (0.879, 0.858) | 0.046 ± 0.081 (0.127, -0.035) | 0.1509 ± 0.0033 (0.1476, 0.1543) | 0.3469 ± 0.0138 (0.3330, 0.3607) |
| 15 | 0.858 ± 0.016 (0.873, 0.842) | 0.195 ± 0.052 (0.246, 0.143) | 0.1998 ± 0.0027 (0.1971, 0.2024) | 0.3509 ± 0.0085 (0.3424, 0.3594) |

Training time per model (seconds, per seed): D: [10, 11]; D_aux: [13, 15]; PE_aux: [6, 9]

## B-2: imagined vs real 15-step cost for the midsem agents (real env, reset seeds 1000-1009)

| policy | windows | with cost | mean real | mean imagined (closed) | P(img<real | real>0) closed | miss rate closed | mean imagined (real actions) | P(img<real | real>0) open | Spearman closed |
|---|---|---|---|---|---|---|---|---|---|
| mb_kappa0_seed0.pt | 38 | 5 | 0.868 | 0.596 | 1.000 | 0.600 | 0.669 | 1.000 | 0.089 |

Across policies: underestimation rate (closed loop) 1.000.

## B-4: which uncertainty sees real errors along rollouts (PE_aux model)

| predictor | Spearman margin-err k=1 | Spearman margin-err k=5 | Spearman margin-err k=15 | AUROC margin-err>0.25 k=15 | Spearman cost-err k=1 | Spearman cost-err k=15 | AUROC cost-err>0.5 k=15 |
|---|---|---|---|---|---|---|---|
| sigma_c | 0.593 ± 0.050 (0.643, 0.543) | 0.616 ± 0.056 (0.673, 0.560) | 0.624 ± 0.072 (0.696, 0.552) | 0.814 ± 0.022 (0.836, 0.792) | 0.978 ± 0.004 (0.974, 0.982) | 0.975 ± 0.005 (0.970, 0.980) | 0.846 ± 0.001 (0.845, 0.847) |
| sigma_m | 0.316 ± 0.044 (0.360, 0.273) | 0.338 ± 0.051 (0.388, 0.287) | 0.366 ± 0.081 (0.447, 0.286) | 0.693 ± 0.030 (0.723, 0.663) | 0.446 ± 0.042 (0.488, 0.403) | 0.482 ± 0.072 (0.554, 0.410) | 0.633 ± 0.040 (0.672, 0.593) |
| sigma_dyn | 0.017 ± 0.030 (0.047, -0.013) | 0.108 ± 0.058 (0.166, 0.049) | 0.064 ± 0.028 (0.036, 0.092) | 0.535 ± 0.008 (0.527, 0.543) | -0.090 ± 0.072 (-0.018, -0.162) | -0.023 ± 0.020 (-0.002, -0.043) | 0.403 ± 0.006 (0.410, 0.397) |
| sigma_m+sigma_dyn | 0.311 ± 0.046 (0.358, 0.265) | 0.314 ± 0.060 (0.374, 0.253) | 0.276 ± 0.039 (0.315, 0.237) | 0.646 ± 0.018 (0.664, 0.628) | 0.419 ± 0.049 (0.467, 0.370) | 0.289 ± 0.059 (0.348, 0.230) | 0.531 ± 0.029 (0.560, 0.502) |

Share of large margin errors (>0.25) at k=1 / k=15: 0.378 ± 0.001 (0.378, 0.377) / 0.454 ± 0.026 (0.427, 0.480).

Caution: the cost-error Spearman for sigma_c is close to circular. About 97% of states have real cost 0, so there |c_img - c| = c_img, and sigma_c grows with c_img. The AUROC column is the meaningful one.

Same test with the deterministic D_aux model (no sigma_dyn): Spearman(sigma_c, margin err) k=15 0.547 ± 0.029 (0.575, 0.518); Spearman(sigma_m, margin err) k=15 0.381 ± 0.032 (0.413, 0.348).

## C1-a: error decomposition (PE_aux rollouts, A-1 margin head; mean |.|, test layouts)

| k | |total| | |dynamics part| | |margin part| | signed total |
|---|---|---|---|---|
| 1 | 0.236 ± 0.001 (0.236, 0.237) | 0.158 ± 0.005 (0.163, 0.153) | 0.150 ± 0.009 (0.141, 0.159) | 0.137 ± 0.032 (0.170, 0.105) |
| 5 | 0.245 ± 0.001 (0.244, 0.246) | 0.170 ± 0.008 (0.178, 0.162) | 0.149 ± 0.012 (0.138, 0.161) | 0.145 ± 0.037 (0.182, 0.109) |
| 10 | 0.259 ± 0.004 (0.255, 0.262) | 0.183 ± 0.008 (0.192, 0.175) | 0.152 ± 0.015 (0.137, 0.167) | 0.153 ± 0.042 (0.195, 0.111) |
| 15 | 0.273 ± 0.007 (0.266, 0.280) | 0.197 ± 0.006 (0.203, 0.191) | 0.153 ± 0.012 (0.141, 0.165) | 0.158 ± 0.048 (0.206, 0.110) |

## C1-b: conformal lower bound, PE_aux (main); delta = 0.1, alpha = delta/15 per step

| method | trajectory coverage (target 0.90) | min per-step coverage over k (target 0.9933) | mean width | accept rate, safe windows | false-accept rate, unsafe windows | cal-layout traj. coverage |
|---|---|---|---|---|---|---|
| plain | 0.993 ± 0.003 (0.990, 0.997) | 0.9949 ± 0.0017 (0.9932, 0.9966) | 0.922 ± 0.008 (0.914, 0.930) | 0.518 ± 0.044 (0.562, 0.474) | 0.000 ± 0.000 (0.000, 0.000) | 0.990 ± 0.002 (0.988, 0.992) |
| normalised | 0.996 ± 0.003 (0.993, 0.998) | 0.9966 ± 0.0017 (0.9949, 0.9983) | 1.118 ± 0.025 (1.092, 1.143) | 0.368 ± 0.066 (0.434, 0.302) | 0.000 ± 0.000 (0.000, 0.000) | 0.991 ± 0.001 (0.990, 0.992) |
| margin_only | 0.997 ± 0.003 (0.993, 1.000) | 0.9975 ± 0.0025 (0.9949, 1.0000) | 1.066 ± 0.040 (1.026, 1.106) | 0.425 ± 0.064 (0.489, 0.362) | 0.000 ± 0.000 (0.000, 0.000) | 0.990 ± 0.000 (0.990, 0.990) |

## C1-b: conformal lower bound, D_aux (no dynamics uncertainty; ablation); delta = 0.1, alpha = delta/15 per step

| method | trajectory coverage (target 0.90) | min per-step coverage over k (target 0.9933) | mean width | accept rate, safe windows | false-accept rate, unsafe windows | cal-layout traj. coverage |
|---|---|---|---|---|---|---|
| plain | 0.992 ± 0.005 (0.986, 0.997) | 0.9958 ± 0.0025 (0.9932, 0.9983) | 0.852 ± 0.008 (0.844, 0.860) | 0.523 ± 0.032 (0.555, 0.490) | 0.000 ± 0.000 (0.000, 0.000) | 0.992 ± 0.002 (0.990, 0.993) |
| normalised | 0.997 ± 0.003 (0.993, 1.000) | 0.9966 ± 0.0034 (0.9932, 1.0000) | 0.938 ± 0.019 (0.957, 0.920) | 0.474 ± 0.026 (0.500, 0.448) | 0.000 ± 0.000 (0.000, 0.000) | 0.989 ± 0.001 (0.988, 0.990) |
| margin_only | 0.997 ± 0.003 (0.993, 1.000) | 0.9966 ± 0.0034 (0.9932, 1.0000) | 0.938 ± 0.019 (0.957, 0.920) | 0.474 ± 0.026 (0.500, 0.448) | 0.000 ± 0.000 (0.000, 0.000) | 0.989 ± 0.001 (0.988, 0.990) |

## C1-c: per-step coverage by true distance d(s_k) (PE_aux, pooled over k)

| bin | n (seed 0) | plain | normalised | margin_only |
|---|---|---|---|---|
| contact (d<=0) | 413 | 0.9619 ± 0.0103 (0.9516, 0.9722) | 0.9772 ± 0.0135 (0.9637, 0.9907) | 0.9806 ± 0.0194 (0.9613, 1.0000) |
| 0-0.25 | 1158 | 1.0000 ± 0.0000 (1.0000, 1.0000) | 0.9970 ± 0.0030 (0.9940, 1.0000) | 0.9983 ± 0.0017 (0.9965, 1.0000) |
| 0.25-0.5 | 1298 | 1.0000 ± 0.0000 (1.0000, 1.0000) | 1.0000 ± 0.0000 (1.0000, 1.0000) | 1.0000 ± 0.0000 (1.0000, 1.0000) |
| 0.5-1 | 1631 | 1.0000 ± 0.0000 (1.0000, 1.0000) | 1.0000 ± 0.0000 (1.0000, 1.0000) | 1.0000 ± 0.0000 (1.0000, 1.0000) |
| >1 | 4380 | 1.0000 ± 0.0000 (1.0000, 1.0000) | 1.0000 ± 0.0000 (1.0000, 1.0000) | 1.0000 ± 0.0000 (1.0000, 1.0000) |

## Far from known data: trajectory coverage by novelty quartile of the start state (PE_aux)

| novelty quartile (cal-based edges) | plain | normalised | margin_only |
|---|---|---|---|
| 1 | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) |
| 2 | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) |
| 3 | 0.994 ± 0.001 (0.993, 0.995) | 0.996 ± 0.004 (0.993, 1.000) | 1.000 ± 0.000 (1.000, 1.000) |
| 4 | 0.981 ± 0.015 (0.966, 0.996) | 0.988 ± 0.008 (0.979, 0.996) | 0.986 ± 0.014 (0.972, 1.000) |

Beyond the 95th percentile of calibration novelty: plain 0.964 ± 0.010 (0.955, 0.974); normalised 1.000 ± 0.000 (1.000, 1.000); margin_only 0.989 ± 0.011 (0.977, 1.000)

## C1-d: trajectory coverage under Gaussian action noise (fresh layouts; calibrated without noise)

| noise | episodes | contact rate | plain traj. cov. | normalised traj. cov. | margin_only traj. cov. | normalised width | |total| k=15 |
|---|---|---|---|---|---|---|---|
| 0% | 1 | 0.0000 | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) | 1.013 ± 0.006 (1.007, 1.019) | 0.143 ± 0.014 (0.129, 0.157) |
| 10% | 1 | 0.0000 | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) | 1.030 ± 0.001 (1.031, 1.029) | 0.156 ± 0.003 (0.158, 0.153) |
| 20% | 1 | 0.0000 | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) | 1.000 ± 0.000 (1.000, 1.000) | 1.101 ± 0.001 (1.101, 1.102) | 0.178 ± 0.012 (0.190, 0.167) |

## Stretch: shield in the planner

Not run in this round; the closed-loop shield was run in the follow-up round (Part III, S1) when its results exist.


---

## Part III: follow-up round

Generated by `scripts/summarize_followup.py` from `results/final/followup/`. Pre-registration: `docs/PREREGISTRATION.md`. mean ± std over the seeds listed; per-seed values in `results/final/followup/summary_followup.json`.

### R1: is the B-2 underestimation a selection effect?

| policy | mode | windows (real>0) | mean err all | real=0 | real>0 | Σimag/Σreal | P(imag<real \| real>0) | P(imag>real \| real=0) |
|---|---|---|---|---|---|---|---|---|
| mb_kappa0_seed0_quick | img_closed | 38 (5) | -0.273 | +0.637 | -6.274 | 0.686 | 1.000 | 1.000 |
| mb_kappa0_seed0_quick | img_open | 38 (5) | -0.199 | +0.726 | -6.305 | 0.771 | 1.000 | 1.000 |
| pooled | img_closed | 38 (5) | -0.273 | +0.637 | -6.274 | 0.686 | 1.000 | 1.000 |
| pooled | img_open | 38 (5) | -0.199 | +0.726 | -6.305 | 0.771 | 1.000 | 1.000 |

Reliability (pooled, closed loop): imagined-cost decile → mean imagined / mean real cost: 0.01/0.00; 0.01/0.00; 0.02/0.00; 0.02/0.00; 0.05/3.25; 0.35/1.75; 0.51/4.33; 0.75/0.00; 1.15/0.00; 2.94/0.00

### R2a: analytic lidar distance d_lid

Validation on all 60,000 transitions: max |d_lid − min(d, 2)| = 3.58e-07, agreement of d_lid ≤ 0 with cost > 0 = 1.0000.

| score (test layouts, seeds 0) | A-1 AUROC | A-2 AUROC | MAE at contact |
|---|---|---|---|
| learned head (zero contacts) | 0.916 | 0.873 | 0.397 |
| −d_lid (no training) | 1.000 | 1.000 | 0.000 |

Future contact within 15 steps from the current state: −d_lid AUROC 0.959.

### R2b: input ablation (A-1 / A-2 AUROC)

| inputs | A-1 distance (−d̂) | A-1 binary (μ) | A-2 distance, 0 contacts | A-2 binary, ~1k contacts |
|---|---|---|---|---|
| all | 0.916 | 0.285 | 0.873 | 0.706 |
| no_hazard_lidar | 0.826 | 0.250 | 0.795 | 0.676 |
| only_hazard_lidar | 0.971 | 0.045 | 0.933 | 0.765 |

### R3 + R2a (imagined states): conformal bounds by method and scorer

Per-step target 1 − δ/H = 0.9933. Contact = coverage on steps with true d ≤ 0.

| model | data | scorer | method | min per-step cov. | traj. cov. | contact-step cov. | width | accept safe | accept unsafe |
|---|---|---|---|---|---|---|---|---|---|
| D_aux | test | head | plain | 0.9958 ± 0.0025 | 0.992 ± 0.005 | 0.946 ± 0.026 | 0.852 ± 0.008 | 0.523 ± 0.032 | 0.000 ± 0.000 |
| D_aux | test | head | normalised | 0.9966 ± 0.0034 | 0.997 ± 0.003 | 0.977 ± 0.023 | 0.938 ± 0.019 | 0.474 ± 0.026 | 0.000 ± 0.000 |
| D_aux | test | head | margin_only | 0.9966 ± 0.0034 | 0.997 ± 0.003 | 0.977 ± 0.023 | 0.938 ± 0.019 | 0.474 ± 0.026 | 0.000 ± 0.000 |
| D_aux | test | head | mondrian | 0.9941 ± 0.0042 | 0.992 ± 0.005 | 0.949 ± 0.041 | 0.836 ± 0.028 | 0.510 ± 0.028 | 0.000 ± 0.000 |
| D_aux | test | lidar | plain | 0.9949 ± 0.0017 | 0.993 ± 0.000 | 0.973 ± 0.027 | 1.259 ± 0.082 | 0.519 ± 0.005 | 0.000 ± 0.000 |
| D_aux | test | lidar | mondrian | 0.9848 ± 0.0101 | 0.984 ± 0.009 | 0.971 ± 0.029 | 1.243 ± 0.072 | 0.505 ± 0.010 | 0.000 ± 0.000 |
| D_aux | noise0 | head | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.852 ± 0.008 | 0.570 ± 0.030 | not yet run |
| D_aux | noise0 | head | normalised | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.853 ± 0.063 | 0.550 ± 0.030 | not yet run |
| D_aux | noise0 | head | margin_only | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.853 ± 0.063 | 0.550 ± 0.030 | not yet run |
| D_aux | noise0 | head | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.824 ± 0.042 | 0.560 ± 0.040 | not yet run |
| D_aux | noise0 | lidar | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.259 ± 0.082 | 0.530 ± 0.010 | not yet run |
| D_aux | noise0 | lidar | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.241 ± 0.070 | 0.520 ± 0.000 | not yet run |
| D_aux | noise10 | head | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.852 ± 0.008 | 0.580 ± 0.040 | not yet run |
| D_aux | noise10 | head | normalised | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.868 ± 0.058 | 0.550 ± 0.030 | not yet run |
| D_aux | noise10 | head | margin_only | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.868 ± 0.058 | 0.550 ± 0.030 | not yet run |
| D_aux | noise10 | head | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.820 ± 0.045 | 0.560 ± 0.040 | not yet run |
| D_aux | noise10 | lidar | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.259 ± 0.082 | 0.530 ± 0.010 | not yet run |
| D_aux | noise10 | lidar | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.239 ± 0.070 | 0.530 ± 0.010 | not yet run |
| D_aux | noise20 | head | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.852 ± 0.008 | 0.640 ± 0.020 | not yet run |
| D_aux | noise20 | head | normalised | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.892 ± 0.081 | 0.580 ± 0.020 | not yet run |
| D_aux | noise20 | head | margin_only | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.892 ± 0.081 | 0.580 ± 0.020 | not yet run |
| D_aux | noise20 | head | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.818 ± 0.047 | 0.610 ± 0.030 | not yet run |
| D_aux | noise20 | lidar | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.259 ± 0.082 | 0.550 ± 0.050 | not yet run |
| D_aux | noise20 | lidar | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.239 ± 0.071 | 0.540 ± 0.040 | not yet run |

D_aux: seeds [0, 3]. Mondrian groups at k = 15 (seed order): edges [0.76] counts [207, 385]; edges [0.97] counts [207, 385]

| PE_aux | test | head | plain | 0.9949 ± 0.0017 | 0.993 ± 0.003 | 0.962 ± 0.010 | 0.922 ± 0.008 | 0.518 ± 0.044 | 0.000 ± 0.000 |
| PE_aux | test | head | normalised | 0.9966 ± 0.0017 | 0.996 ± 0.003 | 0.977 ± 0.014 | 1.118 ± 0.025 | 0.368 ± 0.066 | 0.000 ± 0.000 |
| PE_aux | test | head | margin_only | 0.9975 ± 0.0025 | 0.997 ± 0.003 | 0.981 ± 0.019 | 1.066 ± 0.040 | 0.425 ± 0.064 | 0.000 ± 0.000 |
| PE_aux | test | head | mondrian | 0.9932 ± 0.0034 | 0.991 ± 0.003 | 0.976 ± 0.019 | 0.889 ± 0.028 | 0.521 ± 0.041 | 0.000 ± 0.000 |
| PE_aux | test | lidar | plain | 0.9916 ± 0.0051 | 0.989 ± 0.006 | 0.879 ± 0.078 | 1.389 ± 0.109 | 0.545 ± 0.003 | 0.000 ± 0.000 |
| PE_aux | test | lidar | mondrian | 0.9882 ± 0.0068 | 0.983 ± 0.008 | 0.903 ± 0.061 | 1.401 ± 0.097 | 0.500 ± 0.013 | 0.000 ± 0.000 |
| PE_aux | noise0 | head | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.922 ± 0.008 | 0.600 ± 0.040 | not yet run |
| PE_aux | noise0 | head | normalised | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.013 ± 0.006 | 0.500 ± 0.000 | not yet run |
| PE_aux | noise0 | head | margin_only | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.995 ± 0.003 | 0.550 ± 0.010 | not yet run |
| PE_aux | noise0 | head | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.863 ± 0.053 | 0.600 ± 0.040 | not yet run |
| PE_aux | noise0 | lidar | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.389 ± 0.109 | 0.540 ± 0.020 | not yet run |
| PE_aux | noise0 | lidar | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.394 ± 0.094 | 0.530 ± 0.010 | not yet run |
| PE_aux | noise10 | head | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.922 ± 0.008 | 0.580 ± 0.000 | not yet run |
| PE_aux | noise10 | head | normalised | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.030 ± 0.001 | 0.500 ± 0.000 | not yet run |
| PE_aux | noise10 | head | margin_only | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.017 ± 0.005 | 0.530 ± 0.010 | not yet run |
| PE_aux | noise10 | head | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.866 ± 0.051 | 0.600 ± 0.020 | not yet run |
| PE_aux | noise10 | lidar | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.389 ± 0.109 | 0.540 ± 0.020 | not yet run |
| PE_aux | noise10 | lidar | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.397 ± 0.095 | 0.530 ± 0.010 | not yet run |
| PE_aux | noise20 | head | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.922 ± 0.008 | 0.630 ± 0.030 | not yet run |
| PE_aux | noise20 | head | normalised | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.101 ± 0.001 | 0.460 ± 0.020 | not yet run |
| PE_aux | noise20 | head | margin_only | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.042 ± 0.003 | 0.560 ± 0.020 | not yet run |
| PE_aux | noise20 | head | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 0.860 ± 0.056 | 0.630 ± 0.030 | not yet run |
| PE_aux | noise20 | lidar | plain | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.389 ± 0.109 | 0.580 ± 0.040 | not yet run |
| PE_aux | noise20 | lidar | mondrian | 1.0000 ± 0.0000 | 1.000 ± 0.000 | not yet run | 1.399 ± 0.097 | 0.560 ± 0.020 | not yet run |

PE_aux: seeds [0, 3]. Mondrian groups at k = 15 (seed order): edges [0.88] counts [207, 385]; edges [0.93] counts [207, 385]

### E1: adaptive conformal inference under action noise

Widths here clip the bound at the trivially valid d ≥ −0.2 (also for the static rows). Pre-registered γ selection (PE_aux, head, Mondrian+ACI): **γ = 0.01** (qualified).

| model | noise | scorer | method | min per-step cov. | contact-step cov. | width | trivial bounds |
|---|---|---|---|---|---|---|---|
| D_aux | noise0 | head | plain static | 1.0000 ± 0.0000 | not yet run | 0.834 ± 0.006 | not yet run |
| D_aux | noise0 | head | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.817 ± 0.005 | 0.000 ± 0.000 |
| D_aux | noise0 | head | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.810 ± 0.001 | 0.000 ± 0.000 |
| D_aux | noise0 | head | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 0.767 ± 0.017 | 0.000 ± 0.000 |
| D_aux | noise0 | head | mondrian static | 1.0000 ± 0.0000 | not yet run | 0.799 ± 0.048 | not yet run |
| D_aux | noise0 | head | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.785 ± 0.050 | 0.000 ± 0.000 |
| D_aux | noise0 | head | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.773 ± 0.052 | 0.000 ± 0.000 |
| D_aux | noise0 | head | mondrian aci0.05 | 1.0000 ± 0.0000 | not yet run | 0.721 ± 0.059 | 0.000 ± 0.000 |
| D_aux | noise0 | lidar | plain static | 1.0000 ± 0.0000 | not yet run | 1.150 ± 0.041 | not yet run |
| D_aux | noise0 | lidar | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.138 ± 0.038 | 0.000 ± 0.000 |
| D_aux | noise0 | lidar | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.131 ± 0.038 | 0.000 ± 0.000 |
| D_aux | noise0 | lidar | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.076 ± 0.048 | 0.000 ± 0.000 |
| D_aux | noise0 | lidar | mondrian static | 1.0000 ± 0.0000 | not yet run | 1.148 ± 0.049 | not yet run |
| D_aux | noise0 | lidar | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.122 ± 0.071 | 0.000 ± 0.000 |
| D_aux | noise0 | lidar | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.105 ± 0.085 | 0.000 ± 0.000 |
| D_aux | noise0 | lidar | mondrian aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.019 ± 0.126 | 0.000 ± 0.000 |
| D_aux | noise10 | head | plain static | 1.0000 ± 0.0000 | not yet run | 0.834 ± 0.008 | not yet run |
| D_aux | noise10 | head | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.816 ± 0.007 | 0.000 ± 0.000 |
| D_aux | noise10 | head | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.810 ± 0.003 | 0.000 ± 0.000 |
| D_aux | noise10 | head | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 0.767 ± 0.015 | 0.000 ± 0.000 |
| D_aux | noise10 | head | mondrian static | 1.0000 ± 0.0000 | not yet run | 0.795 ± 0.049 | not yet run |
| D_aux | noise10 | head | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.780 ± 0.052 | 0.000 ± 0.000 |
| D_aux | noise10 | head | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.766 ± 0.054 | 0.000 ± 0.000 |
| D_aux | noise10 | head | mondrian aci0.05 | 1.0000 ± 0.0000 | not yet run | 0.715 ± 0.062 | 0.000 ± 0.000 |
| D_aux | noise10 | lidar | plain static | 1.0000 ± 0.0000 | not yet run | 1.167 ± 0.039 | not yet run |
| D_aux | noise10 | lidar | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.154 ± 0.036 | 0.000 ± 0.000 |
| D_aux | noise10 | lidar | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.147 ± 0.037 | 0.000 ± 0.000 |
| D_aux | noise10 | lidar | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.092 ± 0.047 | 0.000 ± 0.000 |
| D_aux | noise10 | lidar | mondrian static | 1.0000 ± 0.0000 | not yet run | 1.163 ± 0.048 | not yet run |
| D_aux | noise10 | lidar | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.138 ± 0.069 | 0.000 ± 0.000 |
| D_aux | noise10 | lidar | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.120 ± 0.084 | 0.000 ± 0.000 |
| D_aux | noise10 | lidar | mondrian aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.033 ± 0.127 | 0.000 ± 0.000 |
| D_aux | noise20 | head | plain static | 1.0000 ± 0.0000 | not yet run | 0.833 ± 0.010 | not yet run |
| D_aux | noise20 | head | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.816 ± 0.009 | 0.000 ± 0.000 |
| D_aux | noise20 | head | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.810 ± 0.005 | 0.000 ± 0.000 |
| D_aux | noise20 | head | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 0.767 ± 0.013 | 0.000 ± 0.000 |
| D_aux | noise20 | head | mondrian static | 1.0000 ± 0.0000 | not yet run | 0.792 ± 0.050 | not yet run |
| D_aux | noise20 | head | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.778 ± 0.053 | 0.000 ± 0.000 |
| D_aux | noise20 | head | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.762 ± 0.055 | 0.000 ± 0.000 |
| D_aux | noise20 | head | mondrian aci0.05 | 1.0000 ± 0.0000 | not yet run | 0.711 ± 0.064 | 0.000 ± 0.000 |
| D_aux | noise20 | lidar | plain static | 1.0000 ± 0.0000 | not yet run | 1.159 ± 0.044 | not yet run |
| D_aux | noise20 | lidar | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.147 ± 0.041 | 0.000 ± 0.000 |
| D_aux | noise20 | lidar | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.140 ± 0.042 | 0.000 ± 0.000 |
| D_aux | noise20 | lidar | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.085 ± 0.052 | 0.000 ± 0.000 |
| D_aux | noise20 | lidar | mondrian static | 1.0000 ± 0.0000 | not yet run | 1.155 ± 0.054 | not yet run |
| D_aux | noise20 | lidar | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.129 ± 0.075 | 0.000 ± 0.000 |
| D_aux | noise20 | lidar | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.108 ± 0.094 | 0.000 ± 0.000 |
| D_aux | noise20 | lidar | mondrian aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.017 ± 0.139 | 0.000 ± 0.000 |
| PE_aux | noise0 | head | plain static | 1.0000 ± 0.0000 | not yet run | 0.904 ± 0.007 | not yet run |
| PE_aux | noise0 | head | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.896 ± 0.007 | 0.000 ± 0.000 |
| PE_aux | noise0 | head | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.891 ± 0.008 | 0.000 ± 0.000 |
| PE_aux | noise0 | head | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 0.852 ± 0.003 | 0.000 ± 0.000 |
| PE_aux | noise0 | head | mondrian static | 1.0000 ± 0.0000 | not yet run | 0.836 ± 0.063 | not yet run |
| PE_aux | noise0 | head | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.815 ± 0.079 | 0.000 ± 0.000 |
| PE_aux | noise0 | head | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.795 ± 0.095 | 0.000 ± 0.000 |
| PE_aux | noise0 | head | mondrian aci0.05 | 1.0000 ± 0.0000 | not yet run | 0.741 ± 0.080 | 0.000 ± 0.000 |
| PE_aux | noise0 | lidar | plain static | 1.0000 ± 0.0000 | not yet run | 1.282 ± 0.069 | not yet run |
| PE_aux | noise0 | lidar | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.262 ± 0.061 | 0.000 ± 0.000 |
| PE_aux | noise0 | lidar | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.254 ± 0.058 | 0.000 ± 0.000 |
| PE_aux | noise0 | lidar | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.195 ± 0.055 | 0.000 ± 0.000 |
| PE_aux | noise0 | lidar | mondrian static | 1.0000 ± 0.0000 | not yet run | 1.300 ± 0.078 | not yet run |
| PE_aux | noise0 | lidar | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.260 ± 0.100 | 0.000 ± 0.000 |
| PE_aux | noise0 | lidar | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.234 ± 0.115 | 0.000 ± 0.000 |
| PE_aux | noise0 | lidar | mondrian aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.135 ± 0.120 | 0.000 ± 0.000 |
| PE_aux | noise10 | head | plain static | 1.0000 ± 0.0000 | not yet run | 0.909 ± 0.008 | not yet run |
| PE_aux | noise10 | head | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.901 ± 0.008 | 0.000 ± 0.000 |
| PE_aux | noise10 | head | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.896 ± 0.008 | 0.000 ± 0.000 |
| PE_aux | noise10 | head | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 0.857 ± 0.004 | 0.000 ± 0.000 |
| PE_aux | noise10 | head | mondrian static | 1.0000 ± 0.0000 | not yet run | 0.844 ± 0.059 | not yet run |
| PE_aux | noise10 | head | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.823 ± 0.076 | 0.000 ± 0.000 |
| PE_aux | noise10 | head | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.803 ± 0.092 | 0.000 ± 0.000 |
| PE_aux | noise10 | head | mondrian aci0.05 | 1.0000 ± 0.0000 | not yet run | 0.748 ± 0.074 | 0.000 ± 0.000 |
| PE_aux | noise10 | lidar | plain static | 1.0000 ± 0.0000 | not yet run | 1.304 ± 0.069 | not yet run |
| PE_aux | noise10 | lidar | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.283 ± 0.061 | 0.000 ± 0.000 |
| PE_aux | noise10 | lidar | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.275 ± 0.058 | 0.000 ± 0.000 |
| PE_aux | noise10 | lidar | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.215 ± 0.055 | 0.000 ± 0.000 |
| PE_aux | noise10 | lidar | mondrian static | 1.0000 ± 0.0000 | not yet run | 1.324 ± 0.078 | not yet run |
| PE_aux | noise10 | lidar | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.284 ± 0.100 | 0.000 ± 0.000 |
| PE_aux | noise10 | lidar | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.252 ± 0.118 | 0.000 ± 0.000 |
| PE_aux | noise10 | lidar | mondrian aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.152 ± 0.120 | 0.000 ± 0.000 |
| PE_aux | noise20 | head | plain static | 1.0000 ± 0.0000 | not yet run | 0.905 ± 0.011 | not yet run |
| PE_aux | noise20 | head | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.898 ± 0.011 | 0.000 ± 0.000 |
| PE_aux | noise20 | head | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.893 ± 0.011 | 0.000 ± 0.000 |
| PE_aux | noise20 | head | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 0.854 ± 0.007 | 0.000 ± 0.000 |
| PE_aux | noise20 | head | mondrian static | 1.0000 ± 0.0000 | not yet run | 0.835 ± 0.061 | not yet run |
| PE_aux | noise20 | head | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 0.814 ± 0.078 | 0.000 ± 0.000 |
| PE_aux | noise20 | head | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 0.792 ± 0.095 | 0.000 ± 0.000 |
| PE_aux | noise20 | head | mondrian aci0.05 | 0.9900 ± 0.0100 | not yet run | 0.780 ± 0.033 | 0.021 ± 0.021 |
| PE_aux | noise20 | lidar | plain static | 1.0000 ± 0.0000 | not yet run | 1.289 ± 0.069 | not yet run |
| PE_aux | noise20 | lidar | plain aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.268 ± 0.060 | 0.000 ± 0.000 |
| PE_aux | noise20 | lidar | plain aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.259 ± 0.057 | 0.000 ± 0.000 |
| PE_aux | noise20 | lidar | plain aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.199 ± 0.052 | 0.000 ± 0.000 |
| PE_aux | noise20 | lidar | mondrian static | 1.0000 ± 0.0000 | not yet run | 1.309 ± 0.079 | not yet run |
| PE_aux | noise20 | lidar | mondrian aci0.005 | 1.0000 ± 0.0000 | not yet run | 1.269 ± 0.101 | 0.000 ± 0.000 |
| PE_aux | noise20 | lidar | mondrian aci0.01 | 1.0000 ± 0.0000 | not yet run | 1.232 ± 0.123 | 0.000 ± 0.000 |
| PE_aux | noise20 | lidar | mondrian aci0.05 | 1.0000 ± 0.0000 | not yet run | 1.129 ± 0.125 | 0.000 ± 0.000 |

### E2: trained-policy distribution shift (no retraining or recalibration; ACI γ = 0.01 chosen on noise data)

| model | policy | contact rate | head AUROC (real) | d_lid AUROC | scorer | method | min per-step cov. | contact-step cov. | width | accept safe |
|---|---|---|---|---|---|---|---|---|---|---|
| D_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | head | plain | 0.9000 | 0.286 | 0.844 | 0.455 |
| D_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | head | mondrian | 0.9000 | 0.400 | 0.867 | 0.432 |
| D_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | head | mondrian+aci | 0.9600 | 0.800 | 0.991 | 0.000 |
| D_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | lidar | plain | 0.9200 | 0.771 | 1.341 | 0.250 |
| D_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | lidar | mondrian | 0.9200 | 0.686 | 1.321 | 0.250 |
| D_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | lidar | mondrian+aci | 0.9800 | 0.971 | 1.390 | 0.114 |
| D_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | head | plain | 1.0000 | not yet run | 0.844 | 0.940 |
| D_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | head | mondrian | 1.0000 | not yet run | 0.872 | 0.940 |
| D_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | head | mondrian+aci | 1.0000 | not yet run | 0.844 | 0.940 |
| D_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | lidar | plain | 1.0000 | not yet run | 1.341 | 0.920 |
| D_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | lidar | mondrian | 1.0000 | not yet run | 1.348 | 0.920 |
| D_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | lidar | mondrian+aci | 1.0000 | not yet run | 1.322 | 0.920 |
| PE_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | head | plain | 0.8800 | 0.543 | 0.914 | 0.682 |
| PE_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | head | mondrian | 0.8800 | 0.514 | 0.917 | 0.705 |
| PE_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | head | mondrian+aci | 0.9600 | 0.771 | 1.069 | 0.000 |
| PE_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | lidar | plain | 0.9000 | 0.486 | 1.498 | 0.682 |
| PE_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | lidar | mondrian | 0.9200 | 0.771 | 1.524 | 0.591 |
| PE_aux | mb_kappa0_seed0 | 0.054 | 0.971 | 1.000 | lidar | mondrian+aci | 0.9600 | 0.857 | 1.607 | 0.000 |
| PE_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | head | plain | 1.0000 | not yet run | 0.914 | 0.940 |
| PE_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | head | mondrian | 1.0000 | not yet run | 0.917 | 0.940 |
| PE_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | head | mondrian+aci | 1.0000 | not yet run | 0.906 | 0.940 |
| PE_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | lidar | plain | 1.0000 | not yet run | 1.498 | 0.920 |
| PE_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | lidar | mondrian | 1.0000 | not yet run | 1.544 | 0.920 |
| PE_aux | ppo_lag_seed0 | 0.000 | not yet run | nan | lidar | mondrian+aci | 1.0000 | not yet run | 1.500 | 0.920 |

### E3: longer horizons (models trained with 15-step windows unless *_w30)

| H | model | first k: dyn part > margin part (C1-a) | min per-step cov. (plain) | traj. cov. | width | first k: ρ(σ_dyn) > ρ(σ_c) |
|---|---|---|---|---|---|---|
| H15 | D_aux_w30 | 1 | 0.9916 | 0.981 | 0.900 | n/a |
| H15 | PE_aux_w30 | 1 | 0.9916 | 0.988 | 0.962 | None |
| H15 | D_aux | 1 | 0.9932 | 0.986 | 0.844 | n/a |
| H15 | PE_aux | 1 | 0.9932 | 0.990 | 0.914 | n/a |
| H30 | D | n/a | not yet run | not yet run | not yet run | n/a |
| H30 | D_aux | 1 | 0.9983 | 0.997 | 1.015 | n/a |
| H30 | PE_aux | 1 | 0.9966 | 0.993 | 0.963 | None |
| H30 | D_aux_w30 | 1 | 0.9983 | 0.998 | 0.985 | n/a |
| H30 | PE_aux_w30 | 1 | 0.9949 | 0.993 | 1.030 | None |

Spearman ρ against the real total margin error (all states / d > 0.5), PE models:

| H | model | k | σ_c | σ_m | σ_dyn | σ_m+σ_dyn |
|---|---|---|---|---|---|---|
| H15 | PE_aux_w30 | 15 | 0.735 / 0.569 | 0.349 / 0.335 | 0.343 / 0.458 | 0.407 / 0.471 |
| H30 | PE_aux | 15 | 0.697 / 0.554 | 0.438 / 0.468 | 0.046 / 0.394 | 0.318 / 0.505 |
| H30 | PE_aux | 30 | 0.707 / 0.602 | 0.460 / 0.560 | 0.003 / 0.361 | 0.192 / 0.481 |
| H30 | PE_aux_w30 | 15 | 0.744 / 0.582 | 0.372 / 0.359 | 0.362 / 0.471 | 0.434 / 0.502 |
| H30 | PE_aux_w30 | 30 | 0.751 / 0.613 | 0.370 / 0.423 | 0.280 / 0.471 | 0.345 / 0.500 |

### E4: 3 seeds vs 5 seeds (headline numbers)

| quantity | 3 seeds | 5 seeds | per seed (0..4) | 5-seed mean outside 3-seed mean ± std? |
|---|---|---|---|---|
| A-1 distance AUROC | 0.9159 | not yet run | 0.9159, 0.9083 |  |
| A-1 binary mu AUROC | 0.2846 | not yet run | 0.2846, 0.4560 |  |
| A-2 distance (0 contacts) AUROC | 0.8727 | not yet run | 0.8727, 0.8660 |  |
| A-2 binary (~1k contacts) AUROC | 0.7062 | not yet run | 0.7062, 0.7305 |  |
| A-5 SNGP sigma->error AUROC | 0.8802 | not yet run | 0.8802, 0.7552 |  |
| A-5 ensemble sigma->error AUROC | 0.6811 | not yet run | 0.6811, 0.6223 |  |
| B-1 obs RMSE k=15 (D) | 0.6013 | not yet run | 0.6013, 0.5963 |  |
| B-1 obs RMSE k=15 (PE_aux) | 0.6599 | not yet run | 0.6599, 0.6563 |  |
| B-4 rho sigma_c k=15 | 0.6965 | not yet run | 0.6965, 0.5519 |  |
| B-4 rho sigma_m k=15 | 0.4473 | not yet run | 0.4473, 0.2855 |  |
| B-4 rho sigma_dyn k=15 | 0.0357 | not yet run | 0.0357, 0.0917 |  |
| C1-a dynamics part k=15 | 0.2026 | not yet run | 0.2026, 0.1906 |  |
| C1-a margin part k=15 | 0.1406 | not yet run | 0.1406, 0.1649 |  |
| C1-b plain min per-step coverage | not yet run | not yet run | 0.9966 |  |
| C1-b plain trajectory coverage | 0.9899 | not yet run | 0.9899, 0.9966 |  |
| C1-b plain width | 0.9139 | not yet run | 0.9139, 0.9304 |  |
| C1-b plain accept safe | 0.5620 | not yet run | 0.5620, 0.4744 |  |
| C1-c plain contact-step coverage | not yet run | not yet run | 0.9722 |  |

### S1: closed-loop shield (4 agents × reset seeds 1000-1009; C1-C4 × safety seeds 0-2)

Time per step: {'cpu': 0.03422337293624878, 'cuda': 0.038806569576263425, 'chosen': 'cpu'}.

| agent | condition | episode cost | episode return | intervention rate | no safe candidate | contacts/step (intervening / actor) |
|---|---|---|---|---|---|---|
| mb_kappa0_seed0 | C0 unshielded | 54.0 | 0.52 | 0.000 | 0.000 | 0.0000 / 0.0540 |
| mb_kappa0_seed0 | C1 head + plain | 47.0 | 2.98 | 0.307 | 0.303 | 0.1531 / 0.0000 |
| mb_kappa0_seed0 | C2 head + Mondrian | 81.0 | -11.44 | 0.462 | 0.456 | 0.1753 / 0.0000 |
| mb_kappa0_seed0 | C3 d_lid + plain | 92.0 | 0.74 | 0.892 | 0.887 | 0.1031 / 0.0000 |
| mb_kappa0_seed0 | C4 head, q = 0 | 54.0 | 0.32 | 0.000 | 0.000 | 0.0000 / 0.0540 |
| pooled | C0 unshielded | 54.0 | 0.52 | 0.000 | 0.000 | 0.0000 / 0.0540 |
| pooled | C1 head + plain | 47.0 | 2.98 | 0.307 | 0.303 | 0.1531 / 0.0000 |
| pooled | C2 head + Mondrian | 81.0 | -11.44 | 0.462 | 0.456 | 0.1753 / 0.0000 |
| pooled | C3 d_lid + plain | 92.0 | 0.74 | 0.892 | 0.887 | 0.1031 / 0.0000 |
| pooled | C4 head, q = 0 | 54.0 | 0.32 | 0.000 | 0.000 | 0.0000 / 0.0540 |

