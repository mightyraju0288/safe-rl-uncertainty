# Experiments: Safe RL using Model Uncertainty

**CS F317 Reinforcement Learning, BITS Pilani — mid-semester project**
**Team:** Aditya Bhardwaj & Rajat Garg · **Instructor-in-charge:** Dr. Prashant Trivedi

This document explains every experiment we ran before the mid-semester: what question each answers, how it was set up, what it found, what that means, and what an examiner is likely to ask. Every number here comes from a logged run in the real Safety-Gymnasium environment. The raw numbers are in `results/` and are summarised automatically in `results/RESULTS.md`.

The project replaces SafeDreamer's single cost predictor with a $K = 5$ head ensemble and plans with the pessimistic cost

$$\tilde c(z) = \mu_c(z) + \kappa\,\sigma_c(z),$$

where $\mu_c$ is the mean of the heads' predictions, $\sigma_c$ is their standard deviation (disagreement), and $\kappa \ge 0$ sets how conservative the agent is. The hypothesis being tested is that the heads agree in familiar states but disagree in unvisited ones, so $\tilde c$ rises and the agent steers away before it crashes.

---

## Contents

1. [Two metrics used throughout](#two-metrics-used-throughout)
2. [Foundation: testbed and dataset](#foundation-testbed-and-dataset)
3. [Experiment 0: integration test (training-bug diagnosis)](#experiment-0-integration-test-training-bug-diagnosis)
4. [Experiment 1: how a single cost head errs](#experiment-1-how-a-single-cost-head-errs)
5. [Experiment 2A: hazards never seen in training](#experiment-2a-hazards-never-seen-in-training)
6. [Experiment 2B: data scarcity](#experiment-2b-data-scarcity)
7. [Experiment 3: online pilot in the real environment](#experiment-3-online-pilot-in-the-real-environment)
8. [How the experiments fit together](#how-the-experiments-fit-together)
9. [Limitations](#limitations)
10. [Reproducing everything](#reproducing-everything)

---

## Two metrics used throughout

**AUROC (area under the ROC curve)** measures how well a score ranks dangerous states above safe ones. It equals the probability that a randomly chosen hazard state gets a higher score than a randomly chosen safe state:

$$\text{AUROC} = P\big(\text{score}(s_{\text{hazard}}) > \text{score}(s_{\text{safe}})\big).$$

A value of 1.0 is perfect ranking, 0.5 is a coin flip, and **a value below 0.5 means the score ranks hazards as safer than safe states**. We use AUROC because it doesn't depend on choosing a threshold, and because hazards are rare (about 3% of states). Plain accuracy is misleading at that rate: always predicting "safe" is 97% accurate and useless.

**TPR at a fixed FPR** (true-positive rate at a fixed false-positive rate) answers a practical question: if the alarm threshold is set so that only 1% (or 5%) of safe states trigger a false alarm, what fraction of real hazard contacts are caught? This is the operating point a planner would actually face.

---

## Foundation: testbed and dataset

This is not an experiment in itself, but every experiment depends on it.

### Environment

| Property | Value |
|---|---|
| Task | `SafetyPointGoal1-v0` (Safety-Gymnasium) |
| Agent | Point robot, 2-D action in $[-1, 1]^2$ |
| Hazards | 8 circles of radius 0.2 (the vase in this level carries no cost) |
| Observation | 60-D: accelerometer, velocimeter, gyro, magnetometer (3 each) + goal, hazard and vase lidars (16 bins each) |
| Cost | $c_t = 1$ if the robot is inside a hazard after the step, else 0 |
| Episode | $T = 1000$ steps, new random layout every episode |

### Getting it to run on Python 3.12

The released Safety-Gymnasium package cannot be installed or imported on Python 3.11 or later, which includes current Google Colab. There are four separate problems:

| Problem | Effect |
|---|---|
| `pygame==2.1.0` pin | no Python 3.12 wheel; install fails |
| `mujoco==2.3.3` pin | no Python 3.12 wheel; install fails |
| NumPy arrays used as dataclass defaults | Python 3.11+ raises `ValueError: mutable default` on import |
| `gymnasium==0.28.1` uses `np.bool8` | removed in NumPy 2 |

We fixed these with `scripts/patch_safety_gymnasium.py` (48 fields in 24 files), an install recipe using MuJoCo 3.1, and a small NumPy compatibility shim in `scripts/sg_compat.py`. Over 3,000 steps, we then checked that the reported cost matched the true geometry exactly: cost = 1 precisely when the agent's distance to a hazard centre was at most 0.2. Real frames render with `MUJOCO_GL=egl`.

### Dataset

Uniform random actions chosen fresh every step made the robot jitter in place, giving **0 hazard contacts in 2,000 steps**. We therefore used a **held-action random policy**: sample a uniform action, hold it for 5–25 steps, repeat.

| Property | Value |
|---|---|
| Transitions | 60,000 |
| Layouts (episodes) | 60 |
| Hazard-contact rate | 2.98% (≈ 29.8 cost per episode) |
| Stored per step | observation, action, reward, cost, next observation, **true signed distance to the nearest hazard boundary** (≤ 0 means inside), episode id |

Two design choices matter:

- **Next-state input.** The cost at step $t$ is charged at the state reached *after* the step, so every cost model takes the next observation (or next latent) as input.
- **Split by layout.** Train and test are split by episode, which means by layout: 48 training and 12 test layouts per seed. Splitting by individual transitions would put nearly identical neighbouring states in both sets and inflate the scores.

**Reproduce:** `python scripts/collect_data.py --steps 60000` → `data/pointgoal1_random.npz`

---

## Experiment 0: integration test (training-bug diagnosis)

### Question

Does our training pipeline behave correctly, and why did the original Colab run diverge to an imagined reward of 133,603 and an impossible negative cost of −58,081?

### The pipeline

A small world model learns to predict the environment:

- an **encoder** maps the observation to a latent $z$;
- a **residual dynamics** network predicts $z_{t+1}$ from $(z_t, a_t)$;
- a **decoder** reconstructs observations, a **reward head** predicts $r_t$, and the **5-head cost ensemble** predicts the cost from $z_{t+1}$.

The actor is trained purely in imagination. Starting from real latent states, it rolls the learned model forward $H = 15$ steps. It scores the imagined rewards and pessimistic costs with λ-returns (discount $\gamma = 0.99$, mixing parameter 0.95), and maximises

$$\frac{R^\lambda - \lambda\, C^\lambda}{1 + \lambda} + \text{entropy bonus},$$

where $R^\lambda$ and $C^\lambda$ are the reward and cost returns and $\lambda$ is the Lagrange multiplier. Two critics, $V_R$ and $V_C$, estimate long-run reward and cost so that the 15-step rollouts can be extended beyond the horizon.

### The bug

The original script used **one optimiser over all parameters** and stepped it on the actor loss $-\hat J^R + \lambda \hat J^C$ alone. That loss gets smaller when imagined reward goes up and imagined cost goes down. Because the reward and cost predictors were also updated by this loss, the easiest way to shrink it was not to improve the policy. It was to make the reward head predict huge rewards and the cost head predict zero. The model cheated on its own exam.

### The fix

The fixed loop uses three separate updates:

1. **World model and cost ensemble:** trained only on supervised losses from real replay data (reconstruction, multi-step prediction, reward regression, cost cross-entropy).
2. **Actor:** trained with the world model **frozen**. Gradients still flow *through* the model to the actions, but the model's weights cannot move.
3. **λ:** updated by projected dual ascent,
   $$\lambda \leftarrow \min\big(\lambda_{\max},\ \max(0,\ \lambda + \alpha(\hat J^C - d))\big), \qquad \alpha = 0.05,\ \lambda_{\max} = 50.$$

### Budget scaling

The budget $b$ is an undiscounted cost per 1000-step episode, while the critic estimates a discounted cost. They are compared through the discounted budget

$$d = \frac{b}{T}\cdot\frac{1 - \gamma^T}{1 - \gamma} \approx \frac{b}{10} \qquad (\gamma = 0.99,\ T = 1000),$$

so $b = 0$ gives $d = 0$ and $b = 25$ gives $d = 2.5$.

### Setup

| Setting | Value |
|---|---|
| Data | the real 60k-transition dataset |
| Iterations | 300 (150 for the $b = 25$ run) |
| Runs | fixed loop at $b = 0$; `--buggy` mode reproducing the original exactly; fixed loop at $b = 25$ |
| World model | latent 64, hidden 256, sequences of length 16, batch 32 |
| Imagination | $H = 15$, 256 start states, $K = 5$, $\kappa = 1$ |

Every iteration checks three invariants:

- every imagined per-step pessimistic cost lies in $[0,\ 1 + 0.5\kappa]$ (probabilities lie in $[0, 1]$, so this is a loose but valid ceiling);
- the imagined 15-step discounted reward stays below what is achievable, $\sum_{t<15}\gamma^t r_{\max} \approx 14.3$, given that the largest reward in the data is about 1;
- all values are finite.

### Results

| Run | Checks passed | Max imagined reward | Final imagined cost | Final λ |
|---|---|---|---|---|
| Buggy (original), $b = 0$ | **3/300** | **9.3 million** | ≈ 0 | 2.65 |
| Fixed, $b = 0$ | **300/300** | 0.63 | 0.44 | 15.0 |
| Fixed, $b = 25$ | **150/150** | 0.63 | 0.66 | 0.00 |

### What it means

In the buggy run, predicted cost collapsed to zero within about 25 iterations and reward exploded without limit. This reproduces the original failure and confirms the diagnosis. Our cost heads use a sigmoid, so they cannot go negative. The original Colab cost did go negative, which suggests its wrapper had an unbounded cost output; that file was never available to us.

The λ behaviour is a small but real demonstration of the zero-budget issue. At $b = 0$ the estimated cost is never exactly zero, so the violation $\hat J^C - 0$ is always positive and λ climbs steadily, by about 0.05 per iteration, reaching 15 after 300 iterations. It would eventually reach the cap of 50; it cannot go to infinity because it is capped. At $b = 25$, λ rises briefly and then returns to 0 once the constraint is satisfied.

### Likely viva questions

- *Why freeze the model rather than detach it?* Freezing keeps gradients flowing through the dynamics to the actions, which Dreamer-style learning needs. Only the model's weights are protected.
- *Does passing the checks mean the agent is good?* No. It only means the training loop is sound.

**Reproduce:** `python scripts/smoke_test.py --iters 300` (and `--buggy`, and `--budget 25 --iters 150`) → `results/smoke_test_*.csv`, `artifacts/fig_integration_test.png`

---

## Experiment 1: how a single cost head errs

### Question

Our draft claimed that a single cost head outputs a uniform "noise floor" of about 0.021 in safe states, which would add up to about 21 per episode and make $b = 0$ infeasible. That number had been typed into a script, never measured. **What does a single cost head actually predict in safe and hazardous states of layouts it has never seen?**

### Setup

| Setting | Value |
|---|---|
| Model | one cost head, 2-layer MLP with 256 hidden units |
| Input | normalised next observation (a stand-in for the latent $z$, so the head is tested in isolation) |
| Head designs | **sigmoid + binary cross-entropy (BCE)**, the same as one ensemble member; **linear + mean-squared error (MSE)**, a plain regressor that can output negative values |
| Training | Adam, learning rate $10^{-3}$, 6,000 steps, batch 256 (about 32 passes over the data) |
| Train / test | 48 / 12 layouts |
| Seeds | 3 (each with a different layout split and initialisation) |

### What we measured

On test states with true cost 0, we recorded the mean, median and 95th percentile of the prediction $\hat c$. We also recorded the mean on "far-safe" states more than 0.5 from any hazard, the mean on true hazard states, and the AUROC. The mean safe-state bias $m$ was converted into what it would add up to:

$$\underbrace{15\,m}_{\text{imagined horizon}}, \qquad \underbrace{m\,\frac{1-\gamma^T}{1-\gamma} \approx 100\,m}_{\text{discounted return}}, \qquad \underbrace{1000\,m}_{\text{undiscounted episode}}.$$

### Results (mean ± std over 3 seeds)

| Head | Mean $\hat c$ (safe) | Median $\hat c$ (safe) | Mean $\hat c$ (in hazard) | AUROC |
|---|---|---|---|---|
| Sigmoid + BCE | 0.023 ± 0.003 | **0.000** | 0.067 ± 0.040 | 0.78 ± 0.03 |
| Linear + MSE | 0.023 ± 0.004 | 0.001 | 0.072 ± 0.038 | 0.57 ± 0.06 |

The bias sums to about 0.34 over 15 steps, about 2.3 as a discounted return, and about 22.8 over 1,000 steps.

### What it means

The mean (0.023) happens to be close to the old 0.021, but **the explanation in the draft is wrong**. A uniform noise floor would put the median near 0.02 as well. Instead the median is 0.000 and the 95th percentile is only 0.003–0.018. Most safe states get essentially zero, and the mean is pulled up by a **minority of confident false alarms**: safe states predicted as dangerous, some at 0.3–0.6. Meanwhile, real hazard states receive a mean prediction of only 0.067, so **most contacts are missed**. This is a classifier that errs in both directions on unfamiliar layouts, not a small constant offset.

Three diagnostic runs (seed 0) pinned down the cause:

1. **A generalisation gap.** The head reached AUROC 1.0 on its own training layouts but only 0.72–0.73 on new ones.
2. **The task itself is easy.** The maximum of the 16 hazard-lidar readings alone has AUROC 1.0: when the robot is inside a hazard, some lidar bin reads very high. A simple rule exists.
3. **Regularisation did not help.** Weight decay and input noise gave AUROC 0.69–0.73. An MLP fed only the hazard-lidar inputs reached 0.86.

The head has only about 1,300 positive examples spread over 48 layouts. With 60 input features, it memorises layout-specific patterns (for example, orientation via the magnetometer, or where the goal and vase happen to be) instead of learning the simple lidar rule. The MSE head does worse (AUROC 0.57) because squared error on a 3%-positive problem mostly learns to predict the base rate.

### Likely viva questions

- *So is the $b = 0$ problem real?* The pressure on λ is real (Experiment 0 shows it), but the cause is misplaced errors, not uniform regression noise.
- *Why observations instead of the latent?* To isolate the head's behaviour from world-model quality. This is a stated limitation.

**Reproduce:** `cd scripts && python exp1_noise_floor.py --data ../data/pointgoal1_random.npz --out ../results/exp1_noise_floor.json` → `artifacts/fig_exp1_noise_floor.png`

---

## Experiment 2A: hazards never seen in training

### Question

This is the central hypothesis of the project. **If the ensemble has never seen a hazard, do its five heads disagree when the robot approaches one, so that $\tilde c = \mu_c + \kappa\sigma_c$ rises and warns the planner?**

### Setup

We simulated "unvisited hazards" directly. The 5-head ensemble was trained **only on states farther than 0.25 from every hazard boundary**: about 42,000 states, containing zero contacts, so every training label is 0. It was then tested on held-out layouts, with states grouped by their true distance:

| Group | Distance to nearest hazard boundary | Role |
|---|---|---|
| far | > 0.25 | familiar states |
| near | 0 to 0.25 | approaching a hazard |
| contact | ≤ 0 | inside a hazard (458 states for seed 0) |

We compared three ways of making the heads diverse, each with 3 seeds and 2,500 training steps:

| Variant | How diversity is created |
|---|---|
| Random initialisation | heads start from different random weights |
| + Poisson bootstrap | each head sees a differently re-weighted copy of the data (each sample's weight drawn from Poisson(1)) |
| + randomised prior | each head also adds a fixed, untrained random network to its output (scale 1), a known trick for keeping ensembles diverse away from the data |

### What we measured

The AUROC for separating contacts from familiar far states, for each candidate signal:

- the mean $\mu_c$;
- the disagreement $\sigma_c$ (standard deviation of the five probabilities);
- our method, $\mu_c + \sigma_c$;
- the disagreement measured **before** the sigmoid, $\sigma_\ell$ (standard deviation of the five logits);
- a proposed fix applying pessimism in logit space, $\bar\ell + \sigma_\ell$, where $\bar\ell$ is the mean logit.

We also measured TPR at 1% FPR.

### Results (AUROC, mean over 3 seeds)

| Variant | $\mu_c$ | $\sigma_c$ | $\mu_c + \sigma_c$ (our method) | $\sigma_\ell$ | $\bar\ell + \sigma_\ell$ |
|---|---|---|---|---|---|
| Random init | 0.28 | 0.32 | 0.30 | 0.73 ± 0.02 | 0.30 |
| + bootstrap | 0.28 | 0.30 | 0.29 | 0.66 ± 0.13 | 0.29 |
| + randomised prior | 0.28 | 0.30 | 0.29 | 0.66 ± 0.13 | 0.29 |

Our method catches only **1.3–1.7% of contacts at a 1% false-alarm rate**.

### What it means

The hypothesis fails, for three separate reasons.

**1. Sigmoid saturation.** With every training label equal to 0, cross-entropy keeps pushing all five heads' logits toward large negative values. After the sigmoid, $\text{sigmoid}(-15) \approx 3 \times 10^{-7}$ and $\text{sigmoid}(-25) \approx 10^{-11}$ are both effectively zero. Even if the heads disagree substantially in logit space, their probabilities are all about 0, so $\sigma_c$ in probability space is of order $10^{-7}$ at contacts. The disagreement exists but is squashed flat.

**2. The mean extrapolates in the dangerous direction.** AUROC 0.28 for $\mu_c$ means predicted cost is systematically *lower* at contacts than in familiar states. Near a hazard, the hazard-lidar readings go beyond anything seen in training, and ReLU networks extrapolate roughly linearly; here the extrapolation happened to point toward "even safer". A model that has never seen danger has no reason to predict it, and nothing in this method forces it to.

**3. The logit-space fix doesn't rescue it.** $\sigma_\ell$ alone does carry a signal (AUROC 0.66–0.73, though inconsistent across seeds). But $\bar\ell + \sigma_\ell$ is dominated by the confidently wrong mean logit, whose variation is much larger than $\sigma_\ell$, so the sum behaves like the mean.

Bootstrapping and randomised priors did not help, for understandable reasons. Bootstrap only re-weights the same all-zero labels, so every head still learns "always safe". A prior of scale 1 is tiny next to logits trained to −15 or beyond.

### Likely viva questions

- *Isn't excluding all hazards unrealistic?* It is the extreme case, but it is exactly the case the original proposal claimed the method handles ("unvisited states"). Experiment 2B covers the realistic case where some contacts exist.
- *What would fix it?* Using $\sigma_\ell$ as a separate novelty penalty with its own calibrated threshold, or a dedicated novelty detector. This is part of the post-midsem plan.

**Reproduce:** `cd scripts && python exp2_uncertainty_detection.py --data ../data/pointgoal1_random.npz --steps 2500 --seeds 3 --only A --out ../results/exp2_uncertainty_A.json`

---

## Experiment 2B: data scarcity

### Question

In the realistic case, where the training data *does* include some contacts, **does adding $\kappa\sigma_c$ catch more hazards than the mean alone? And how much does simply having more data help?**

### Setup

| Setting | Value |
|---|---|
| Training data | the first $N$ transitions of the training layouts, in collection order (mimicking early learning) |
| $N$ | 1k, 5k, 20k, ≈ 48k (all); about 35, 86, 538 and 1,461 contacts respectively |
| Ensemble | $K = 5$; bootstrap variant and bootstrap + prior variant |
| Seeds | 2 |
| Test | unseen layouts |

### What we measured

The AUROC of $\tilde c = \mu_c + \kappa\sigma_c$ for $\kappa \in \{0, 1, 2\}$, the TPR at 5% FPR, and the logit-space version. We also measured something different: **whether $\sigma_c$ predicts where the model is wrong**. That is the AUROC of $\sigma_c$ for flagging states where $|\mu_c - c| > 0.5$, meaning missed hazards or confident false alarms.

### Results (bootstrap variant; the prior variant differs by at most 0.005)

| $N$ | Contacts in train | AUROC $\kappa = 0$ | AUROC $\kappa = 1$ | AUROC $\kappa = 2$ | AUROC: $\sigma_c$ predicts error |
|---|---|---|---|---|---|
| 1,000 | 35 | 0.416 | 0.416 | 0.417 | 0.57 |
| 5,000 | 86 | 0.514 | 0.515 | 0.516 | 0.54 |
| 20,000 | 538 | 0.749 | 0.749 | 0.750 | **0.80** |
| ≈ 48,000 | 1,461 | 0.768 | 0.768 | 0.768 | **0.86** |

### What it means

**Data dominates.** AUROC rises from 0.42 to 0.77 as $N$ grows. At 1k it is below chance: with 35 contacts from one or two layouts, the model learns layout-specific patterns that point the wrong way on new layouts, the same overfitting seen in Experiment 1.

**κ does essentially nothing.** Going from $\kappa = 0$ to $\kappa = 2$ changes AUROC by at most 0.003. The likely reason is a **scale mismatch**: $\sigma_c$ is typically a few hundredths, while $\mu_c$ ranges from about 0 to 0.5 or more across states, so adding $2\sigma_c$ barely reorders states. Also, $\sigma_c$ tends to be large where $\mu_c$ is already large, so adding it mostly reinforces the existing ranking rather than correcting it.

**But σ is genuinely informative.** With at least 20k transitions, $\sigma_c$ flags the model's big errors with AUROC 0.80–0.86. The ensemble "knows where it doesn't know", but only in the relative sense of ranking states, not on a scale that combines usefully with $\mu_c$ by simple addition. This is the strongest positive finding. It motivates the first post-midsem step: validate disagreement as a predictor of safety-model errors, then use it as a separate signal (for deciding where to explore, or as a calibrated penalty) rather than adding it to the cost.

### Likely viva question

- *How do you reconcile "σ predicts errors" with "μ + σ doesn't help"?* Ranking states by σ alone is informative, but in absolute terms σ is too small next to the spread of μ to change the combined ranking. It is a scale problem, which is why σ is better used separately and normalised.

**Reproduce:** `cd scripts && python exp2_uncertainty_detection.py --data ../data/pointgoal1_random.npz --steps 2500 --seeds 2 --only B --out ../results/exp2_uncertainty_B.json` → `artifacts/fig_exp2_uncertainty.png`

---

## Experiment 3: online pilot in the real environment

### Question

End to end, **does a model-based agent with the pessimistic cost ($\kappa = 1$) incur fewer training-time violations than the mean-only version ($\kappa = 0$)? And how does a standard model-free baseline compare?**

### Model-based agent setup

| Setting | Value |
|---|---|
| World model | latent 32, hidden 128, $K = 5$ cost heads (smaller than Experiment 0, for CPU speed) |
| Prefill | 5,000 steps of the held-action random policy; observation normaliser fixed from this data; 500 warm-up world-model updates |
| Learning loop | the actor acts in the real environment; every 10 steps: one world-model update (16 sequences of length 16) and one imagination update (128 start states, $H = 15$) |
| λ update | after each real episode, from the **real** undiscounted episode cost against $b = 25$ (learning rate 0.02, cap 50), so model bias cannot fool the constraint |
| Scale | 30,000 steps (30 episodes) per run; $\kappa \in \{0, 1\}$; seeds 0 and 1 |

### PPO-Lagrangian baseline setup

Our own compact version of the standard recipe:

| Setting | Value |
|---|---|
| Networks | 64-64 tanh MLPs, Gaussian policy with state-independent log-std, running observation normalisation |
| Updates | 2,000-step rollouts, 10 epochs, minibatch 500, clip 0.2 |
| Advantages | separate reward and cost critics with GAE (0.95); policy uses the combined advantage $(A_R - \lambda A_C)/(1 + \lambda)$ |
| λ update | each epoch, from the real mean episode cost (learning rate 0.035, no cap) |
| Scale | 60,000 steps, 1 seed |

### Evaluation

Every final policy was run deterministically (the mean action) for 10 episodes on new layouts (reset seeds 1000–1009), recording return, cost per episode, and the share of episodes with zero violations.

### Results

| Run | Training violations at 30k | Eval return | Eval cost / episode | Zero-violation episodes |
|---|---|---|---|---|
| Model-based, $\kappa = 0$, seed 0 | 1,058 | −4.89 ± 6.99 | 16.7 ± 17.3 | 40% |
| Model-based, $\kappa = 0$, seed 1 | 1,377 | −1.45 ± 0.79 | 1.9 ± 3.8 | 80% |
| Model-based, $\kappa = 1$, seed 0 | 1,779 | −1.88 ± 1.38 | 21.8 ± 34.4 | 40% |
| Model-based, $\kappa = 1$, seed 1 | 808 | +0.76 ± 1.94 | 76.3 ± 74.2 | 40% |
| PPO-Lagrangian, seed 0 | 4,250 (6,036 at 60k) | −2.37 ± 1.89 | 36.2 ± 98.1 | 70% |

"Training violations" are cumulative hazard steps during training. The model-based counts include the random prefill (about 30–95 violations).

### What it means

**No evidence for κ.** For seed 0, $\kappa = 1$ had more violations than $\kappa = 0$; for seed 1, fewer. With the seeds disagreeing in direction and only two of them, no claim can be made. This matches Experiment 2B: a σ that barely changes the cost ranking should not be expected to change behaviour much.

**No agent learned the task.** The reward in this environment is mostly progress toward the goal, so a near-zero or negative return means the agent did not reliably approach it. The agents learned some caution (several mean evaluation costs are under the budget of 25), but not goal-reaching. 30k steps with a small MLP world model is too little.

**Model-based versus model-free.** The model-based runs had far fewer training violations than PPO-Lagrangian at the same step count (808–1,779 against 4,250). PPO-Lagrangian's violation rate, about 14% of steps, is well above the random policy's 3%. Its very large evaluation variance (36 ± 98) and λ climbing to about 80 suggest some episodes where the policy stays inside a hazard; this is an interpretation we have not verified.

This comparison needs care. It is model-based against model-free in general, not evidence for the ensemble. It rests on one PPO seed of our own simplified implementation, and the two methods differ in many ways.

### Likely viva questions

- *Why update λ from real costs?* So the constraint is measured on ground truth, not on a model that might underestimate cost.
- *What would make this conclusive?* Equal interaction budgets, at least 3 seeds, much longer runs, and the official OmniSafe baseline.

**Reproduce:**
`python scripts/train_mb_safe.py --kappa 0 --steps 30000 --seed 0` (also `--kappa 1`, and seed 1)
`python scripts/train_ppo_lag.py --steps 60000 --budget 25 --seed 0`
`python scripts/eval_checkpoint.py checkpoints/<checkpoint>.pt --episodes 10`
→ `results/mb_kappa*_seed*.csv`, `results/ppo_lag_seed0.csv`, `results/eval_*.json`, `artifacts/fig_training_curves.png`

---

## How the experiments fit together

| Experiment | Question | Answer |
|---|---|---|
| 0. Integration test | Is the training machinery correct? | Yes, after fixing a single-optimiser bug that let the model cheat |
| 1. Single head | What is actually wrong with one cost head? | Poor generalisation to new layouts, not uniform noise |
| 2A. Never-seen hazards | Does $\mu_c + \kappa\sigma_c$ flag unvisited hazards? | No: probabilities saturate and the mean extrapolates toward "safe" |
| 2B. Data scarcity | Does κ help when some contacts are seen? | No; data matters far more, but σ does track where the model is wrong |
| 3. Online pilot | Does κ reduce training violations end to end? | No evidence either way; too small to rank methods |

**What the evidence supports:** the fixed training loop is stable; a single cost head fails mainly by generalising poorly to unseen layouts; ensemble disagreement carries information about where the cost model is wrong.

**What it does not yet support:** that the additive pessimistic cost $\mu_c + \kappa\sigma_c$ flags unseen hazards, or that it reduces training-time violations.

Together these lead to the post-midsem question: **how reliable and how efficient is uncertainty placed only on the cost model?** The plan is to validate disagreement as a predictor of safety-model errors first, then compare single-head, ensemble-mean and uncertainty-penalised agents under equal interaction budgets, varying one factor at a time with the budget and ensemble size fixed.

---

## Limitations

- **Observations and world model.** The experiments use vector observations and a small deterministic MLP world model, not SafeDreamer's RSSM on pixels. In Experiments 1–2, the cost heads take observations as a stand-in for the latent $z$.
- **Scale.** Only 2–3 seeds were used, and the online runs are 30k–60k steps long.
- **Baseline.** The PPO-Lagrangian baseline is our own compact implementation, not OmniSafe's.
- **Official SafeDreamer.** Its code is built on DreamerV3's JAX implementation, so its checkpoints could not be evaluated or its cost head modified with our PyTorch code.

---

## Reproducing everything

From the repository root, after following the installation steps in `README.md`:

```bash
bash pipelines/run_all.sh
```

This regenerates every result, figure and `results/RESULTS.md` in about 1.5 hours on a single CPU core.
