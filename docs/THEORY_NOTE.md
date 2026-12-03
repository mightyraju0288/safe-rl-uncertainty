# Theory note

Theory behind the conformal margin bound and the returnable (recursively feasible) shield. No number in this note is
typed by hand: the empirical checks point to the generated result files.

# Round 4

## 0. Setting and notation

- Real step t, state s_t, observation o_t. A *plan* c is an action sequence (open loop, possibly followed by the backup
  pi_b). The world model rolls c out from enc(o_t) and the margin scorer gives predicted signed hazard distances
  d_hat_{t,k}(c), k = 1..K. The true distances after executing c from s_t are d_{t,k}(c); a contact at step k means
  d_{t,k}(c) <= 0 (verified on the logged data: cost fires exactly when dist <= 0).
- Split-conformal bound: on n calibration windows, e_{i,k} = |d_hat_{i,k} - min(d_{i,k}, cap)| and q_k = the
  ceil((n + 1)(1 - alpha))-th smallest e_{i,k}. L_{t,k}(c) = d_hat_{t,k}(c) - q_k.
- (C) Coverage. If the test window (s_t, c) is exchangeable with the calibration windows, then for every k
  P(d_{t,k}(c) >= L_{t,k}(c)) >= 1 - alpha (on the capped scale; L <= cap always, so the cap never helps a false
  certificate). With alpha = delta / K, a union bound gives P(for all k: d_{t,k} >= L_{t,k}) >= 1 - delta.
- A plan is *certified* if min_k L_{t,k}(c) >= 0. The shield executes the first action of a certified plan if one
  exists; a step without one is a *recovery* step.

## 1. Proposition 1 (certified steps are safe on average; polished)

Let A_t be the event that step t executes the first action of a certified plan c_t, and E_t the event that the bound
fails for c_t at k = 1 (d_{t,1}(c_t) < L_{t,1}(c_t)). If (C) holds for the executed plan, P(E_t) <= alpha.

**Proposition 1.** P(contact at t+1 and A_t) <= P(E_t) <= alpha, hence
P(contact at t+1 | A_t) <= alpha / P(A_t).

*Proof.* On A_t, L_{t,1}(c_t) >= 0. A contact means d_{t,1}(c_t) <= 0 <= L_{t,1}(c_t); except for the boundary case
d = L = 0 (probability 0 for continuous errors) this is E_t. So {contact} and A_t together imply E_t. Divide by P(A_t). QED

*Remarks.* (i) The bound says nothing about recovery steps (not A_t): there the shield executes a plan with
min_k L < 0, so no certificate exists. (ii) The bound degrades as 1 / P(A_t): a shield that certifies rarely has a weak
per-certified-step guarantee. (iii) The hypothesis "(C) holds for the executed plan" is the weak point: the executed
plan is *selected* using the same predictions (Lemma 1).
Empirical check: contact rate on fresh-certificate steps vs alpha (R4-A test A2, R4-C test C-2; summary_round4.json).

## 2. Lemma 1 (winner's curse: coverage fails for the argmax)

Let candidates c = 1..N each satisfy (C), P(E_c) <= alpha, where E_c = {d_{t,k}(c) < L_{t,k}(c)}, and let the shield
execute c_hat = argmax_c min_k L_{t,k}(c).

**Lemma 1.** (a) P(E_{c_hat}) <= P(union_c E_c) <= N alpha. (b) The bound (a) is essentially attainable: if all N
candidates have the same true distance d and independent errors with P(d_hat_c - q > d) = alpha, then c_hat is the
candidate with the largest prediction and P(E_{c_hat}) = 1 - (1 - alpha)^N, which tends to N alpha for small alpha
and is far above alpha for N = 65.

*Proof.* (a) E_{c_hat} is contained in the union of the E_c. (b) With equal d, argmax of L is argmax of d_hat; E_{c_hat}
happens iff the largest d_hat - q exceeds d, i.e. iff at least one candidate's error exceeds its margin; independence
gives 1 - (1 - alpha)^N. QED

**Correction (R4-E).** Calibrate on the selected plans: run the same shield on calibration episodes, measure in the
simulator the true future of the plan it selects (scripts/sim_probe.py restores the exact state), and let q_sel be the
conformal quantile of the selected plan's errors. If the (state, candidate set, selection) triples of calibration and
test are exchangeable, (C) holds for c_hat with q_sel, so Proposition 1 holds as stated. *Caveat:* replacing q by q_sel
changes which plan is selected (condition C11), so the calibration triples were generated under a different selection
rule; exact validity would need a fixed point (recalibrate under q_sel) or a split (select with one half of the noise /
ensemble, bound with an independent half). Empirical check: R4-E, tests E1/E2 (selected vs random candidate, q_plain vs
q_sel, overall and on recovery probes).

## 3. Theorem A (returnable shield and recursive feasibility)

**Backup.** pi_b(o) = (clip(-k_v v_x, -1, 1), 0): brake along the body axis (v_x = velocimeter, obs[3]). Measured in
the simulator (scripts/backup_policy.py, R4A_backup/backup_measure.json): every test run comes to rest; after H_b
steps the robot is slow and the remaining travel (creep, mostly sideways after turning, since the point robot has no
lateral actuator) is at most r_res. Because the forward actuator saturates, every gain >= 1 gives the same brake.

**Returnable certificate.** A candidate at t is H open-loop actions followed by pi_b for H_b steps, horizon
K = H_tot = H + H_b, evaluated with the same calibrated bound (q_k made non-decreasing in k by a running maximum, which
keeps (C) because it only enlarges q). It is *returnable-certified* if
  (i) min_{k <= H_tot} L_{t,k} >= 0 and (ii) L_{t,H_tot} >= r_res.

**Assumptions.**
- (C) coverage at level alpha per k for the executed candidate, alpha = delta / H_tot (Section 0; see Lemma 1 for why
  the executed candidate is special).
- (D) consistent deterministic rollouts: the model's rollout from the real next state equals the continuation of the
  rollout from s_t: d_hat_{t+1,k}(tail) = d_hat_{t,k+1}(c) for the executed c.
- (B) the backup is evaluated with the same bound in imagination and behaves in reality as in imagination; its creep
  after H_b steps is at most r_res (measured, not proved).
- (M) q_1 <= q_2 <= ... <= q_{H_tot} (enforced by construction).

**Theorem A (recursive feasibility).** Suppose the terminal condition is invariant under one more backup step in
imagination, i.e. (T) L_{t,H_tot} >= r_res implies d_hat_{t,H_tot+1} - q_{H_tot} >= r_res. Under (D), (M), (T): if the
candidate executed at t is returnable-certified, then its tail (remaining H - 1 open-loop actions, then pi_b for H_b + 1
steps) is returnable-certified at t+1. Consequently, after the first certified step there is never a step without a
certified candidate ("no certified plan" never occurs again).

*Proof.* For k <= H_tot - 1, (D) and (M) give L_{t+1,k}(tail) = d_hat_{t,k+1} - q_k >= d_hat_{t,k+1} - q_{k+1}
= L_{t,k+1}(c) >= 0. For k = H_tot, the tail's last step is one extra backup step; by (T),
L_{t+1,H_tot}(tail) = d_hat_{t,H_tot+1} - q_{H_tot} >= r_res >= 0, which gives both (i) and (ii). Induction over t. QED

**The terminal condition we can measure is not invariant.** With a constant creep allowance r_res, one extra brake step
can use up margin (the creep itself), so (T) can fail although the plan is still safe. The exact-model unit test
(scripts/test_returnable.py) found exactly this, and the pre-registered amendment replaced re-certification by
*commitment*:

**Theorem A' (commitment).** Let the shield, once it has executed a returnable-certified candidate c at time t0, keep
executing c (its open-loop actions, then pi_b on the real observation) whenever no new candidate is certified. Under
(C) for the certificate issued at t0 and (B): with probability >= 1 - delta (union over the H_tot bounded steps), the
true distance stays >= 0 on all H_tot steps of c, and the true distance at step H_tot is >= r_res; since the creep
after that is at most r_res, the robot never reaches a hazard while it executes c to rest. A newly certified candidate
restarts the argument with a fresh certificate. Recovery steps occur only before the first certificate of an episode.
*Proof.* The H_tot coverage events hold jointly w.p. >= 1 - H_tot alpha = 1 - delta; on them d_{t0,k} >= L_{t0,k} >= 0
for all k and d_{t0,H_tot} >= r_res; (B) bounds the remaining travel by r_res. QED
*What it does not cover:* steps executed after the robot has come to rest while no new certificate appears (pi_b keeps
running beyond the certified horizon; the creep bound is then the only argument), and episodes in which no certificate
is ever issued (R4-A "certificate onset": they hold most of the contacts).

**Episode bound.** Each certified step's contact implies a miscoverage of that step's certificate (Proposition 1), so
P(any contact on certified steps in T steps) <= T alpha by the union bound (vacuous for T alpha >= 1). To make it
delta for an episode, alpha = delta / T (or delta / (T H_tot) if every step's whole plan must be covered). A finite
split-conformal quantile at level 1 - alpha needs n >= ceil((1 - alpha) / alpha) calibration windows, i.e.
n >= T / delta - 1 for alpha = delta / T, and roughly T H_tot / delta for the stricter version; the windows must
also be exchangeable with the closed-loop windows. The available and required counts are in summary_round4.json
(B2: n_cal_windows, n_needed_*). This is the calibration-data trade-off: a per-step guarantee is cheap, an episode
guarantee is expensive.

**What Theorem A does NOT guarantee.**
1. Real vs imagined backup: the calibration windows use logged random-policy actions, not brake sequences, so (C) for
   the brake segment is an extrapolation; the model's brake dynamics are not calibrated separately.
2. Model error outside the calibration distribution (agent states, rare layouts): (C) assumes exchangeability with the
   12 random-policy calibration layouts; R4-I measures the coverage on the agents' own data.
3. (D) fails for a learned model: the model's prediction from the real next state differs from its own continuation.
   R4-B classifies every break of recursive feasibility as model_shift (a step checked before now fails: (D) violated)
   vs terminal (only (ii) fails: (T) violated) vs new_step.
4. Selection: the executed candidate is an argmax (Lemma 1), so (C) needs the selection-aware calibration of R4-E.
5. Feasibility, not existence: nothing guarantees that a certified candidate exists at the start of an episode or
   after the committed plan has come to rest.

## 4. Theorem B (CMDP with calibrated slack: b vs b + epsilon)

Let C be the true (undiscounted) episode cost and C_hat a model estimate of it (in R4-G: the imagined episode cost
from the world model's cost head, scripts/train_mb_r4g.py). Calibration pairs (C_hat_i, C_i), i = 1..n, come from
episodes of the policy phase to be certified; R_i = C_i - C_hat_i; epsilon = the ceil((n + 1)(1 - delta))-th smallest
R_i (+infinity if that rank exceeds n).

**Theorem B.** If the test episode's (C_hat, C) is exchangeable with the calibration pairs, then
P(C <= C_hat + epsilon) >= 1 - delta. Consequently: (a) if the policy meets the budget on the estimate, C_hat <= b,
then P(C <= b + epsilon) >= 1 - delta; (b) if it is trained to meet b - epsilon, C_hat <= b - epsilon, then
P(C <= b) >= 1 - delta.

*Proof.* Split conformal: the rank of R_{n+1} among R_1..R_{n+1} is uniform (ties broken at random), so
P(R_{n+1} <= epsilon) >= ceil((n + 1)(1 - delta)) / (n + 1) >= 1 - delta. (a) and (b) follow from C = C_hat + R. QED

*How epsilon is computed here.* From the last 10 learning episodes of each budget-b run (the latest policy phase),
pooled over 3 seeds (R4G/epsilon.json). *Caveats.* (1) Exchangeability: the policy changes during training, and the
b - epsilon policy differs from the b policy on which epsilon was calibrated, so the guarantee is approximate;
the remedy is to recalibrate per phase (alternate training and calibration on fresh episodes of the current policy).
(2) A Lagrangian method meets the constraint only on average and at convergence, so C_hat <= b - epsilon need not
hold on each episode; the empirical check is the mean true cost and the share of episodes with C <= b (R4-G, G1-G3).
(3) For the mean: E[C] = E[C_hat] + E[R], so E[C_hat] <= b - epsilon gives E[C] <= b whenever E[R] <= epsilon,
which holds when the (1 - delta) quantile of R is above its mean (true for the skewed residuals of an optimistic model,
not in general).
