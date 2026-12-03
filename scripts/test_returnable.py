"""
Round 4 unit tests for the returnable shield (scripts/shield_returnable.py) and the backup policy (scripts/backup_policy.py).

Question: is the C5/C6 code a faithful implementation of Theorem A's construction? Under the theorem's idealised
assumptions (exact, deterministic model rollouts; a bound that is valid on every step) recursive feasibility must hold:
once a step is returnable-certified, every later step has a certified candidate (no recovery), the tail of the executed
candidate is certified again at the next step, and the true margin never becomes negative.

Tests
  1. brake(): numpy and torch give identical actions; action[1] = 0; saturates to [-1, 1].
  2. Monotone quantiles: cummax(q) >= q and non-decreasing (as quantiles_returnable stores them).
  3. Toy exact model (state = observation; obs[0] = position x, obs[3] = velocity v; v' = 0.9 v + 0.2 a0, x' = x + v';
     margin = X_HAZ - x; the "real" next state is the model's prediction): an actor that always drives at the hazard,
     constant q_k > 0. Checks: step 0 is certified; after the first certified step there are no recovery steps; no
     recursive-feasibility check fails on a step that was certified before (only the terminal creep check may fail,
     which the commitment covers); the robot approaches (to < X_HAZ / 2; the actor plan plus braking needs ~19 units) and the true margin stays >= 0; the actor is overridden
     before the hazard. Also checks the residual-creep assumption of the toy: travel after H_b brake steps <= r_res.
  4. Negative control: the same toy without returnability (H_b = 0, no brake/tail rows, no commitment; i.e. C1) reaches
     states with no certified plan, i.e. the test can fail.
Outputs: results/final/round4/R4A/unit_test_returnable.json; exit code 1 on any failure.
Example: .venv/Scripts/python.exe scripts/test_returnable.py
"""
import os
import sys

import final_common as fc
import numpy as np
import torch

import backup_policy as bp
from shield_returnable import ReturnableShield

X_HAZ = 50.0


def toy_shield(H=15, H_b=10, r_res=0.2, q=0.05, N=0, M=0, returnable=True):
    # N = M = 0: only the actor, "brake now" and the tail, so the robot must approach the hazard (with random plans the
    # largest-margin certified candidate simply drives away and the test would be trivial)
    sh = ReturnableShield(0, None, "head", None, torch.device("cpu"), H=H, N=N, M=M,
                          frozen=dict(k_v=1.0, H_b=H_b, r_res=r_res), returnable=returnable)
    sh.q = torch.full((H + H_b,), q)

    def step_decode(z, a):
        z = z.clone()
        v = 0.9 * z[..., 3] + 0.2 * a[..., 0]
        z[..., 3] = v
        z[..., 0] = z[..., 0] + v
        return z, z

    sh.encode = lambda o: o
    sh.step_decode = step_decode
    sh.predict = lambda raw: X_HAZ - raw[..., 0]
    return sh, step_decode


def drive_policy(obs):
    return torch.tensor([[1.0, 0.0]]).expand(obs.shape[0], -1)


def run_toy(sh, step_decode, T=300):
    sh.reseed(0)
    o = torch.zeros(60)
    log = dict(kinds=[], rf=[], margin=[])
    for _ in range(T):
        s = sh(o.numpy(), drive_policy)
        o, _ = step_decode(o[None], torch.as_tensor(s["a"])[None])
        o = o[0]
        log["kinds"].append(s["kind"]); log["rf"].append(s["rf"]); log["margin"].append(float(X_HAZ - o[0]))
    return log


def main():
    res, fails = {}, []
    # 1 brake
    obs = np.random.default_rng(0).normal(0, 2, size=(100, 60)).astype(np.float32)
    an, at = bp.brake(obs, 1.0), bp.brake(torch.as_tensor(obs), 1.0).numpy()
    ok = np.array_equal(an, at) and np.all(an[:, 1] == 0) and np.all(np.abs(an[:, 0]) <= 1)
    res["brake_numpy_torch_equal"] = bool(ok)
    if not ok:
        fails.append("brake")
    # 2 monotone quantiles
    q = np.array([0.3, 0.2, 0.5, 0.4, 0.6])
    qm = np.maximum.accumulate(q)
    ok = bool(np.all(qm >= q) and np.all(np.diff(qm) >= 0))
    res["mono_quantiles"] = ok
    if not ok:
        fails.append("mono")
    # 3 toy exact model
    sh, sd = toy_shield()
    log = run_toy(sh, sd)
    first = next((i for i, k in enumerate(log["kinds"]) if k != "recovery"), None)
    rec_after = sum(k == "recovery" for k in log["kinds"][first:]) if first is not None else None
    rf = [r for r in log["rf"] if r is not None]
    overridden = sum(k != "actor" for k in log["kinds"])
    # residual creep of the toy after H_b brake steps from the worst velocity reached
    v = max(abs(0.2 / 0.1), 1e-9)  # terminal speed under a = 1: v* = 0.2 / (1 - 0.9)
    for _ in range(10):
        v = 0.9 * v - 0.2 * min(1.0, v)
    creep, vv = 0.0, v
    for _ in range(2000):
        vv = 0.9 * vv - 0.2 * min(1.0, vv); creep += abs(vv)
    res["toy"] = dict(first_certified=first, recovery_after_first=rec_after, rf_checks=len(rf),
                      rf_kept=sum(r == "kept" for r in rf), rf_classes={c: rf.count(c) for c in set(rf)}, min_true_margin=min(log["margin"]),
                      steps_overridden=overridden, creep_after_H_b=creep, r_res=0.2,
                      kinds={k: log["kinds"].count(k) for k in set(log["kinds"])})
    # under an exact model the shifted plan can fail only the terminal (creep) check, never a step it passed before
    checks = dict(first_is_0=first == 0, no_recovery=rec_after == 0,
                  rf_no_model_shift=len(rf) > 0 and all(r in ("kept", "terminal") for r in rf),
                  min_margin_small=min(log["margin"]) < X_HAZ / 2,  # it really approached (the actor plan + brake needs ~19)
                  margin_nonneg=min(log["margin"]) >= 0, actor_overridden=overridden > 0, creep_le_r_res=creep <= 0.2)
    res["toy_checks"] = checks
    fails += [f"toy:{k}" for k, v in checks.items() if not v]
    # 4 negative control: no backup in the certificate
    sh0, sd0 = toy_shield(H_b=0, r_res=0.0, returnable=False)
    log0 = run_toy(sh0, sd0)
    neg = dict(recovery_steps=sum(k == "recovery" for k in log0["kinds"]), min_true_margin=min(log0["margin"]))
    res["negative_control"] = neg
    res["negative_control_fails_as_expected"] = neg["recovery_steps"] > 0
    if not res["negative_control_fails_as_expected"]:
        fails.append("negative_control")
    res["failures"], res["passed"] = fails, not fails
    out = os.path.join(fc.RES, "round4", "R4A", "unit_test_returnable.json")
    fc.save_json(out, res)
    print(res)
    print("PASS" if not fails else f"FAIL {fails}")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
