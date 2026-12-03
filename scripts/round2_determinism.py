r"""
Round 2, Phase 0: why is the unshielded baseline C0 not matched by a shield that never intervenes (C4 with 0 interventions)?

Question: (1) is C0 itself bit-reproducible (two identical runs)? (2) does the actor's action computed on the shield's
batched path (row 0 of a batch of identical observations, as in shield_eval.Shield.__call__) differ from the direct path
(batch of 1), and by how much, along a real C0 trajectory?

Inputs : checkpoints/<agent>.pt; SafetyPointGoal1-v0 with reset seed --reset_seed.
Outputs: results/final/followup2/P0_diagnosis/determinism_<agent>.json
Example: python scripts/round2_determinism.py --agent checkpoints/mb_kappa1_seed1.pt --reset_seed 1000
"""
import argparse
import os

import final_common as fc
import numpy as np
import torch
from sg_compat import make_env

from shield_eval import load_agent


def run_c0(policy, seed, dev):
    env = make_env("SafetyPointGoal1-v0")
    o, _ = env.reset(seed=seed)
    acts, R, C = [], 0.0, 0.0
    while True:
        with torch.no_grad():
            a = policy(torch.as_tensor(o, dtype=torch.float32, device=dev)[None])[0].cpu().numpy()
        acts.append(a)
        o, r, c, term, trunc, _ = env.step(a)
        R += r; C += float(c > 0)
        if term or trunc:
            break
    return np.asarray(acts), R, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="checkpoints/mb_kappa1_seed1.pt")
    ap.add_argument("--reset_seed", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    name = os.path.basename(args.agent)[:-3]
    path = os.path.join(fc.FOLLOWUP2, "P0_diagnosis", f"determinism_{name}.json")
    if fc.done(path, args.force):
        return
    dev = fc.get_device(args.device)
    policy = load_agent(args.agent, dev)
    a1, R1, C1 = run_c0(policy, args.reset_seed, dev)
    a2, R2, C2 = run_c0(policy, args.reset_seed, dev)
    res = fc.result_header(args, args.reset_seed, dev, dict(agent=name))
    res["c0_twice"] = dict(bit_identical_actions=bool(np.array_equal(a1, a2)), return_run1=R1, return_run2=R2, cost_run1=C1,
                           cost_run2=C2, steps=int(len(a1)))
    # batched vs direct along the C0 trajectory (first --steps steps)
    env = make_env("SafetyPointGoal1-v0")
    o, _ = env.reset(seed=args.reset_seed)
    rows = {b: [] for b in (33, 65)}
    for t in range(args.steps):
        x = torch.as_tensor(o, dtype=torch.float32, device=dev)[None]
        with torch.no_grad():
            direct = policy(x)[0].cpu().numpy()
            for b in rows:
                rows[b].append(float(np.abs(policy(x.expand(b, -1))[0].cpu().numpy() - direct).max()))
        o, *_ = env.step(direct)
    res["batched_vs_direct"] = {f"batch{b}": dict(max_abs_diff_per_step=v, max=max(v), mean=float(np.mean(v)),
                                                  frac_steps_nonzero=float(np.mean(np.asarray(v) > 0))) for b, v in rows.items()}
    fc.save_json(path, res)
    print(f"[P0 {name}] C0 twice bit-identical: {res['c0_twice']['bit_identical_actions']} (cost {C1:.0f} vs {C2:.0f}); "
          + " | ".join(f"{k}: max |da| {v['max']:.2e}, nonzero {v['frac_steps_nonzero']:.2f}" for k, v in res["batched_vs_direct"].items()),
          flush=True)


if __name__ == "__main__":
    main()
