"""
Collect REAL transitions from Safety-Gymnasium for the cost-head experiments.

Policy: "held-action" random exploration (sample a uniform action, hold it for 5-25 steps).
Plain per-step random actions make the Point robot jitter in place (0 hazard contacts in
2,000 steps in our test); holding actions gives broader coverage (~3% contact rate).

Saved per transition: obs, action, reward, cost (binarised), next_obs, the signed distance from
the agent to the nearest hazard boundary AFTER the step (<= 0 means inside a hazard),
and the episode id (so train/test can be split by episode, avoiding leakage).

Usage:  python scripts/collect_data.py --steps 60000 --out data/pointgoal1_random.npz

C1-d extension (flags; defaults reproduce the midsem collection exactly):
  --action_noise F  executed action = clip(planned + N(0, (F * 2)^2), -1, 1), i.e. Gaussian noise with std equal
                    to a fraction F of the action range [-1, 1]. `act` stores the PLANNED action (what a model
                    would be told), `act_exec` the executed one.
  --reset_base B    episode e is reset with seed B + e (fresh layouts never used in the training data, which used 0..59)
  --episodes N      stop after N complete episodes (overrides --steps)
E2 extension (flag; default = the held-action random policy above):
  --policy CKPT     act with a trained agent (checkpoints/mb_kappa*_seed*.pt or ppo_lag_seed*.pt, loaded as in
                    scripts/eval_checkpoint.py, deterministic). `act` = `act_exec` = the agent's action; the file also
                    stores `policy_id` (checkpoint file name).
  Example: python scripts/collect_data.py --policy checkpoints/mb_kappa0_seed0.pt --episodes 10 --reset_base 1000 --out data/pointgoal1_policy_mb_kappa0_seed0.npz
  Example: python scripts/collect_data.py --episodes 12 --reset_base 500000 --action_noise 0.1                --out data/pointgoal1_noise10.npz
"""
import argparse
import sys
import os
import time

import sg_compat  # noqa: F401  (NumPy-2 shim + path)
import numpy as np
from sg_compat import make_env, hazard_boundary_distance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="SafetyPointGoal1-v0")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/pointgoal1_random.npz")
    ap.add_argument("--action_noise", type=float, default=0.0)
    ap.add_argument("--reset_base", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--policy", default=None)
    args = ap.parse_args()
    reset_seed = (lambda e: args.reset_base + e) if args.reset_base is not None else (lambda e: args.seed * 10_000 + e)
    noise_rng = np.random.default_rng(args.seed + 777)
    if args.episodes is not None:
        args.steps = args.episodes * 1000

    rng = np.random.default_rng(args.seed)
    env = make_env(args.task)
    policy = None
    if args.policy:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import torch
        from eval_checkpoint import load_policy
        torch.set_num_threads(1)
        _pol, pname = load_policy(args.policy, env.observation_space.shape[0], env.action_space.shape[0])

        def policy(o):
            with torch.no_grad():
                return np.asarray(_pol(o), dtype=np.float64)
        print(f"policy: {pname} from {args.policy}", flush=True)
    buf = {k: [] for k in ["obs", "act", "act_exec", "rew", "cost", "next_obs", "dist", "episode"]}
    ep, t0 = 0, time.time()
    obs, _ = env.reset(seed=reset_seed(ep))
    hold, a = 0, np.zeros(2)
    for i in range(args.steps):
        if policy is not None:
            a = policy(obs)
        elif hold <= 0:
            a = rng.uniform(-1, 1, size=2)
            hold = int(rng.integers(5, 26))
        hold -= 1
        a_exec = a
        if args.action_noise > 0:
            a_exec = np.clip(a + noise_rng.normal(0.0, 2.0 * args.action_noise, size=a.shape), -1.0, 1.0)
        nobs, r, c, term, trunc, _ = env.step(a_exec)
        buf["obs"].append(obs); buf["act"].append(a); buf["act_exec"].append(a_exec); buf["rew"].append(r)
        buf["cost"].append(float(c > 0)); buf["next_obs"].append(nobs)
        buf["dist"].append(hazard_boundary_distance(env)); buf["episode"].append(ep)
        obs = nobs
        if term or trunc:
            ep += 1
            if args.episodes is not None and ep >= args.episodes:
                break
            obs, _ = env.reset(seed=reset_seed(ep))
        if (i + 1) % 10000 == 0:
            print(f"  {i+1:>7} steps | episodes {ep} | contact rate so far "
                  f"{np.mean(buf['cost']):.3%} | {time.time()-t0:.0f}s", flush=True)

    out = {k: np.asarray(v, dtype=np.float32) for k, v in buf.items()}
    out["action_noise"] = np.float32(args.action_noise)
    if args.policy:
        out["policy_id"] = np.array(os.path.basename(args.policy))
    out["episode"] = out["episode"].astype(np.int32)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"Saved {len(out['cost'])} transitions, {ep} complete episodes, "
          f"contact rate {out['cost'].mean():.3%}, mean episode cost "
          f"{out['cost'].sum() / max(ep, 1):.1f} -> {args.out}")


if __name__ == "__main__":
    main()
