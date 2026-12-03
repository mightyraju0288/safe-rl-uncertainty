r"""
Round 2, Phase 3 (S3_controller): a goal-reaching scripted controller for SafetyPointGoal1, to test the shield on an agent
that actually reaches goals (the midsem agents' unshielded return is about -1.65).

Verified facts (Safety-Gymnasium source, also in docs/ENVIRONMENT_NOTES.md):
  * Point robot actuators (assets/xmls/point.xml): action[0] -> <motor gear="0.3" site="agent"> force along the agent's
    body x axis (forward / backward), ctrlrange [-1, 1]; action[1] -> <velocity gear="0.3" joint z> yaw-velocity actuator on
    the hinge "z", ctrlrange [-1, 1]; positive action[1] turns counter-clockwise (towards +y, the agent's left; checked
    empirically by --verify).
  * Goal lidar = obs[12:28] (results/final/obs_layout.json): pseudo lidar (base_task._obs_lidar_pseudo), 16 bins,
    max_dist 3, aliasing on; EGOCENTRIC (task._ego_xy rotates the world vector into the agent frame); bin i covers bearing
    [i, i+1) * 2 pi / 16 measured counter-clockwise from the agent's forward (+x) axis; the bin of the goal reads
    max(0, 3 - dist)/3, its neighbours i+1 and i-1 read alias * s and (1 - alias) * s, alias = position within the bin.

Controller: bearing b = circular mean of the bin centres (i + 0.5) * 2 pi / 16 weighted by the (clipped to [0, 1]) bin
readings, wrapped to (-pi, pi]; if all readings are 0 (goal farther than 3), b = 0 (drive forward).
action = clip([k_f * max(cos b, 0), k_t * b], -1, 1). Works on a single observation or a batch, numpy or torch, so the
shield can roll it forward on decoded imagined observations exactly as it does the learned actor.

Gains are tuned ONLY on reset seeds 2000-2019 (disjoint from evaluation seeds 1000-1049) by grid search on mean
unshielded return, then frozen below (K_F, K_T) and never retuned.

Outputs: results/final/followup2/S3_controller/verify.json (--verify), tuning_grid.json (--tune)
Examples: python scripts/scripted_controller.py --verify
          python scripts/scripted_controller.py --tune --jobs 4
"""
import argparse
import os

import final_common as fc
import numpy as np
import torch

GOAL = slice(12, 28)
NB = 16
CENTRES = (np.arange(NB) + 0.5) * 2 * np.pi / NB
# Frozen gains (set from the --tune grid on reset seeds 2000-2019; see tuning_grid.json and docs/PREREGISTRATION.md).
K_F, K_T = 1.0, 4.0   # frozen 2026-11-21: best of the 4 x 5 grid (mean return 21.92, cost 78.95 on seeds 2000-2019)
OUT = os.path.join(fc.FOLLOWUP2, "S3_controller")


def bearing(obs):
    """Goal bearing (radians, (-pi, pi], counter-clockwise from forward) from raw observation(s) (..., 60)."""
    if torch.is_tensor(obs):
        w = obs[..., GOAL].clamp(0, 1)
        c = torch.as_tensor(CENTRES, dtype=obs.dtype, device=obs.device)
        x, y = (w * torch.cos(c)).sum(-1), (w * torch.sin(c)).sum(-1)
        return torch.where(w.sum(-1) > 0, torch.atan2(y, x), torch.zeros_like(x))
    w = np.clip(np.asarray(obs)[..., GOAL], 0, 1)
    x, y = (w * np.cos(CENTRES)).sum(-1), (w * np.sin(CENTRES)).sum(-1)
    return np.where(w.sum(-1) > 0, np.arctan2(y, x), 0.0)


def act(obs, k_f=None, k_t=None):
    k_f = K_F if k_f is None else k_f
    k_t = K_T if k_t is None else k_t
    b = bearing(obs)
    if torch.is_tensor(obs):
        return torch.stack([k_f * torch.cos(b).clamp(min=0), k_t * b], -1).clamp(-1, 1)
    return np.clip(np.stack([k_f * np.maximum(np.cos(b), 0), k_t * b], -1), -1, 1).astype(np.float32)


def make_policy(k_f=None, k_t=None):
    """Policy with the shield_eval interface: raw obs tensor (B, 60) -> action tensor (B, 2)."""
    if (K_F if k_f is None else k_f) is None:
        raise RuntimeError("controller gains are not frozen yet: run --tune and set K_F, K_T")
    return lambda o: act(o, k_f, k_t)


_ENV = None


def episode(seed, k_f, k_t):
    global _ENV
    if _ENV is None:                     # one environment per process (MuJoCo env creation is memory-hungry)
        from sg_compat import make_env
        _ENV = make_env("SafetyPointGoal1-v0")
    env = _ENV
    from shield_eval import reset_env
    o, _ = reset_env(env, seed)
    R = C = 0.0
    goals = 0
    while True:
        o, r, c, term, trunc, info = env.step(act(o, k_f, k_t))
        R += r; C += float(c > 0)
        goals += int(r > 0.5)        # a goal reward (+1) dominates the dense term in that step
        if term or trunc:
            return dict(reset_seed=seed, ret=float(R), cost=C, goal_steps=goals)


def _grid_job(a):
    k_f, k_t, seeds = a
    torch.set_num_threads(1)
    eps = [episode(s, k_f, k_t) for s in seeds]
    return dict(k_f=k_f, k_t=k_t, mean_return=float(np.mean([e["ret"] for e in eps])),
                mean_cost=float(np.mean([e["cost"] for e in eps])), episodes=eps)


def verify(args):
    """Empirical check of the bearing estimate and of the rotation sign."""
    from sg_compat import make_env
    env = make_env("SafetyPointGoal1-v0")
    task = env.unwrapped.task
    rng = np.random.default_rng(0)
    errs, rot = [], []
    for s in range(5):
        o, _ = env.reset(seed=3000 + s)
        for t in range(200):
            g = task._ego_xy(np.asarray(task.goal.pos)[:2])
            if np.linalg.norm(g) < 3:
                true_b = np.arctan2(g[1], g[0])
                errs.append(float(np.abs(np.angle(np.exp(1j * (bearing(o) - true_b))))))
            o, *_ = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
        # rotation sign: yaw change under action [0, +0.5] for 20 steps
        yaw = lambda: float(np.arctan2(task.agent.mat[1, 0], task.agent.mat[0, 0]))  # noqa: E731
        y0 = yaw()
        for _ in range(20):
            env.step(np.array([0.0, 0.5], np.float32))
        rot.append(float(np.angle(np.exp(1j * (yaw() - y0)))))
    res = fc.result_header(args, 0, "cpu", dict(bearing_abs_err_rad=dict(mean=float(np.mean(errs)), max=float(np.max(errs)), n=len(errs)),
                                               yaw_change_under_plus_turn=rot, positive_turn_is_ccw=bool(np.all(np.asarray(rot) > 0))))
    fc.save_json(os.path.join(OUT, "verify.json"), res)
    print(f"bearing |error| mean {np.mean(errs):.4f} max {np.max(errs):.4f} rad (n={len(errs)}); yaw change under +0.5 turn: "
          f"{np.round(rot, 3).tolist()} -> positive is CCW: {res['positive_turn_is_ccw']}")


def tune(args):
    path = os.path.join(OUT, "tuning_grid.json")
    if fc.done(path, args.force):
        return
    seeds = list(range(2000, 2020 if not args.quick else 2002))
    grid = [(kf, kt, seeds) for kf in (0.25, 0.5, 0.75, 1.0) for kt in (0.25, 0.5, 1.0, 2.0, 4.0)]
    if args.quick:
        grid = grid[:2]
    from multiprocessing import Pool
    with Pool(args.jobs) as p:
        rows = p.map(_grid_job, grid)
    best = max(rows, key=lambda r: r["mean_return"])
    res = fc.result_header(args, 0, "cpu", dict(tuning_seeds=seeds, grid=rows, best=dict(k_f=best["k_f"], k_t=best["k_t"],
                                                                                         mean_return=best["mean_return"],
                                                                                         mean_cost=best["mean_cost"])))
    fc.save_json(path if not args.quick else path.replace(".json", "_quick.json"), res)
    for r in rows:
        print(f"k_f {r['k_f']:.2f} k_t {r['k_t']:.2f}: return {r['mean_return']:.2f} cost {r['mean_cost']:.1f}")
    print("best:", res["best"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.verify:
        verify(args)
    if args.tune:
        tune(args)
