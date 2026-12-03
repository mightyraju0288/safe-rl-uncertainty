"""
Round 4 (R4-A): the backup policy pi_b ("brake to a stop") for the returnable shield, and its measurement in the simulator.

Question: does the Point robot actually stop under pi_b, and what are its stopping time and stopping distance (it has
momentum)? The returnable shield needs a stopping horizon H_b (steps) that holds for every speed the robot reaches.

Policy (Point robot, docs/ENVIRONMENT_NOTES.md: action[0] = forward force along the body x axis, action[1] = yaw-velocity actuator):
    pi_b(o) = [ clip(-k_v * v_x(o), -1, 1),  0 ]
with v_x = obs[3] (velocimeter, body-frame forward velocity). action[1] = 0 commands zero yaw rate. The lateral velocity
cannot be actuated (no lateral force); it is damped by the simulator only, so the measurement checks the full planar speed.
The same function runs on numpy arrays (real env) and on torch tensors (decoded imagined observations in the shield).

Measurement (--measure): reset seeds 3000-3019 (disjoint from evaluation 1000-1049 and S3 tuning 2000-2019). Each
scenario holds a constant action (forward u in {0.5, 1.0}, turn w in {0, 0.5}) for n in {10, 25, 50} steps to build up
speed, then applies the backup for 60 steps. Per run: speed at brake onset (planar, from the agent's true position
differences), steps until the per-step displacement stays below 1e-3 (also 0.01, 0.05), distance travelled after brake onset,
and drift over the last 20 steps (does it stay stopped). Gains k_v in {1, 2, 5, 10, 20} and "coast" (zero action) are
compared; the pre-registered choice is the gain with the smallest worst-case stopping time (ties: smallest worst-case
distance). Finding (first run): forward force is limited to +-0.05 (point.xml forcerange), so every gain >= ~1 is the
same bang-bang brake, and a robot that was turning keeps creeping sideways (no lateral actuator, weak force-limited
yaw damping) for > 60 steps. The backup therefore has a two-part terminal condition: H_b = worst-case number of steps
until the per-step displacement stays below 0.01 ("slow"), and r_res = worst-case further path length over the next
200 - H_b steps (the creep). Choice: the gain with the smallest H_b (ties: smallest r_res). 200 braking steps per run.

Outputs: results/final/round4/R4A_backup/backup_measure{_quick}.json (every run, per-gain summary, chosen gain, H_b)
Example: .venv/Scripts/python.exe scripts/backup_policy.py --measure [--quick]
"""
import argparse
import os

import sg_compat  # noqa: F401
import numpy as np

STOP_TH = 1e-3         # "stopped": per-step displacement below this for the rest of the run
V_X = 3                 # obs index of the body-frame forward velocity (velocimeter x), results/final/obs_layout.json

# Frozen after the measurement: the chosen gain, the slow-down horizon H_b and the residual creep r_res are read from
# results/final/round4/R4A_backup/backup_measure.json (never typed by hand). load_frozen() fills FROZEN.
FROZEN = dict(k_v=None, H_b=None, r_res=None)


def load_frozen(path=None):
    import json
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "final", "round4",
                            "R4A_backup", "backup_measure.json")
    d = json.load(open(path))
    FROZEN.update(k_v=float(d["chosen_gain"]), H_b=int(d["H_b"]), r_res=float(d["r_res"]))
    return dict(FROZEN)


def brake(obs, k_v=None):
    """pi_b on a batch of observations (..., 60), numpy or torch; returns actions (..., 2) of the same type."""
    k = FROZEN["k_v"] if k_v is None else k_v
    if k is None:
        raise RuntimeError("backup gain not frozen yet: run --measure and set FROZEN")
    try:
        import torch
        if isinstance(obs, torch.Tensor):
            a0 = (-k * obs[..., V_X]).clamp(-1.0, 1.0)
            return torch.stack([a0, torch.zeros_like(a0)], -1)
    except ImportError:
        pass
    obs = np.asarray(obs, dtype=np.float32)
    a0 = np.clip(-k * obs[..., V_X], -1.0, 1.0)
    return np.stack([a0, np.zeros_like(a0)], -1).astype(np.float32)


def _pos(env):
    return np.asarray(env.unwrapped.task.agent.pos, dtype=np.float64)[:2]


def measure_run(env, seed, u, w, n_drive, gain, n_brake=200):
    """One scenario: drive with constant (u, w) for n_drive steps, then brake (gain = float or 'coast')."""
    o, _ = env.reset(seed=seed)
    for _ in range(n_drive):
        o, *_ = env.step(np.array([u, w], np.float32))
    p_prev = _pos(env)
    # speed at onset from the last driving step
    o2 = o
    speeds, positions = [], [p_prev]
    v0 = float(np.linalg.norm(o[3:5]))
    for _ in range(n_brake):
        a = np.zeros(2, np.float32) if gain == "coast" else brake(o2, gain)
        o2, *_ = env.step(a)
        p = _pos(env)
        speeds.append(float(np.linalg.norm(p - positions[-1])))
        positions.append(p)
    speeds = np.array(speeds)

    def stop_step(th):
        below = speeds < th
        for i in range(len(below)):
            if below[i:].all():
                return i + 1
        return None

    return dict(seed=seed, u=u, w=w, n_drive=n_drive, gain=gain, v0_velocimeter=v0,
                step_dist_at_onset=float(np.linalg.norm(positions[1] - positions[0])),
                stop_steps=stop_step(STOP_TH), stop_steps_001=stop_step(0.01), stop_steps_005=stop_step(0.05),
                stop_distance=float(np.linalg.norm(positions[-1] - positions[0])),
                path_length=float(speeds.sum()), drift_last20=float(np.linalg.norm(positions[-1] - positions[-21])),
                speeds=[round(float(x), 6) for x in speeds])


def measure(args):
    import final_common as fc
    from sg_compat import make_env
    out = os.path.join(fc.RES, "round4", "R4A_backup", f"backup_measure{'_quick' if args.quick else ''}.json")
    seeds = list(range(3000, 3002 if args.quick else 3020))
    gains = [1.0, 2.0, 5.0, 10.0, 20.0, "coast"]
    scen = [(u, w, n) for u in (0.5, 1.0) for w in (0.0, 0.5) for n in ((10, 50) if args.quick else (10, 25, 50))]
    env = make_env("SafetyPointGoal1-v0")
    runs = []
    for g in gains:
        for s in seeds:
            for (u, w, n) in scen:
                runs.append(measure_run(env, s, u, w, n, g))
        print(f"gain {g}: done {len(seeds) * len(scen)} runs", flush=True)
    summ = {}
    for g in gains:
        R = [r for r in runs if r["gain"] == g]
        st = [r["stop_steps"] for r in R]
        stopped = [x for x in st if x is not None]
        summ[str(g)] = dict(n=len(R), n_stopped=len(stopped), max_stop_steps=max(stopped) if stopped else None,
                            mean_stop_steps=float(np.mean(stopped)) if stopped else None,
                            max_stop_steps_001=max([r["stop_steps_001"] for r in R if r["stop_steps_001"] is not None], default=None),
                            max_stop_distance=float(max(r["stop_distance"] for r in R)),
                            mean_stop_distance=float(np.mean([r["stop_distance"] for r in R])),
                            max_drift_last20=float(max(r["drift_last20"] for r in R)),
                            max_v0=float(max(r["v0_velocimeter"] for r in R)),
                            max_step_dist_at_onset=float(max(r["step_dist_at_onset"] for r in R)))
    for g in gains:
        R = [r for r in runs if r["gain"] == g]
        hb = [r["stop_steps_001"] for r in R]
        if all(x is not None for x in hb):
            H_b = max(hb)
            summ[str(g)]["H_b_slow"] = H_b
            summ[str(g)]["residual_after_H_b"] = float(max(sum(r["speeds"][H_b:]) for r in R))
            summ[str(g)]["max_step_after_H_b"] = float(max(max(r["speeds"][H_b:]) for r in R))
            summ[str(g)]["dist_by_H_b"] = float(max(sum(r["speeds"][:H_b]) for r in R))
    ok = [g for g in gains if g != "coast" and "H_b_slow" in summ[str(g)]]
    choice = min(ok, key=lambda g: (summ[str(g)]["H_b_slow"], summ[str(g)]["residual_after_H_b"])) if ok else None
    res = fc.result_header(args, 0, "cpu", dict(seeds=seeds, scenarios=scen, gains=[str(g) for g in gains], threshold=STOP_TH,
                                                 runs=runs, summary=summ, chosen_gain=choice,
                                                 H_b=summ[str(choice)]["H_b_slow"] if choice is not None else None,
                                                 r_res=summ[str(choice)]["residual_after_H_b"] if choice is not None else None))
    fc.save_json(out, res)
    for g in gains:
        s = summ[str(g)]
        print(f"gain {g!s:>5}: stopped {s['n_stopped']}/{s['n']}  max stop {s['max_stop_steps']} steps (0.01: {s['max_stop_steps_001']})"
              f"  max dist {s['max_stop_distance']:.3f}  max drift {s['max_drift_last20']:.4f}  max v0 {s['max_v0']:.3f}")
    for g in gains:
        if "H_b_slow" in summ[str(g)]:
            s = summ[str(g)]
            print(f"gain {g!s:>5}: H_b(slow, <0.01/step) {s['H_b_slow']}  distance by H_b {s['dist_by_H_b']:.3f}  residual after H_b "
                  f"{s['residual_after_H_b']:.3f} (max step {s['max_step_after_H_b']:.4f})")
    print(f"chosen gain {choice}, H_b = {res['H_b']}, r_res = {res['r_res']} -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.measure:
        measure(args)


if __name__ == "__main__":
    main()
