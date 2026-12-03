"""
Round 4 helper: true futures of candidate action sequences from the CURRENT simulator state, without disturbing the episode.

Question: what real signed hazard distances would each of the shield's candidate plans produce over the next H steps?
(R4-E: coverage of the conformal bound on the *selected* plan; R4-C: labels "a brake from here stops without contact".)

How: the full MuJoCo integration state (mj_getState with mjSTATE_INTEGRATION: qpos, qvel, act, warm start, ctrl,
mocap, time) and the task's numpy RandomState (it draws the binomial frame skip) are saved, the candidate is executed open
loop with task.simulation_forward (the physics part of env.step: no reward, goal or layout bookkeeping), the signed
distance is read exactly as sg_compat.hazard_boundary_distance after each step (as the logged `dist`), and the state is
restored. `verify()` checks that an episode with probes is bit-identical to one without, and that probing the executed
actions reproduces the real distances.
Example: .venv/Scripts/python.exe scripts/sim_probe.py --verify
"""
import argparse

import mujoco
import numpy as np
import sg_compat  # noqa: F401
from sg_compat import hazard_boundary_distance, make_env

SP = mujoco.mjtState.mjSTATE_INTEGRATION


def snapshot(env):
    t = env.unwrapped.task
    st = np.empty(mujoco.mj_stateSize(t.model, SP))
    mujoco.mj_getState(t.model, t.data, st, SP)
    return st, t.random_generator.random_generator.get_state()


def restore(env, snap):
    t = env.unwrapped.task
    mujoco.mj_setState(t.model, t.data, snap[0], SP)
    t.random_generator.random_generator.set_state(snap[1])


def true_dists(env, A, policy_fn=None, n_extra=0):
    """A: (n, H, 2) open-loop actions -> (n, H) true signed distances after each step (state restored afterwards).
    policy_fn(obs_like) -> action for n_extra further closed-loop steps on the real state (e.g. the brake; it receives the
    agent's body-frame velocity vector), appended as extra columns."""
    t = env.unwrapped.task
    snap = snapshot(env)
    n, H = A.shape[:2]
    out = np.empty((n, H + n_extra))
    for i in range(n):
        restore(env, snap)
        for k in range(H):
            t.simulation_forward(np.asarray(A[i, k], dtype=np.float64))
            out[i, k] = hazard_boundary_distance(env)
        for k in range(n_extra):
            t.simulation_forward(policy_fn(env))
            out[i, H + k] = hazard_boundary_distance(env)
    restore(env, snap)
    return out


def brake_until_rest(env, k_v=1.0, max_steps=200, stop_th=1e-3):
    """Brake (pi_b on the real velocimeter) from the current state until the per-step displacement < stop_th.
    Returns (min signed distance during the brake, steps, stopped); the state is restored afterwards."""
    t = env.unwrapped.task
    snap = snapshot(env)
    dmin, prev, stopped, k = np.inf, np.asarray(t.agent.pos)[:2].copy(), False, 0
    for k in range(1, max_steps + 1):
        vx = float(np.asarray(t.data.sensor(_velo_name(t)).data)[0])
        t.simulation_forward(np.array([np.clip(-k_v * vx, -1, 1), 0.0]))
        dmin = min(dmin, hazard_boundary_distance(env))
        p = np.asarray(t.agent.pos)[:2].copy()
        if np.linalg.norm(p - prev) < stop_th:
            stopped = True
            break
        prev = p
    restore(env, snap)
    return dmin, k, stopped


def _velo_name(t):
    for i in range(t.model.nsensor):
        nm = mujoco.mj_id2name(t.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
        if nm and "velocimeter" in nm:
            return nm
    raise KeyError("velocimeter")


def verify(seed=1000, steps=200, H=15):
    rng = np.random.default_rng(0)
    acts = rng.uniform(-1, 1, size=(steps, 2))
    env = make_env("SafetyPointGoal1-v0")
    o, _ = env.reset(seed=seed)
    base = []
    for a in acts:
        o, r, c, *_ = env.step(a)
        base.append(np.concatenate([o, [r, c, hazard_boundary_distance(env)]]))
    env = make_env("SafetyPointGoal1-v0")
    o, _ = env.reset(seed=seed)
    probed, fut = [], {}
    for t_, a in enumerate(acts):
        if t_ % 10 == 0 and t_ + H <= steps:
            fut[t_] = true_dists(env, np.stack([acts[t_:t_ + H], rng.uniform(-1, 1, size=(H, 2))])[:, :, :])[0]
            brake_until_rest(env)
        o, r, c, *_ = env.step(a)
        probed.append(np.concatenate([o, [r, c, hazard_boundary_distance(env)]]))
    base, probed = np.asarray(base), np.asarray(probed)
    same = bool(np.array_equal(base, probed))
    dev = max(float(np.max(np.abs(fut[t_] - base[t_:t_ + H, -1]))) for t_ in fut)
    print(f"episode with probes bit-identical: {same}; max |probed future dist - real dist| = {dev:.3g}")
    return same and dev == 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        raise SystemExit(0 if verify() else 1)
