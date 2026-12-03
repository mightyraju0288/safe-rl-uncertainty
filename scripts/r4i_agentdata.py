"""
Round 4, R4-I: calibrate the conformal bound on each agent's OWN driving data instead of random-policy data.

Question: the plain quantiles q_k come from logged random-policy actions on the 12 calibration layouts. The shield
evaluates plans of a trained agent, whose states and actions are distributed differently. Does the random-data bound
under-cover on agent data, and does an agent-calibrated bound change the shield's closed-loop outcome (condition C10,
scripts/shield_r4x.py)?

Collection (--collect): the agent drives UNSHIELDED (batched actor path as C0s: row 0 of a batch of 33 identical
observations) on reset seeds 4000-4017 (18 new layouts, disjoint from the evaluation seeds 1000-1049 and from R4-E's
2000-2109): episodes 0-11 = calibration, 12-17 = test. Stored: observations (with the final one), actions, signed
distance after each step, cost, episode id.
Quantiles (agent_quantiles): D_aux model + A-1 head of the safety seed, H = 15 windows (stride 2) of the agent's own
logged actions on its calibration episodes, plain split conformal |error| quantile at alpha = delta / H (delta = 0.1),
exactly as shield_eval.quantiles does on random data. Coverage report on the test episodes for q_random and q_agent.

Outputs: results/final/round4/R4I/agentdata_{agent}[_quick].npz, results/final/round4/R4I/quantiles_{agent}_s{seed}[_quick].json
Example: .venv/Scripts/python.exe scripts/r4i_agentdata.py --agent checkpoints/mb_kappa0_seed0.pt --collect
         .venv/Scripts/python.exe scripts/r4i_agentdata.py --agent scripted --quantiles --safety_seed 1
"""
import argparse
import json
import os

import final_common as fc
import numpy as np
import torch
from sg_compat import hazard_boundary_distance, make_env

import conformal_ext as cx
from rollout_eval import evaluate, load_heads
from shield_eval import agent_name, load_agent, quantiles, reset_env
from train_dynamics import load_model

OUT = os.path.join(fc.RES, "round4", "R4I")
SEED0, N_CAL, N_TEST, H, DELTA = 4000, 12, 6, 15, 0.1


def data_path(agent, quick=False):
    return os.path.join(OUT, f"agentdata_{agent_name(agent)}{'_quick' if quick else ''}.npz")


def collect(agent, quick=False):
    path = data_path(agent, quick)
    if os.path.exists(path):
        print(f"[skip] {path}")
        return
    torch.manual_seed(0); torch.set_num_threads(1)
    policy = load_agent(agent, torch.device("cpu"))
    env = make_env("SafetyPointGoal1-v0")
    O, A, Dd, C, E = [], [], [], [], []
    n_ep = 2 if quick else N_CAL + N_TEST
    for e in range(n_ep):
        o, _ = reset_env(env, SEED0 + e)
        obs = [o]
        t = 0
        while True:
            with torch.no_grad():
                a = policy(torch.as_tensor(o, dtype=torch.float32)[None].expand(33, -1))[0].numpy()
            o, r, c, term, trunc, _ = env.step(a)
            obs.append(o); A.append(a); Dd.append(hazard_boundary_distance(env)); C.append(float(c > 0)); E.append(e)
            t += 1
            if term or trunc or (quick and t >= 200):
                break
        O.append(np.asarray(obs, np.float32))
        print(f"[R4I {agent_name(agent)}] episode {e}: {t} steps, cost {sum(C[-t:]):.0f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(path, obs_ep=np.concatenate(O), ep_len=np.asarray([len(x) - 1 for x in O]),
                        act=np.asarray(A, np.float32), dist=np.asarray(Dd, np.float32), cost=np.asarray(C, np.float32),
                        episode=np.asarray(E, np.int32))


def load_agentdata(agent, quick=False):
    z = np.load(data_path(agent, quick))
    obs, nobs, off = [], [], 0
    for L in z["ep_len"]:
        x = z["obs_ep"][off:off + L + 1]
        obs.append(x[:-1]); nobs.append(x[1:]); off += L + 1
    return dict(obs=np.concatenate(obs), next_obs=np.concatenate(nobs), act=z["act"], dist=z["dist"], cost=z["cost"],
                episode=z["episode"])


def agent_quantiles(agent, seed, quick=False):
    """Plain quantiles on the agent's calibration episodes; cached. Also coverage of q_random and q_agent on its test
    episodes (per step k and pooled)."""
    path = os.path.join(OUT, f"quantiles_{agent_name(agent)}_s{seed}{'_quick' if quick else ''}.json")
    if os.path.exists(path):
        return json.load(open(path))
    D = load_agentdata(agent, quick)
    heads = load_heads(seed, False)
    model, dn, _ = load_model(os.path.join(fc.CKPT, f"dyn_D_aux_seed{seed}.pt"), "cpu")
    ids = np.unique(D["episode"])
    cal_ids, te_ids = (ids[:1], ids[1:]) if quick else (ids[:N_CAL], ids[N_CAL:])
    alpha, cap = DELTA / H, heads["cap"]

    def errs(ids_):
        st = fc.windows(D["episode"], H, mask=fc.mask_of(D["episode"], ids_), stride=2)
        R = evaluate(model, dn, heads, D, st, H=H)
        return cx.pred_of(R, "head") - np.minimum(R["d_true"], cap), len(st)
    e_cal, n_cal = errs(cal_ids)
    e_te, n_te = errs(te_ids)
    q_agent = [cx.q_at(np.sort(np.abs(e_cal[:, k])), alpha) for k in range(H)]
    q_rand = quantiles("D_aux", seed, False, DELTA, H, 2, "cpu")["head"]["plain"]       # cached Round-1 file, read only
    cov = lambda q: [float(np.mean(e_te[:, k] <= q[k])) for k in range(H)]  # noqa: E731
    out = dict(agent=agent_name(agent), seed=seed, alpha=alpha, n_cal=n_cal, n_test=n_te, q_agent=q_agent, q_random=q_rand,
               cov_test_random=cov(q_rand), cov_test_agent=cov(q_agent),
               cov_test_random_pooled=float(np.mean(np.mean(e_te <= np.asarray(q_rand)[None], 0))),
               cov_test_agent_pooled=float(np.mean(np.mean(e_te <= np.asarray(q_agent)[None], 0))),
               miscov_cells_test_random=int((e_te > np.asarray(q_rand)[None]).sum()),
               miscov_cells_test_agent=int((e_te > np.asarray(q_agent)[None]).sum()), cells_test=int(e_te.size),
               cal_ids=cal_ids.tolist(), test_ids=te_ids.tolist())
    fc.save_json(path, out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--agent", default="checkpoints/mb_kappa0_seed0.pt")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--quantiles", action="store_true")
    ap.add_argument("--safety_seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.collect:
        collect(args.agent, args.quick)
    if args.quantiles:
        r = agent_quantiles(args.agent, args.safety_seed, args.quick)
        print({k: r[k] for k in ("n_cal", "cov_test_random_pooled", "cov_test_agent_pooled", "alpha")})


if __name__ == "__main__":
    main()
