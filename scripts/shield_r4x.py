"""
Round 4 closed-loop conditions built on the C1 shield of shield_eval.py (EVALUATION ONLY; shield_eval.py is unchanged).

  C7   Recovery RL (R4-D): execute the actor's action unless Q_risk(s, a_actor) > eps_risk; then pi_rec(s) = argmin over a
       17 x 17 action grid of Q_risk(s, a) (scripts/r4d_risk.py). No conformal shield. The actor action is taken from the
       same batched path as C0s (row 0 of 33 identical observations) and the C0s shadow shield is still computed (same
       random streams), so C7 equals C0s exactly until the critic first switches.
  C8   C1 + risk-critic recovery (R4-D): C1 unchanged on certified steps; on recovery steps (no certified candidate) execute
       pi_rec(s) instead of the first action of argmax_c min_k L_k. Compare with C1 (random fallback) and C1 + CEM (S4).
  C10  C1 with quantiles calibrated on the agent's own driving data (R4-I, scripts/r4i_agentdata.py).
  C11  C1 with selection-aware quantiles q_sel from R4-E (results/final/round4/R4E/q_sel_s{seed}.json, written by
       scripts/summarize_round4.py from the "cal" probes).
All conditions use the per-episode seeding of shield_eval.py --exp_id (torch.manual_seed(1_000_003 * seed + reset seed),
shield.reseed(reset seed)), so episodes pair with the Round-2 C0s / C1 logs and with each other.
Logged per episode: the S2 fields, plus steps / contacts on recovery steps (C8: steps where pi_rec acted) and on risk
switches (C7).

Outputs: results/final/round4/R4X/R4X_{agent}_{cond}_s{seed}[_quick].json (+ .partial for resume)
Example: .venv/Scripts/python.exe scripts/shield_r4x.py --agent checkpoints/mb_kappa0_seed0.pt --cond C8 --safety_seed 0
"""
import argparse
import json
import os
import time

import final_common as fc
import numpy as np
import torch
from sg_compat import make_env

from r4d_risk import RiskAgent
from shield_eval import Shield, agent_name, load_agent, quantiles, reset_env

OUT = os.path.join(fc.RES, "round4", "R4X")
CONDS_X = {"C7": "Recovery RL (Q_risk switch, grid recovery)", "C8": "C1 + Q_risk recovery on recovery steps",
           "C10": "C1 with agent-data quantiles", "C11": "C1 with selection-aware quantiles (R4-E)"}


def q_for(cond, agent, seed, quick):
    if cond == "C10":
        import r4i_agentdata as r4i
        return r4i.agent_quantiles(agent, seed, quick)["q_agent"]
    if cond == "C11":
        return json.load(open(os.path.join(fc.RES, "round4", "R4E", f"q_sel_s{seed}{'_quick' if quick else ''}.json")))["q_sel"]
    return None


def run(args, dev, partial=None):
    torch.manual_seed(args.safety_seed); np.random.seed(args.safety_seed)
    policy = load_agent(args.agent, dev)
    qs = quantiles("D_aux", args.safety_seed, False, 0.1, 15, 2, "cpu")           # cached Round-1 file, read only
    qc = q_for(args.cond, args.agent, args.safety_seed, args.quick)
    if qc is not None:
        qs = dict(qs, head=dict(qs["head"], plain=qc))
    shield = Shield(args.safety_seed, "D_aux", "head", "plain", qs, False, dev, H=15, shadow=args.cond == "C7")
    risk = RiskAgent(args.safety_seed, dev, args.quick) if args.cond in ("C7", "C8") else None
    env = make_env("SafetyPointGoal1-v0")
    eps = []
    if partial and os.path.exists(partial):
        eps = json.load(open(partial))["episodes"]
        print(f"[resume] {len(eps)} episodes", flush=True)
    for e in range(len(eps), args.episodes):
        rs = args.reset_seed + e
        torch.manual_seed(1_000_003 * args.safety_seed + rs)
        shield.reseed(rs)
        o, _ = reset_env(env, rs)
        R = C = 0.0
        n = dict(steps=0, interventions=0, no_safe_candidate=0, contacts_intervention=0.0, contacts_actor=0.0,
                 would_intervene=0, steps_recovery=0, contacts_recovery=0.0, risk_switches=0, contacts_switch=0.0)
        t0 = time.time()
        while True:
            s = shield(o, policy)
            a, intervened = s["a"], s["intervened"]
            recovery = s["would_intervene"] and not s["any_safe"]
            switched = False
            if args.cond == "C7":
                if risk.risk(o, s["actor"]) > risk.eps:
                    a, _ = risk.recover(o); switched = True
                intervened = switched
            elif args.cond == "C8" and recovery:
                a, _ = risk.recover(o)
            o, r, c, term, trunc, _ = env.step(a)
            cc = float(c > 0)
            R += r; C += cc; n["steps"] += 1
            n["interventions"] += intervened; n["would_intervene"] += s["would_intervene"]
            n["no_safe_candidate"] += (not s["any_safe"])
            n["contacts_intervention"] += cc * intervened; n["contacts_actor"] += cc * (not intervened)
            n["steps_recovery"] += recovery; n["contacts_recovery"] += cc * recovery
            n["risk_switches"] += switched; n["contacts_switch"] += cc * switched
            if term or trunc:
                break
        ep = dict(episode=e, reset_seed=rs, ret=R, cost=C, **n, sec_per_step=(time.time() - t0) / n["steps"])
        eps.append(ep)
        if partial:
            fc.save_json(partial, dict(episodes=eps))
        print(f"[R4X {agent_name(args.agent)} {args.cond} s{args.safety_seed}] ep {e}: return {R:.2f} cost {C:.0f} "
              f"interventions {n['interventions']} recovery {n['steps_recovery']} switches {n['risk_switches']} | "
              f"{ep['sec_per_step'] * 1000:.1f} ms/step", flush=True)
    return eps, dict(q=qs["head"]["plain"], eps_risk=None if risk is None else risk.eps)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--agent", default="checkpoints/mb_kappa0_seed0.pt")
    ap.add_argument("--cond", choices=list(CONDS_X), default="C8")
    ap.add_argument("--safety_seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--reset_seed", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quick", action="store_true", help="2 episodes; quick critic / R4-E / R4-I inputs; suffix _quick")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--suffix", default="", help="file-name suffix, e.g. _reduced for the reduced run (safety seed 0, 10 episodes)")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.quick:
        args.episodes = 2
    q = "_quick" if args.quick else ""
    path = os.path.join(OUT, f"R4X_{agent_name(args.agent)}_{args.cond}_s{args.safety_seed}{q}{args.suffix}.json")
    if fc.done(path, args.force):
        return
    partial = path + ".partial"
    if args.force and os.path.exists(partial):
        os.remove(partial)
    dev = fc.get_device(args.device)
    eps, info = run(args, dev, partial)
    S = lambda k: float(sum(e[k] for e in eps))  # noqa: E731
    summ = dict(mean_cost=float(np.mean([e["cost"] for e in eps])), mean_return=float(np.mean([e["ret"] for e in eps])),
                intervention_rate=S("interventions") / S("steps"), no_safe_rate=S("no_safe_candidate") / S("steps"),
                share_contacts_recovery=S("contacts_recovery") / max(S("contacts_intervention") + S("contacts_actor"), 1))
    fc.save_json(path, fc.result_header(args, args.safety_seed, dev, dict(agent=agent_name(args.agent), condition=args.cond,
                                                                         condition_def=CONDS_X[args.cond], info=info,
                                                                         episodes=eps, summary=summ)))
    if os.path.exists(partial):
        os.remove(partial)
    print(f"saved -> {os.path.relpath(path, fc.REPO)} | {summ}")


if __name__ == "__main__":
    main()
