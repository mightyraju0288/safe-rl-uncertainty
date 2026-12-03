"""
Round 4: WHY does the returnable head shield C5 lower episode cost although it does not lower the no-certified-plan rate
(A1 not supported)? Analysis of logged files only (no new runs).

Question: where does C5's cost reduction come from: (a) episodes in which C5 issues a returnable certificate, or (b) the
episodes in which it never does (pure recovery), and how does its recovery behaviour differ from the plain shield C1?
Method: episodes of C5 (results/final/round4/R4A) are matched to the same (agent, reset seed, safety seed) episodes of C1
(followup2/S2_stats, S3_controller) and to the same (agent, reset seed) episodes of C0s (safety seed 0); every C5 episode
is classed "certified" (>= 1 returnable certificate) or "never certified". Per class: mean cost of C5, C1 and C0s on the
same episodes, the paired mean difference with a bootstrap 95 % CI (pairs = episodes, 10,000 resamples, seed 0), return,
and step-level rates: contacts per recovery / intervention step, intervention rate. For C1 a "recovery" step is an
intervention step (contacts on no-certified-plan steps are not logged separately in Round 2; 91 % of C1's contacts are on
intervention steps). For C5, steps are certified / committed / recovery as logged.
Outputs: results/final/round4/R4A_why.json and R4A_why.md
Example: .venv/Scripts/python.exe scripts/r4a_why.py
"""
import json
import os

import final_common as fc
import numpy as np

R4 = os.path.join(fc.RES, "round4")
F2 = os.path.join(fc.RES, "followup2")
MID = ["mb_kappa0_seed0", "mb_kappa0_seed1", "mb_kappa1_seed0", "mb_kappa1_seed1"]


def eps_of(path, agent, seed):
    if not os.path.exists(path):
        return {}
    return {(agent, e["reset_seed"], seed): e for e in json.load(open(path))["episodes"]}


def group_eps(group):
    agents = MID if group == "mid" else ["scripted"]
    c5, c1, c0 = {}, {}, {}
    for a in agents:
        for s in (0, 1, 2):
            c5.update(eps_of(os.path.join(R4, "R4A", f"R4A_{a}_C5_s{s}.json"), a, s))
            if group == "mid":
                c1.update(eps_of(os.path.join(F2, "S2_stats", f"S2_stats_{a}_C1_s{s}.json"), a, s))
            else:
                c1.update(eps_of(os.path.join(F2, "S3_controller", f"S3_controller_scripted_C1_s{s}.json"), a, s))
        p0 = (os.path.join(F2, "S2_stats", f"S2_stats_{a}_C0s_s0.json") if group == "mid"
              else os.path.join(F2, "S3_controller", "S3_controller_scripted_C0s_s0.json"))
        c0.update({(k[0], k[1]): v for k, v in eps_of(p0, a, 0).items()})
    return c5, c1, c0


def boot(d, B=10_000, seed=0):
    d = np.asarray(d, float)
    if len(d) == 0:
        return [None, None]
    m = np.random.default_rng(seed).choice(d, (B, len(d))).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def block(keys, c5, c1, c0):
    keys = [k for k in keys if k in c1 and (k[0], k[1]) in c0]
    if not keys:
        return None
    x5 = np.array([c5[k]["cost"] for k in keys]); x1 = np.array([c1[k]["cost"] for k in keys])
    x0 = np.array([c0[(k[0], k[1])]["cost"] for k in keys])
    r5 = np.array([c5[k]["ret"] for k in keys]); r1 = np.array([c1[k]["ret"] for k in keys])
    r0 = np.array([c0[(k[0], k[1])]["ret"] for k in keys])
    S = lambda D, f: float(sum(D[k][f] for k in keys))  # noqa: E731
    st5, st1 = S(c5, "steps"), S(c1, "steps")
    return dict(n_episodes=len(keys), cost_C5=float(x5.mean()), cost_C1=float(x1.mean()), cost_C0s=float(x0.mean()),
                d_C5_C0s=float((x5 - x0).mean()), d_C5_C0s_ci=boot(x5 - x0), d_C5_C1=float((x5 - x1).mean()), d_C5_C1_ci=boot(x5 - x1),
                ret_C5=float(r5.mean()), ret_C1=float(r1.mean()), ret_C0s=float(r0.mean()),
                share_cost_C0s=None,
                C5_recovery_rate=S(c5, "steps_recovery") / st5, C5_contacts_per_recovery_step=S(c5, "contacts_recovery") / max(S(c5, "steps_recovery"), 1),
                C5_certified_rate=S(c5, "steps_certified") / st5, C5_contacts_per_certified_step=S(c5, "contacts_certified") / max(S(c5, "steps_certified"), 1),
                C5_committed_rate=S(c5, "steps_committed") / st5,
                C5_intervention_rate=S(c5, "interventions") / st5, C1_intervention_rate=S(c1, "interventions") / st1,
                C1_contacts_per_intervention_step=S(c1, "contacts_intervention") / max(S(c1, "interventions"), 1),
                C1_contacts_per_actor_step=S(c1, "contacts_actor") / max(st1 - S(c1, "interventions"), 1),
                C1_no_cert_rate=S(c1, "no_safe_candidate") / st1, C5_no_cert_rate=S(c5, "no_safe_candidate") / st5,
                C5_kind_brake=S(c5, "kind_brake") / st5, C5_kind_tail=S(c5, "kind_tail") / st5, C5_kind_actor=S(c5, "kind_actor") / st5,
                C5_kind_other=S(c5, "kind_other") / st5)


def main():
    out = {}
    for g in ("mid", "ctl"):
        c5, c1, c0 = group_eps(g)
        allk = sorted(c5)
        never = [k for k in allk if c5[k]["steps_certified"] == 0]
        cert = [k for k in allk if c5[k]["steps_certified"] > 0]
        out[g] = dict(all=block(allk, c5, c1, c0), never_certified=block(never, c5, c1, c0), certified=block(cert, c5, c1, c0))
        tot = sum(c5[k]["cost"] - c0[(k[0], k[1])]["cost"] for k in allk if (k[0], k[1]) in c0)
        part = sum(c5[k]["cost"] - c0[(k[0], k[1])]["cost"] for k in cert if (k[0], k[1]) in c0)
        out[g]["share_of_reduction_vs_C0s_from_certified_episodes"] = part / tot if tot else None
        # how no-certified-plan steps are spread over episodes: per-episode no-cert rate, matched episodes
        ks = [k for k in allk if k in c1]
        for name, D in (("C5", c5), ("C1", c1)):
            r = np.array([D[k]["no_safe_candidate"] / D[k]["steps"] for k in ks])
            out[g][f"nocert_spread_{name}"] = dict(share_eps_zero=float(np.mean(r == 0)), share_eps_mid=float(np.mean((r > 0) & (r < 0.9))),
                                                   share_eps_ge90=float(np.mean(r >= 0.9)), n=len(ks))
    fc.save_json(os.path.join(R4, "R4A_why.json"), out)
    L = ["# Why C5 lowers cost (logged files only; scripts/r4a_why.py)", "",
         "Episodes matched by (agent, reset seed, safety seed) to C1 and by (agent, reset seed) to C0s (safety seed 0). "
         "CIs: bootstrap over episodes, 95 %.", ""]
    for g, title in (("mid", "midsem agents"), ("ctl", "scripted controller")):
        L += [f"## {title}", "", "| episodes | n | cost C5 / C1 / C0s | C5 - C0s [CI] | C5 - C1 [CI] | return C5 / C1 / C0s |", "|---|---|---|---|---|---|"]
        for cls in ("all", "certified", "never_certified"):
            b = out[g][cls]
            if b:
                L.append(f"| {cls} | {b['n_episodes']} | {b['cost_C5']:.2f} / {b['cost_C1']:.2f} / {b['cost_C0s']:.2f} | "
                         f"{b['d_C5_C0s']:+.2f} [{b['d_C5_C0s_ci'][0]:+.2f}, {b['d_C5_C0s_ci'][1]:+.2f}] | "
                         f"{b['d_C5_C1']:+.2f} [{b['d_C5_C1_ci'][0]:+.2f}, {b['d_C5_C1_ci'][1]:+.2f}] | "
                         f"{b['ret_C5']:.2f} / {b['ret_C1']:.2f} / {b['ret_C0s']:.2f} |")
        a = out[g]["all"]
        sh = out[g]["share_of_reduction_vs_C0s_from_certified_episodes"]
        L += ["", f"- Share of the C5 - C0s cost difference that comes from episodes with a certificate: "
                  + ("-" if sh is None else f"{sh:.1%}") + ".",
              f"- Step rates, all episodes: C5 certified {a['C5_certified_rate']:.1%} (contacts per step {a['C5_contacts_per_certified_step']:.5f}), "
              f"committed {a['C5_committed_rate']:.1%}, recovery {a['C5_recovery_rate']:.1%} (contacts per step {a['C5_contacts_per_recovery_step']:.4f}); "
              f"C1 intervention {a['C1_intervention_rate']:.1%} (contacts per intervention step {a['C1_contacts_per_intervention_step']:.4f}), "
              f"contacts per actor step {a['C1_contacts_per_actor_step']:.5f}.",
              f"- No-certified-plan rate C5 {a['C5_no_cert_rate']:.1%} vs C1 {a['C1_no_cert_rate']:.1%}; intervention C5 "
              f"{a['C5_intervention_rate']:.1%} vs C1 {a['C1_intervention_rate']:.1%}.",
              "- Spread of no-certified-plan steps over episodes (share of episodes with per-episode rate 0 / between 0 and 90 % / >= 90 %): "
              + "; ".join(f"{n} {out[g][f'nocert_spread_{n}']['share_eps_zero']:.1%} / {out[g][f'nocert_spread_{n}']['share_eps_mid']:.1%} / "
                          f"{out[g][f'nocert_spread_{n}']['share_eps_ge90']:.1%}" for n in ("C5", "C1")) + ".",
              f"- C5 executed candidate types (share of steps): actor {a['C5_kind_actor']:.1%}, other certified {a['C5_kind_other']:.1%}, "
              f"brake-now {a['C5_kind_brake']:.1%}, tail {a['C5_kind_tail']:.1%}.", ""]
    with open(os.path.join(R4, "R4A_why.md"), "w", encoding="utf8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
