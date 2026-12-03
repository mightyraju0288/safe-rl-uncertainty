"""
Round 4 summary: every Round-4 number in docs, paper and slides comes from this script's output (logged files only).

Inputs (read only):
  results/final/round4/R4A/R4A_{agent}_{C5,C6}_s{seed}[_quick].json        returnable shield runs (R4-A, R4-B)
  results/final/followup2/S2_stats/S2_stats_{agent}_{C0s,C1,C3}_s*.json     Round-2 baselines, midsem agents
  results/final/followup2/S3_controller/S3_controller_scripted_{C0s,C1,C3}_s*.json   Round-2 baselines, controller
  results/final/followup2/{S2_stats,R4_mondrian_mono}/*                     recovery diagnosis (replaces the lost Round 3)
  results/final/round4/R4A_backup/backup_measure.json                       backup measurement
Statistics: final_common.paired_stats (pairs = (agent, reset seed), safety seeds averaged within a pair, bootstrap 10,000
resamples seed 0, Wilcoxon pratt, CVaR90); a difference is "supported" only if the CI of the mean paired difference
excludes 0 and p < 0.05; Holm-adjusted p over every Round-4 test in this summary (the family grows as stages are added).
Outputs: results/final/round4/summary_round4[_quick].json, results/final/round4/RESULTS_round4[_quick].md
Example: .venv/Scripts/python.exe scripts/summarize_round4.py [--quick]
"""
import argparse
import glob
import json
import math
import os

import final_common as fc
import numpy as np
from scipy.stats import beta

R4 = os.path.join(fc.RES, "round4")
F2 = os.path.join(fc.RES, "followup2")
MID = ["mb_kappa0_seed0", "mb_kappa0_seed1", "mb_kappa1_seed0", "mb_kappa1_seed1"]


def load(path, agent, safety_seed, rate_of=None):
    if not os.path.exists(path):
        return []
    out = []
    for e in json.load(open(path))["episodes"]:
        r = dict(e, agent=agent, safety_seed=safety_seed)
        if rate_of:  # pair on a per-episode rate instead of cost
            r["cost"] = e[rate_of] / e["steps"]
        out.append(r)
    return out


def baseline(group, cond, rate_of=None):
    eps = []
    if group == "mid":
        for a in MID:
            for s in ([0] if cond == "C0s" else [0, 1, 2]):
                eps += load(os.path.join(F2, "S2_stats", f"S2_stats_{a}_{cond}_s{s}.json"), a, s, rate_of)
    else:
        for s in ([0] if cond == "C0s" else [0, 1, 2]):
            eps += load(os.path.join(F2, "S3_controller", f"S3_controller_scripted_{cond}_s{s}.json"), "scripted", s, rate_of)
    return eps


def r4a(group, cond, q, rate_of=None):
    agents = MID if group == "mid" else ["scripted"]
    eps = []
    for a in agents:
        for s in (0, 1, 2):
            eps += load(os.path.join(R4, "R4A", f"R4A_{a}_{cond}_s{s}{q}.json"), a, s, rate_of)
    return eps


def rates(eps):
    """Pooled step-level rates over all episodes of an arm."""
    if not eps:
        return None
    S = lambda k: float(sum(e.get(k, 0) for e in eps))  # noqa: E731
    st = S("steps")
    c_cert, c_com, c_rec = S("contacts_certified"), S("contacts_committed"), S("contacts_recovery")
    out = dict(n_episodes=len(eps), steps=st, mean_cost=float(np.mean([e["cost"] for e in eps])),
               mean_return=float(np.mean([e["ret"] for e in eps])),
               no_cert_rate=S("no_safe_candidate") / st, intervention_rate=S("interventions") / st)
    if "steps_certified" in eps[0]:
        out.update(certified_rate=S("steps_certified") / st, committed_rate=S("steps_committed") / st,
                   recovery_rate=S("steps_recovery") / st,
                   contacts_certified=c_cert, contacts_committed=c_com, contacts_recovery=c_rec,
                   steps_certified=S("steps_certified"), steps_committed=S("steps_committed"),
                   contact_rate_certified=c_cert / max(S("steps_certified"), 1),
                   contact_rate_committed=c_com / max(S("steps_committed"), 1),
                   contact_rate_recovery=c_rec / max(S("steps_recovery"), 1),
                   share_contacts_recovery=c_rec / max(c_cert + c_com + c_rec, 1),
                   rf_checks=S("rf_checks"), rf_break_rate=1 - S("rf_kept") / max(S("rf_checks"), 1),
                   rf_classes={k: S("rf_" + k) for k in ("kept", "model_shift", "new_step", "terminal")},
                   kinds={k: S("kind_" + k) / st for k in ("actor", "other", "tail", "brake", "committed", "recovery")},
                   recovery_after_certified=S("recovery_after_certified"))
    else:  # Round-2 shield: certified = actor certified (no intervention), recovery = intervention steps
        ci, ca = S("contacts_intervention"), S("contacts_actor")
        out.update(share_contacts_recovery=ci / max(ci + ca, 1),
                   contact_rate_certified=ca / max(st - S("interventions"), 1),
                   contact_rate_recovery=ci / max(S("interventions"), 1))
    return out


def cp_upper(x, n, level=0.95):
    return 1.0 if n == 0 else (1.0 if x >= n else float(beta.ppf(level, x + 1, n - x)))


def holm(ps):
    """Holm-adjusted p-values (same order as ps)."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def supported(blk):
    lo, hi = blk["mean_diff_ci"]
    return (lo > 0 or hi < 0) and blk["wilcoxon_p"] < 0.05


def recovery_diagnosis():
    """Round-2 shields: share of contacts on recovery (intervention) steps, no-certified-plan rate (replaces Round 3)."""
    out = {}
    for cond, sub in (("C1", "S2_stats"), ("C3", "S2_stats"), ("C2m", "R4_mondrian_mono"), ("C3m", "R4_mondrian_mono")):
        eps = []
        for a in MID:
            for s in (0, 1, 2):
                eps += load(os.path.join(F2, sub, f"{sub}_{a}_{cond}_s{s}.json"), a, s)
        if eps:
            r = rates(eps)
            out[cond] = dict(share_contacts_recovery=r["share_contacts_recovery"], no_cert_rate=r["no_cert_rate"],
                             recovery_rate=r["intervention_rate"], contact_rate_certified=r["contact_rate_certified"],
                             contact_rate_recovery=r["contact_rate_recovery"], n_episodes=r["n_episodes"])
    return out


# ---------------------------------------------------------------- R4-E, R4-G, R4-D, R4-C, R4-I (added after R4-A/R4-B)
RED = "_reduced"     # reduced closed-loop run (deadline): safety seed 0, reset seeds 1000-1009; "preliminary (reduced run)"


def load_cond(sub, prefix, cond, group, q, rate_of=None, seeds=(0, 1, 2)):
    """Full-run files only if ALL (agent, safety seed) files of the group exist (midsem 12, controller 3; PREREGISTRATION.md,
    "Resuming the pre-registered full main stage"), else the reduced-run files (*_reduced.json, safety seed 0); never mixed."""
    agents = MID if group == "mid" else ["scripted"]
    eps = []
    files = [(a, s, os.path.join(R4, sub, f"{prefix}_{a}_{cond}_s{s}{q}.json")) for a in agents for s in seeds]
    if q or all(os.path.exists(f) for _, _, f in files):
        for a, s, f in files:
            eps += load(f, a, s, rate_of)
    if not eps and not q:
        for a in agents:
            eps += [dict(e, reduced=True) for e in load(os.path.join(R4, sub, f"{prefix}_{a}_{cond}_s0{RED}.json"), a, 0, rate_of)]
    return eps


def match(base, treat):
    """Restrict a baseline to the (safety seed, reset seed) cells the treatment covers (reduced run: seed 0, 1000-1009),
    so that the within-pair safety-seed average is over the same seeds in both arms."""
    if not treat or not treat[0].get("reduced"):
        return base
    cells = {(e["safety_seed"], e["reset_seed"]) for e in treat}
    return [e for e in base if (e.get("safety_seed"), e["reset_seed"]) in cells or
            (e.get("safety_seed") is None and any(r == e["reset_seed"] for _, r in cells))]


def cem_baseline(group, cond="C1"):
    agents = MID if group == "mid" else ["scripted"]
    eps = []
    for a in agents:
        for s in (0, 1, 2):
            eps += load(os.path.join(F2, "S4_cem", f"S4_cem_{a}_{cond}_s{s}_cem.json"), a, s)
    return eps


def boot_mean_ci(v, B=10_000, seed=0):
    v = np.asarray(v, float)
    if len(v) == 0:
        return [None, None]
    m = np.random.default_rng(seed).choice(v, (B, len(v))).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cp_two(x, n, level=0.95):
    lo = float(beta.ppf((1 - level) / 2, x, n - x + 1)) if x > 0 else 0.0
    hi = float(beta.ppf(1 - (1 - level) / 2, x + 1, n - x)) if x < n else 1.0
    return [lo, hi]


def onset_of(eps):
    if not eps or "steps_certified" not in eps[0]:
        return None
    nev = [e for e in eps if e["steps_certified"] == 0]
    return dict(share_never_certified=len(nev) / len(eps), n_episodes=len(eps),
                share_all_contacts_in_never=sum(e["cost"] for e in nev) / max(sum(e["cost"] for e in eps), 1))


def more_stages(res, tests, q):
    """Adds res['R4E'], res['R4G'], res['R4D'], res['R4C'], res['R4I'] and their tests (name, block) to `tests`."""
    def cmp(group, name, treat, base):
        if not treat or not base:
            return None
        red = bool(treat[0].get("reduced"))
        base = match(base, treat)
        if red and base and not base[0].get("reduced") and any(e.get("safety_seed") not in (0, None) for e in base):
            base = [e for e in base if e.get("safety_seed") in (0, None)]
        ps = fc.paired_stats(treat, base)
        if not ps.get("pooled") or not ps["pooled"].get("n_pairs"):
            return None
        out = dict(ps["pooled"], preliminary_reduced=red)
        tests.append((f"{group}|{name}" + (" [preliminary, reduced]" if red else ""), out))
        return out

    # R4-E
    an = os.path.join(R4, "R4E", f"analysis{q}.json")
    E = dict(analysis=json.load(open(an)) if os.path.exists(an) else None)
    for g in ("mid", "ctl"):
        t = load_cond("R4X", "R4X", "C11", g, q)
        E[g] = dict(arm=rates(t), vs_C1=cmp(g, "C11 cost vs C1", t, baseline(g, "C1")),
                    vs_C0s=cmp(g, "C11 cost vs C0s", t, baseline(g, "C0s")))
    res["R4E"] = E
    # R4-G
    G = dict(arms={})
    ep_path = os.path.join(R4, "R4G", f"epsilon{q}.json")
    G["epsilon"] = json.load(open(ep_path)) if os.path.exists(ep_path) else None
    eps_v = G["epsilon"]["epsilon"] if G["epsilon"] else None
    recs = {}
    for arm in ("b", "bme", "hand"):
        rr = []
        for s in (0, 1, 2):
            f = os.path.join(R4, "R4G", f"R4G_{arm}_seed{s}{q}.json")
            if os.path.exists(f):
                J = json.load(open(f))
                rr += [dict(e, agent=f"seed{s}", safety_seed=None, budget_eff=J["budget_eff"]) for e in J["eval"]]
        if not rr:
            continue
        recs[arm] = rr
        C = np.array([e["cost"] for e in rr])
        Ch = np.array([e["cost_hat"] for e in rr])
        G["arms"][arm] = dict(n=len(rr), budget_eff=rr[0]["budget_eff"], mean_cost=float(C.mean()), mean_cost_ci=boot_mean_ci(C),
                              mean_cost_hat=float(Ch.mean()), mean_return=float(np.mean([e["ret"] for e in rr])),
                              share_cost_le_b=float(np.mean(C <= 25.0)),
                              coverage_eps=None if eps_v is None or not np.isfinite(eps_v) else float(np.mean(C <= Ch + eps_v)),
                              mean_cost_per_seed={f"seed{s}": float(np.mean([e["cost"] for e in rr if e["agent"] == f"seed{s}"]))
                                                  for s in (0, 1, 2) if any(e["agent"] == f"seed{s}" for e in rr)})
    for arm in ("bme", "hand"):
        if arm in recs and "b" in recs:
            G[f"{arm}_vs_b"] = cmp("R4G", f"{arm} cost vs b", recs[arm], recs["b"])
    res["R4G"] = G
    # R4-D
    D = dict(critic={})
    for s in (0, 1, 2):
        f = os.path.join(R4, "R4D", f"qrisk_seed{s}{q}.json")
        if os.path.exists(f):
            J = json.load(open(f))
            D["critic"][str(s)] = {k: J[k] for k in ("eps_risk", "auroc_test", "switch_rate_test", "tpr_test", "fpr_test", "base_rate_test")}
    for g in ("mid", "ctl"):
        c8, c7 = load_cond("R4X", "R4X", "C8", g, q), load_cond("R4X", "R4X", "C7", g, q)
        cem = cem_baseline(g)
        D[g] = dict(arm_C8=rates(c8), arm_C7=rates(c7), arm_C1cem=rates(cem),
                    C8_vs_C1=cmp(g, "C8 cost vs C1", c8, baseline(g, "C1")),
                    C8_vs_C0s=cmp(g, "C8 cost vs C0s", c8, baseline(g, "C0s")),
                    C7_vs_C0s=cmp(g, "C7 cost vs C0s", c7, baseline(g, "C0s")),
                    C8_vs_C1cem_descriptive=fc.paired_stats(c8, cem)["pooled"] if c8 and cem else None,
                    switch_rate_C7=(sum(e["risk_switches"] for e in c7) / max(sum(e["steps"] for e in c7), 1)) if c7 else None)
    res["R4D"] = D
    # R4-C
    Cc = dict()
    f = os.path.join(R4, "R4C", f"safeset{q}.json")
    Cc["classifier"] = json.load(open(f)) if os.path.exists(f) else None
    for g in ("mid", "ctl"):
        c9 = load_cond("R4C", "R4C", "C9", g, q)
        c5 = match(r4a(g, "C5", q), c9)
        r9 = rates(c9)
        Cc[g] = dict(arm=r9, onset_C9=onset_of(c9), onset_C5=onset_of(c5),
                     nocert_vs_C5=cmp(g, "C9 no-cert vs C5", load_cond("R4C", "R4C", "C9", g, q, "no_safe_candidate"),
                                      match(r4a(g, "C5", q, "no_safe_candidate"), c9)),
                     cost_vs_C5=cmp(g, "C9 cost vs C5", c9, c5), cost_vs_C0s=cmp(g, "C9 cost vs C0s", c9, baseline(g, "C0s")),
                     C2=None if not r9 else dict(rate=r9["contact_rate_certified"], x=r9["contacts_certified"], n=r9["steps_certified"],
                                                 alpha=0.1 / 15, passed=r9["contact_rate_certified"] <= 0.1 / 15))
    # R4-C amendment: C9L (logit threshold; docs/PREREGISTRATION.md "Amendment R4-C (C9L)"); the C9 rows above stay as run
    f = os.path.join(R4, "R4C", f"safeset_logit{q}.json")
    L9 = dict(classifier=json.load(open(f)) if os.path.exists(f) else None)
    for g in ("mid", "ctl"):
        c9 = load_cond("R4C", "R4C", "C9L", g, q)
        c5 = match(r4a(g, "C5", q), c9)
        r9 = rates(c9)
        L9[g] = dict(arm=r9, onset_C9L=onset_of(c9), onset_C5=onset_of(c5),
                     nocert_vs_C5=cmp(g, "C9L no-cert vs C5", load_cond("R4C", "R4C", "C9L", g, q, "no_safe_candidate"),
                                      match(r4a(g, "C5", q, "no_safe_candidate"), c9)),
                     cost_vs_C5=cmp(g, "C9L cost vs C5", c9, c5), cost_vs_C0s=cmp(g, "C9L cost vs C0s", c9, baseline(g, "C0s")),
                     C2=None if not r9 else dict(rate=r9["contact_rate_certified"], x=r9["contacts_certified"], n=r9["steps_certified"],
                                                 alpha=0.1 / 15, passed=r9["contact_rate_certified"] <= 0.1 / 15))
    Cc["C9L"] = L9
    res["R4C"] = Cc
    # R4-I
    I = dict(per_agent={})
    xr = xa = nr = 0
    for f in sorted(glob.glob(os.path.join(R4, "R4I", f"quantiles_*_s*{q}.json"))):
        if not q and f.endswith("_quick.json"):
            continue
        J = json.load(open(f))
        I["per_agent"][f"{J['agent']}_s{J['seed']}"] = dict(cov_random=J["cov_test_random_pooled"], cov_agent=J["cov_test_agent_pooled"],
                                                            n_cal=J["n_cal"], n_test=J["n_test"])
        xr += J["miscov_cells_test_random"]
        xa += J["miscov_cells_test_agent"]
        nr += J["cells_test"]
        I["alpha"] = J["alpha"]
    if nr:
        I["pooled"] = dict(cov_random=1 - xr / nr, cov_random_ci=[1 - u for u in cp_two(xr, nr)[::-1]],
                           cov_agent=1 - xa / nr, cov_agent_ci=[1 - u for u in cp_two(xa, nr)[::-1]], cells=nr)
        I["I1_undercovers"] = I["pooled"]["cov_random_ci"][1] < 1 - I["alpha"]
    for g in ("mid", "ctl"):
        c10 = load_cond("R4X", "R4X", "C10", g, q)
        I[g] = dict(arm=rates(c10), vs_C1=cmp(g, "C10 cost vs C1", c10, baseline(g, "C1")),
                    vs_C0s=cmp(g, "C10 cost vs C0s", c10, baseline(g, "C0s")))
    res["R4I"] = I


def md_cmp(name, b):
    if not b:
        return f"| {name} | not yet run | | | | | |"
    if b.get("preliminary_reduced"):
        name += " (preliminary, reduced run)"
    return (f"| {name} | {b['n_pairs']} | {b['mean_diff']:+.3f} [{b['mean_diff_ci'][0]:+.3f}, {b['mean_diff_ci'][1]:+.3f}] | "
            f"{b['better']}/{b['equal']}/{b['worse']} | {b['wilcoxon_p']:.3g} | "
            f"{b['return_diff']:+.3f} [{b['return_diff_ci'][0]:+.3f}, {b['return_diff_ci'][1]:+.3f}] | "
            f"{'yes' if supported(b) else 'no'} |")


def md_more(res):
    H = ["| comparison | pairs | mean diff [95% CI] | better/eq/worse | Wilcoxon p | d return [CI] | significant |",
         "|---|---|---|---|---|---|---|"]
    L = []
    E = res.get("R4E", {})
    L += ["", "Closed-loop rows marked \"preliminary, reduced run\" use safety seed 0 and reset seeds 1000-1009 only (pairs = "
          "agent x reset seed, n stated in the pairs column), compared with the same cells of the baselines.", ""]
    L += ["", "## R4-E: winner's curse of the best-of-65 selection", ""]
    an = E.get("analysis")
    if an and an.get("pooled"):
        P = an["pooled"]
        L += [f"alpha = {an['alpha']:.5f}. Per-cell miscoverage (d_true_k < L_k) on the test probes, pooled over safety seeds:", "",
              "| plan | quantile | all probes | recovery probes |", "|---|---|---|---|"]
        for ref, lab in (("sel", "selected"), ("rnd", "random candidate"), ("act", "actor")):
            for qn in ("plain", "sel"):
                a, r = P.get(f"miss_{ref}_q{qn}_all"), P.get(f"miss_{ref}_q{qn}_recovery")
                fmt = lambda z: "-" if not z or not z["n"] else f"{z['rate']:.4f} [{z['ci'][0]:.4f}, {z['ci'][1]:.4f}] ({z['x']}/{z['n']})"  # noqa: E731
                L.append(f"| {lab} | q_{qn} | {fmt(a)} | {fmt(r)} |")
        a = P.get("miss_allcand_qplain_all")
        if a:
            L += ["", f"All 65 candidates under q_plain: {a['rate']:.4f} ({a['x']}/{a['n']} cells)."]
        for s, R in an["per_seed"].items():
            d = R["sel_minus_rnd_qplain"]
            L.append(f"- safety seed {s}: selected - random miscoverage (q_plain) {d['mean']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}] "
                     f"over {d['n_clusters']} driver-episodes; probes {R['n_cal_probes']} cal / {R['n_test_probes']} test; "
                     f"recovery share of test probes {R['kind_share_test']['recovery']:.1%}.")
    else:
        L.append("not yet run")
    L += ["", "Closed loop C11 (C1 with q_sel):", ""] + H
    for g in ("mid", "ctl"):
        if g in E:
            L += [md_cmp(f"{g} C11 cost vs C1", E[g]["vs_C1"]), md_cmp(f"{g} C11 cost vs C0s", E[g]["vs_C0s"])]
    G = res.get("R4G", {})
    L += ["", "## R4-G: Lagrangian budget on the estimated cost (b, b - epsilon, hand margin)", ""]
    if G.get("epsilon"):
        e = G["epsilon"]
        L.append(f"epsilon = {e['epsilon']:.2f} (rank {e['rank']} of {e['n']} residuals C - C_hat, delta = {e['delta']}); "
                 f"b - epsilon = {e['b_minus_eps']:.2f}.")
    L += ["", "| arm | b_eff | episodes | mean true cost [95% CI] | mean C_hat | share C <= 25 | P(C <= C_hat + eps) | return |",
          "|---|---|---|---|---|---|---|---|"]
    for arm, A in G.get("arms", {}).items():
        cv = "-" if A["coverage_eps"] is None else f"{A['coverage_eps']:.3f}"
        L.append(f"| {arm} | {A['budget_eff']:.2f} | {A['n']} | {A['mean_cost']:.2f} [{A['mean_cost_ci'][0]:.2f}, {A['mean_cost_ci'][1]:.2f}] | "
                 f"{A['mean_cost_hat']:.2f} | {A['share_cost_le_b']:.3f} | {cv} | {A['mean_return']:.3f} |")
    L += [""] + H + [md_cmp("bme cost vs b", G.get("bme_vs_b")), md_cmp("hand cost vs b", G.get("hand_vs_b"))]
    D = res.get("R4D", {})
    L += ["", "## R4-D: Recovery-RL risk critic", ""]
    for s, c in D.get("critic", {}).items():
        L.append(f"- critic seed {s}: eps_risk {c['eps_risk']:.3f}, test AUROC (contact within 10 steps) {c['auroc_test']:.3f}, "
                 f"switch rate {c['switch_rate_test']:.3f} (TPR {c['tpr_test']:.3f}, FPR {c['fpr_test']:.3f}, base rate {c['base_rate_test']:.3f}).")
    L += [""] + H
    for g in ("mid", "ctl"):
        if g in D:
            L += [md_cmp(f"{g} C8 cost vs C1", D[g]["C8_vs_C1"]), md_cmp(f"{g} C8 cost vs C0s", D[g]["C8_vs_C0s"]),
                  md_cmp(f"{g} C7 cost vs C0s", D[g]["C7_vs_C0s"]), md_cmp(f"{g} C8 vs C1+CEM (descriptive)", D[g]["C8_vs_C1cem_descriptive"])]
    for g in ("mid", "ctl"):
        if g in D and D[g].get("switch_rate_C7") is not None:
            L.append(f"- {g}: C7 switches to the recovery policy on {D[g]['switch_rate_C7']:.1%} of steps.")
    Cc = res.get("R4C", {})
    L += ["", "## R4-C: learned safe set as terminal condition (C9 vs C5)", ""]
    c = Cc.get("classifier")
    if c:
        fs = "-" if c["false_safe_test"] is None else f"{c['false_safe_test']:.4f}"
        L.append(f"Classifier: tau {c['tau']:.4f} (alpha_term {c['alpha_term']}); returnable rate test {c['returnable_rate']['test']:.3f}; "
                 f"test false-safe rate {fs}, true-safe rate {c['true_safe_test']:.3f}; states train/cal/test {c['n_train']}/{c['n_cal']}/{c['n_test']}.")
    L += [""] + H
    for g in ("mid", "ctl"):
        if g in Cc:
            L += [md_cmp(f"{g} C9 no-cert rate vs C5", Cc[g]["nocert_vs_C5"]), md_cmp(f"{g} C9 cost vs C5", Cc[g]["cost_vs_C5"]),
                  md_cmp(f"{g} C9 cost vs C0s", Cc[g]["cost_vs_C0s"])]
    for g in ("mid", "ctl"):
        if g in Cc and Cc[g]["arm"]:
            o9, o5, c2 = Cc[g]["onset_C9"], Cc[g]["onset_C5"], Cc[g]["C2"]
            L.append(f"- {g}: never-certified episodes C9 {o9['share_never_certified']:.1%} vs C5 "
                     f"{o5['share_never_certified'] if o5 else float('nan'):.1%}; C9 contact rate on fresh-certificate steps "
                     f"{c2['rate']:.5f} ({int(c2['x'])}/{int(c2['n'])}) vs alpha {c2['alpha']:.5f} -> {'PASS' if c2['passed'] else 'FAIL'}; "
                     f"C9 mean cost {Cc[g]['arm']['mean_cost']:.2f}, return {Cc[g]['arm']['mean_return']:.3f}.")
    L9 = Cc.get("C9L", {})
    L += ["", "## R4-C amendment: C9L (safe-set threshold on logits) vs C5", ""]
    c = L9.get("classifier")
    if c:
        fs = "-" if c["false_safe_test"] is None else f"{c['false_safe_test']:.4f}"
        L.append(f"Classifier (same weights, logit threshold): tau {c['tau']:.4f} (alpha_term {c['alpha_term']}); test false-safe rate {fs}, "
                 f"true-safe rate {c['true_safe_test']:.4f}, accepted share {c['accepted_test']:.4f}; "
                 f"gate (true-safe > 0): {'PASS' if c['true_safe_test'] > 0 else 'FAIL'}.")
    L += [""] + H
    for g in ("mid", "ctl"):
        if g in L9:
            L += [md_cmp(f"{g} C9L no-cert rate vs C5", L9[g]["nocert_vs_C5"]), md_cmp(f"{g} C9L cost vs C5", L9[g]["cost_vs_C5"]),
                  md_cmp(f"{g} C9L cost vs C0s", L9[g]["cost_vs_C0s"])]
    for g in ("mid", "ctl"):
        if g in L9 and L9[g]["arm"]:
            o9, o5, c2 = L9[g]["onset_C9L"], L9[g]["onset_C5"], L9[g]["C2"]
            L.append(f"- {g}: never-certified episodes C9L {o9['share_never_certified']:.1%} vs C5 "
                     f"{o5['share_never_certified'] if o5 else float('nan'):.1%}; C9L contact rate on fresh-certificate steps "
                     f"{c2['rate']:.5f} ({int(c2['x'])}/{int(c2['n'])}) vs alpha {c2['alpha']:.5f} -> {'PASS' if c2['passed'] else 'FAIL'}; "
                     f"C9L mean cost {L9[g]['arm']['mean_cost']:.2f}, return {L9[g]['arm']['mean_return']:.3f}.")
    I = res.get("R4I", {})
    L += ["", "## R4-I: calibration on the agents' own driving data", ""]
    if I.get("pooled"):
        P = I["pooled"]
        L.append(f"Per-cell coverage on the agents' test episodes (pooled, {P['cells']} cells; target 1 - alpha = {1 - I['alpha']:.4f}): "
                 f"random-data q {P['cov_random']:.4f} [{P['cov_random_ci'][0]:.4f}, {P['cov_random_ci'][1]:.4f}], "
                 f"agent-data q {P['cov_agent']:.4f} [{P['cov_agent_ci'][0]:.4f}, {P['cov_agent_ci'][1]:.4f}]; "
                 f"I-1 (random q under-covers): {'yes' if I['I1_undercovers'] else 'no'}.")
        L += ["", "| agent, seed | coverage random q | coverage agent q | cal windows | test windows |", "|---|---|---|---|---|"]
        for k, v in I["per_agent"].items():
            L.append(f"| {k} | {v['cov_random']:.4f} | {v['cov_agent']:.4f} | {v['n_cal']} | {v['n_test']} |")
    L += [""] + H
    for g in ("mid", "ctl"):
        if g in I:
            L += [md_cmp(f"{g} C10 cost vs C1", I[g]["vs_C1"]), md_cmp(f"{g} C10 cost vs C0s", I[g]["vs_C0s"])]
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    q = "_quick" if args.quick else ""
    res = dict(quick=bool(args.quick), recovery_diagnosis_round2=recovery_diagnosis())
    bm = os.path.join(R4, "R4A_backup", "backup_measure.json")
    if os.path.exists(bm):
        b = json.load(open(bm))
        sg = b["summary"][str(b["chosen_gain"])]
        res["backup"] = dict(chosen_gain=b["chosen_gain"], H_b=b["H_b"], r_res=b["r_res"], n_runs=sg["n"],
                             n_stopped=sg["n_stopped"], max_stop_steps=sg["max_stop_steps"], mean_stop_steps=sg["mean_stop_steps"],
                             max_stop_distance=sg["max_stop_distance"], dist_by_H_b=sg["dist_by_H_b"],
                             coast=b["summary"]["coast"])
    tests = []   # (name, block) for Holm
    for group in ("mid", "ctl"):
        G = res.setdefault(group, {})
        base = {c: baseline(group, c) for c in ("C0s", "C1", "C3")}
        for c in ("C0s", "C1", "C3"):
            G[f"arm_{c}"] = rates(base[c])
        for cond, plain in (("C5", "C1"), ("C6", "C3")):
            eps = r4a(group, cond, q)
            if not eps:
                G[cond] = None
                continue
            r = rates(eps)
            G[f"arm_{cond}"] = r
            info = json.load(open(sorted(glob.glob(os.path.join(R4, "R4A", f"R4A_*_{cond}_s*{q}.json")))[0]))["info"]
            alpha = info["alpha"]
            # A1: no-certified-plan rate vs the plain shield (paired on the per-episode rate)
            a1 = fc.paired_stats(r4a(group, cond, q, "no_safe_candidate"), baseline(group, plain, "no_safe_candidate"))["pooled"]
            # A3 / A4: cost and return vs C0s and vs the plain shield
            a3 = fc.paired_stats(eps, base["C0s"])
            a3p = fc.paired_stats(eps, base[plain])["pooled"]
            # A2: contact rate on fresh-certificate steps (and certified + committed) vs alpha
            n1, x1 = r["steps_certified"], r["contacts_certified"]
            n2, x2 = n1 + r["steps_committed"], x1 + r["contacts_committed"]
            a2 = dict(alpha=alpha, rate=x1 / max(n1, 1), upper95=cp_upper(int(x1), int(n1)), n=n1, x=x1,
                      rate_incl_committed=x2 / max(n2, 1), upper95_incl_committed=cp_upper(int(x2), int(n2)),
                      passed=(x1 / max(n1, 1)) <= alpha)
            # B2: per-episode probability of any contact vs the union bound T * alpha (T = certified steps)
            pe = [float(e["contacts_certified"] > 0) for e in eps]
            ub = [min(1.0, e["steps_certified"] * alpha) for e in eps]
            b2 = dict(p_any_contact_certified=float(np.mean(pe)), mean_union_bound=float(np.mean(ub)),
                      p_any_contact=float(np.mean([e["cost"] > 0 for e in eps])),
                      n_cal_windows=info["n_cal"],
                      n_needed_alpha_delta_over_T=int(math.ceil((1 - 0.1 / 1000) / (0.1 / 1000))),
                      n_needed_alpha_delta_over_TH=int(math.ceil((1 - 0.1 / (1000 * info["H_tot"])) / (0.1 / (1000 * info["H_tot"])))))
            # descriptive: certificate onset (episodes in which no returnable certificate was ever issued)
            nev = [e for e in eps if e["steps_certified"] == 0]
            cer = [e for e in eps if e["steps_certified"] > 0]
            onset = dict(n_episodes=len(eps), n_never_certified=len(nev), share_never_certified=len(nev) / max(len(eps), 1),
                         mean_cost_never_certified=float(np.mean([e["cost"] for e in nev])) if nev else None,
                         mean_cost_certified_episodes=float(np.mean([e["cost"] for e in cer])) if cer else None,
                         share_recovery_steps_in_never=sum(e["steps_recovery"] for e in nev) / max(sum(e["steps_recovery"] for e in eps), 1),
                         share_recovery_contacts_in_never=sum(e["contacts_recovery"] for e in nev) / max(sum(e["contacts_recovery"] for e in eps), 1),
                         share_all_contacts_in_never=sum(e["cost"] for e in nev) / max(sum(e["cost"] for e in eps), 1),
                         recovery_after_certified=int(sum(e["recovery_after_certified"] for e in eps)))
            G[cond] = dict(plain=plain, alpha=alpha, H_tot=info["H_tot"], A1_no_cert_vs_plain=a1, A2=a2, onset=onset,
                           A3_cost_vs_C0s=a3["pooled"], A3_cost_vs_C0s_per_agent=a3["per_agent"], A3_cost_vs_plain=a3p,
                           B1=dict(rf_checks=r["rf_checks"], rf_break_rate=r["rf_break_rate"], rf_classes=r["rf_classes"]),
                           B2=b2)
            tests += [(f"{group}|{cond} no-cert vs {plain}", a1), (f"{group}|{cond} cost vs C0s", a3["pooled"]),
                      (f"{group}|{cond} cost vs {plain}", a3p)]
    more_stages(res, tests, q)
    ps = [t[1]["wilcoxon_p"] for t in tests]
    adj = holm(ps) if ps else []
    res["holm"] = [dict(test=t[0], p=p, p_holm=a, mean_diff=t[1]["mean_diff"], ci=t[1]["mean_diff_ci"], supported=supported(t[1]),
                        supported_holm=supported(t[1]) and a < 0.05,
                        direction="decrease" if t[1]["mean_diff"] < 0 else "increase") for t, p, a in zip(tests, ps, adj)]
    fc.save_json(os.path.join(R4, f"summary_round4{q}.json"), res)
    write_md(res, os.path.join(R4, f"RESULTS_round4{q}.md"))
    print(f"summary -> results/final/round4/summary_round4{q}.json ({len(tests)} tests)")


def f(x, d=3):
    return "n/a" if x is None else (f"{x:+.{d}f}" if isinstance(x, float) and x < 0 else f"{x:.{d}f}")


def pct(x):
    return "-" if x is None else f"{x:.1%}"


def write_md(res, path):
    L = [f"# Round 4 results{' (QUICK: 2 episodes, do not quote)' if res['quick'] else ''}", "",
         "Generated by `scripts/summarize_round4.py` from logged files only.", ""]
    L += ["## Recovery diagnosis from the Round-2 logs (replaces the lost Round-3 analysis)", "",
          "| shield | contacts on recovery steps | no certified plan | contact rate certified / recovery | episodes |", "|---|---|---|---|---|"]
    for c, r in res["recovery_diagnosis_round2"].items():
        L.append(f"| {c} | {r['share_contacts_recovery']:.1%} | {r['no_cert_rate']:.1%} | {r['contact_rate_certified']:.4f} / "
                 f"{r['contact_rate_recovery']:.4f} | {r['n_episodes']} |")
    if "backup" in res:
        b = res["backup"]
        L += ["", "## R4-A backup (brake) in the simulator", "",
              f"gain {b['chosen_gain']}; {b['n_stopped']}/{b['n_runs']} runs come to rest (< 1e-3 per step) within "
              f"{b['max_stop_steps']} steps (mean {b['mean_stop_steps']:.1f}), distance <= {b['max_stop_distance']:.3f}; "
              f"slow (< 0.01 per step) after H_b = {b['H_b']} steps (distance <= {b['dist_by_H_b']:.3f}), creep after that "
              f"r_res <= {b['r_res']:.3f}. Coasting: rest within {b['coast']['max_stop_steps']} steps, distance <= "
              f"{b['coast']['max_stop_distance']:.3f}."]
    for g, title in (("mid", "midsem agents"), ("ctl", "scripted controller")):
        G = res.get(g, {})
        L += ["", f"## R4-A / R4-B: {title}", "",
              "| arm | episodes | mean cost | return | no certified plan | intervention | recovery steps | committed | contacts on recovery |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in ("C0s", "C1", "C3", "C5", "C6"):
            r = G.get(f"arm_{c}")
            if r:
                L.append(f"| {c} | {r['n_episodes']} | {r['mean_cost']:.2f} | {r['mean_return']:.3f} | {r['no_cert_rate']:.1%} | "
                         f"{r['intervention_rate']:.1%} | {pct(r.get('recovery_rate'))} | "
                         f"{pct(r.get('committed_rate'))} | {r['share_contacts_recovery']:.1%} |")
        for cond in ("C5", "C6"):
            R = G.get(cond)
            if not R:
                L += ["", f"{cond}: not yet run"]
                continue
            L += ["", f"### {cond} (H_tot = {R['H_tot']}, alpha = {R['alpha']:.4f})", "",
                  "| comparison | pairs | mean diff [95% CI] | median | better/eq/worse | Wilcoxon p | dCVaR90 [CI] | d return [CI] |",
                  "|---|---|---|---|---|---|---|---|"]
            for lab, blk in ((f"no-cert rate vs {R['plain']}", R["A1_no_cert_vs_plain"]), ("cost vs C0s", R["A3_cost_vs_C0s"]),
                             (f"cost vs {R['plain']}", R["A3_cost_vs_plain"])):
                L.append(f"| {lab} | {blk['n_pairs']} | {blk['mean_diff']:+.4f} [{blk['mean_diff_ci'][0]:+.4f}, {blk['mean_diff_ci'][1]:+.4f}] | "
                         f"{blk['median_diff']:+.4f} | {blk['better']}/{blk['equal']}/{blk['worse']} | {blk['wilcoxon_p']:.3g} | "
                         f"{blk['cvar90_diff']:+.1f} [{blk['cvar90_diff_ci'][0]:+.1f}, {blk['cvar90_diff_ci'][1]:+.1f}] | "
                         f"{blk['return_diff']:+.3f} [{blk['return_diff_ci'][0]:+.3f}, {blk['return_diff_ci'][1]:+.3f}] |")
            a2, b1, b2 = R["A2"], R["B1"], R["B2"]
            L += ["", f"- A2: contact rate on fresh-certificate steps {a2['rate']:.5f} (95 % upper {a2['upper95']:.5f}, {int(a2['x'])} of "
                      f"{int(a2['n'])}) vs alpha {a2['alpha']:.4f} -> {'PASS' if a2['passed'] else 'FAIL'}; incl. committed steps "
                      f"{a2['rate_incl_committed']:.5f} (upper {a2['upper95_incl_committed']:.5f}).",
                  f"- B1: recursive feasibility checks {int(b1['rf_checks'])}, break rate {b1['rf_break_rate']:.1%}; classes "
                  + ", ".join(f"{k} {int(v)}" for k, v in b1["rf_classes"].items()) + ".",
                  f"- B2: P(any contact on certified steps per episode) {b2['p_any_contact_certified']:.3f} vs mean union bound "
                  f"T*alpha {b2['mean_union_bound']:.3f}; P(any contact) {b2['p_any_contact']:.3f}. Calibration windows: "
                  f"{b2['n_cal_windows']} available, {b2['n_needed_alpha_delta_over_T']} needed for alpha = delta/T (T = 1000)."]
            o = R.get("onset")
            if o:
                L += [f"- Certificate onset: {o['n_never_certified']} of {o['n_episodes']} episodes ({o['share_never_certified']:.1%}) never get a "
                      f"returnable certificate; mean cost {f(o['mean_cost_never_certified'], 2)} in them vs {f(o['mean_cost_certified_episodes'], 2)} "
                      f"in the others; they hold {o['share_recovery_steps_in_never']:.1%} of recovery steps, "
                      f"{o['share_recovery_contacts_in_never']:.1%} of recovery contacts and {o['share_all_contacts_in_never']:.1%} of all contacts; "
                      f"recovery steps after the first certificate: {o['recovery_after_certified']}."]
    L += md_more(res)
    L += ["", "## Holm over the Round-4 tests so far", "",
          "Significant = CI of the mean paired difference excludes 0 and Wilcoxon p < 0.05 (the pre-registered criterion), in either direction; "
          "a reduction is claimed only for a significant *decrease*.", "",
          "| test | mean diff [CI] | p | p (Holm) | direction | significant | significant (Holm) |",
          "|---|---|---|---|---|---|---|"]
    for h in res["holm"]:
        L.append(f"| {h['test']} | {h['mean_diff']:+.4f} [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}] | {h['p']:.3g} | {h['p_holm']:.3g} | {h['direction']} | "
                 f"{'yes' if h['supported'] else 'no'} | {'yes' if h['supported_holm'] else 'no'} |")
    with open(path, "w", encoding="utf8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
