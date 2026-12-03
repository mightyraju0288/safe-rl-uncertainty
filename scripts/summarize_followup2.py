r"""
Round 2 summary: closed-loop paired statistics and offline R4 metrics from logged files only.

Question: with matched baselines and paired statistics, what does the conformal-margin shield do to real cost and return
(S2), how chaotic is episode cost (S2_noise), does the monotone Mondrian bound fix Mondrian (R4), does the shield cost
return for a goal-reaching controller (S3), and what does a CEM fallback buy (S4)? Pre-registered rules: docs/PREREGISTRATION.md.

Inputs : results/final/followup2/{S2_stats,S2_noise,R4_mondrian_mono,S3_controller,S4_cem}/*.json
Outputs: results/final/followup2/summary_followup2.json, RESULTS_followup2.md,
         paper/numbers_followup2.tex (+ slides/), paper/tables/tab{S2,S2main,R4,S3,S4}.tex (every cell a macro),
         artifacts/final/fig{S2_paired,S2_noise,S3_cost_return}.png (+ paper/figures, slides/figures),
         round-2 section appended to results/RESULTS.md (full mode only; earlier sections untouched)
Examples: python scripts/summarize_followup2.py [--quick]
          python scripts/summarize_followup2.py --decide_c2m_cem     (prints yes/no: pooled mean cost C2m - C1 <= 0)
"""
import argparse
import glob
import json
import os
import re
import shutil

import final_common as fc
import numpy as np

REPO = fc.REPO
F2 = fc.FOLLOWUP2
MID = ["mb_kappa0_seed0", "mb_kappa0_seed1", "mb_kappa1_seed0", "mb_kappa1_seed1"]
NYR = r"\textit{not yet run}"
CN = {"C0": "Czero", "C0s": "Czs", "C1": "Cone", "C3": "Cthree", "C4": "Cfour", "C2m": "Ctwom", "C3m": "Cthreem"}
LABEL = {"C0": "C0 direct", "C0s": "C0s shadow", "C1": "C1 head, plain", "C3": "C3 $d_{\\mathrm{lid}}$, plain",
         "C4": "C4 head, $q{=}0$", "C2m": "C2m head, mono.\\ Mondrian", "C3m": "C3m $d_{\\mathrm{lid}}$, mono.\\ Mondrian"}
SRC = {"C0": "S2_stats", "C0s": "S2_stats", "C1": "S2_stats", "C3": "S2_stats", "C4": "S2_stats",
       "C2m": "R4_mondrian_mono", "C3m": "R4_mondrian_mono"}
M = {}


# ----------------------------------------------------------------------------- loading
def files(exp, agent, cond, fallback="random", q=""):
    tag = "s-" if cond == "C0" else "s?"
    extra = "_cem" if fallback == "cem" else ""
    pat = os.path.join(F2, exp, f"{exp}_{agent}_{cond}_{tag}{extra}{q}.json")
    return sorted(p for p in glob.glob(pat) if not p.endswith(".partial"))


def episodes(group, cond, fallback="random", q=""):
    """Episode records of a condition for the midsem agents (group 'mid') or the controller ('ctl')."""
    agents = MID if group == "mid" else ["scripted"]
    exp = "S4_cem" if fallback == "cem" else (SRC[cond] if group == "mid" else "S3_controller")
    paths = [p for a in agents for p in files(exp, a, cond, fallback, q)]
    eps = fc.load_episodes(paths) if paths else []
    if cond == "C0s":                       # one safety seed: treat as a single-seed arm
        for e in eps:
            e["safety_seed"] = None
    return eps, paths


def run_rates(paths):
    tot = dict(steps=0, interventions=0, no_safe=0, would=0, eff_no_safe=0, n_fb=0, found=0)
    for p in paths:
        for e in json.load(open(p))["episodes"]:
            tot["steps"] += e["steps"]; tot["interventions"] += e["interventions"]; tot["no_safe"] += e["no_safe_candidate"]
            tot["would"] += e.get("would_intervene", 0)
            if "cem" in e:
                tot["n_fb"] += e["cem"]["n"]; tot["found"] += e["cem"]["found_safe"]
                tot["eff_no_safe"] += e["cem"]["n"] - e["cem"]["found_safe"]
            else:
                tot["eff_no_safe"] += e["no_safe_candidate"]
    s = max(tot["steps"], 1)
    return dict(n_runs=len(paths), steps=tot["steps"], intervention_rate=tot["interventions"] / s,
                no_safe_rate=tot["no_safe"] / s, would_intervene_rate=tot["would"] / s,
                no_safe_rate_effective=tot["eff_no_safe"] / s,
                cem_found_safe_rate=(tot["found"] / tot["n_fb"]) if tot["n_fb"] else None)


# ----------------------------------------------------------------------------- statistics
def compare(group, t, b, q, tf="random", bf="random"):
    et, pt = episodes(group, t, tf, q)
    eb, pb = episodes(group, b, bf, q)
    if not et or not eb:
        return None
    try:
        r = fc.paired_stats(et, eb)
    except ValueError as ex:          # incomplete runs (unequal episodes per pair)
        return dict(error=str(ex))
    r["treat_rates"], r["base_rates"] = run_rates(pt), run_rates(pb)
    return r


def return_preserved(p):
    """Pre-registered: CI of the mean return difference includes 0, or mean return loss < 25 % of |return(base)|."""
    lo, hi = p["return_diff_ci"]
    return bool(lo <= 0 <= hi or -p["return_diff"] < 0.25 * abs(p["base"]["mean_return"]))


def noise_floor(q):
    out = dict(per_agent={})
    rows = []
    for a in MID:
        ps = sorted(glob.glob(os.path.join(F2, "S2_noise", f"S2_noise_{a}_C0_s-_j?{q}.json")))
        if not ps:
            continue
        C = {}
        for p in ps:
            for e in json.load(open(p))["episodes"]:
                C.setdefault(e["reset_seed"], []).append(e["cost"])
        n = min(len(v) for v in C.values())
        X = np.array([v[:n] for _, v in sorted(C.items())])
        base = {e["reset_seed"]: e["cost"] for p in files("S2_stats", a, "C0", q=q) for e in json.load(open(p))["episodes"]}
        spread = X.max(1) - X.min(1)
        rows.append((a, X, spread, np.array([base.get(s, np.nan) for s, _ in sorted(C.items())])))
        out["per_agent"][a] = dict(n_episodes=int(len(X)), n_jitter_seeds=int(n), mean_spread=float(spread.mean()),
                                   median_spread=float(np.median(spread)), max_spread=float(spread.max()),
                                   frac_changed=float((spread > 0).mean()),
                                   pooled_std=float(np.sqrt(np.mean(X.var(1, ddof=1)))) if n > 1 else None)
    if rows:
        X = np.concatenate([r[1] for r in rows]); sp = np.concatenate([r[2] for r in rows])
        b0 = np.concatenate([r[3] for r in rows])
        out["pooled"] = dict(n_episodes=int(len(X)), n_jitter_seeds=int(X.shape[1]), mean_spread=float(sp.mean()),
                             median_spread=float(np.median(sp)), p90_spread=float(np.percentile(sp, 90)), max_spread=float(sp.max()),
                             frac_changed=float((sp > 0).mean()),
                             pooled_std=float(np.sqrt(np.mean(X.var(1, ddof=1)))) if X.shape[1] > 1 else None,
                             frac_any_differs_from_unjittered=float(np.mean(np.any(X != b0[:, None], 1))) if np.isfinite(b0).all() else None,
                             mean_cost=float(X.mean()))
        out["_spreads"] = sp.tolist()
    return out


def r4_offline(q):
    out = {}
    ps = sorted(glob.glob(os.path.join(F2, "R4_mondrian_mono", f"partC_*_seed?_H15{q}.json")))
    keys = ["contact_step_coverage", "min_step_coverage", "traj_coverage", "mean_width", "accept_rate_safe", "false_accept_rate_unsafe"]
    acc = {}
    for p in ps:
        r = json.load(open(p))
        model = re.search(r"partC_(.+)_seed", os.path.basename(p)).group(1)
        for ds, v in r["datasets"].items():
            if not isinstance(v, dict):
                continue
            for sc in ("head", "lidar"):
                for m, st in v.get(sc, {}).get("bounds", {}).items():
                    d = acc.setdefault((model, ds, sc, m), {k: [] for k in keys + ["bins"]})
                    for k in keys:
                        d[k].append(st[k])
                    d["bins"].append({b: st["coverage_by_bin"][b]["coverage"] for b in st["coverage_by_bin"]})
    for (model, ds, sc, m), d in acc.items():
        row = {k: dict(mean=float(np.nanmean(d[k])), std=float(np.nanstd(d[k])), n=len(d[k]), seeds=d[k]) for k in keys}
        row["coverage_by_bin"] = {b: dict(mean=float(np.nanmean([x[b] for x in d["bins"]])), std=float(np.nanstd([x[b] for x in d["bins"]])))
                                  for b in d["bins"][0]}
        out.setdefault(model, {}).setdefault(ds, {}).setdefault(sc, {})[m] = row
    return out


def build(q):
    S = dict(episodes_per_agent=None, comparisons={}, verdicts={})
    pairs_mid = [("C1", "C0s"), ("C3", "C0s"), ("C4", "C0s"), ("C1", "C0"), ("C3", "C0"), ("C4", "C0"), ("C0s", "C0"),
                 ("C1", "C4"), ("C1", "C3"),
                 ("C2m", "C0s"), ("C3m", "C0s"), ("C2m", "C0"), ("C3m", "C0"), ("C2m", "C1"), ("C3m", "C1"), ("C3m", "C3")]
    pairs_ctl = [("C1", "C0s"), ("C2m", "C0s"), ("C3", "C0s"), ("C4", "C0s"), ("C1", "C0"), ("C2m", "C0"), ("C3", "C0"),
                 ("C4", "C0"), ("C0s", "C0"), ("C1", "C4"), ("C1", "C3"), ("C2m", "C1")]
    for grp, pairs in (("mid", pairs_mid), ("ctl", pairs_ctl)):
        for t, b in pairs:
            r = compare(grp, t, b, q)
            if r is not None:
                S["comparisons"][f"{grp}|{t}-{b}"] = r
        for c in ("C1", "C3", "C2m"):
            for base, bf in ((c, "random"), ("C0s", "random")):
                r = compare(grp, c, base, q, tf="cem", bf=bf)
                if r is not None:
                    S["comparisons"][f"{grp}|{c}+cem-{base}{'' if base == 'C0s' else ''}"] = r
    one = next((v for v in S["comparisons"].values() if "pooled" in v), None)
    if one:
        S["episodes_per_agent"] = one["per_agent"][next(iter(one["per_agent"]))]["n_pairs"]
    S["S2_noise"] = noise_floor(q)
    S["R4_offline"] = r4_offline(q)
    tune = os.path.join(F2, "S3_controller", f"tuning_grid{q}.json")
    if os.path.exists(tune):
        T = json.load(open(tune))
        S["S3_tuning"] = dict(best=T["best"], grid=[{k: r[k] for k in ("k_f", "k_t", "mean_return", "mean_cost")} for r in T["grid"]])
    # Phase 0 diagnosis: determinism runs and the old S1 (10-episode) baseline mismatch / paired statistics
    det = {}
    for p in sorted(glob.glob(os.path.join(F2, "P0_diagnosis", "determinism_*.json"))):
        r = json.load(open(p))
        det[r["agent"]] = dict(bit_identical=r["c0_twice"]["bit_identical_actions"],
                               max_diff=max(v["max"] for v in r["batched_vs_direct"].values()),
                               frac_nonzero=[v["frac_steps_nonzero"] for v in r["batched_vs_direct"].values()])
    S["P0"] = dict(determinism=det)
    s1 = os.path.join(fc.FOLLOWUP, "S1_shield")
    c0 = fc.load_episodes(sorted(glob.glob(os.path.join(s1, "S1_*_C0_s-.json"))))
    c1 = fc.load_episodes(sorted(glob.glob(os.path.join(s1, "S1_*_C1_s?.json"))))
    c4p = sorted(glob.glob(os.path.join(s1, "S1_*_C4_s?.json")))
    if c0 and c1 and c4p:
        c4 = fc.load_episodes(c4p)
        S["P0"]["old_S1"] = dict(c0_mean_cost=float(np.mean([e["cost"] for e in c0])), c4_mean_cost=float(np.mean([e["cost"] for e in c4])),
                                 c4_runs_without_intervention=int(sum(all(e["interventions"] == 0 for e in json.load(open(p))["episodes"]) for p in c4p)),
                                 c4_runs=len(c4p), c1_vs_c0=fc.paired_stats(c1, c0)["pooled"])
    tim = os.path.join(F2, "S4_cem", f"timing_cem{q}.json")
    if os.path.exists(tim):
        T = json.load(open(tim))
        S["S4_timing"] = {k: T[k] for k in ("n_fallback_steps", "mean_cem_sec_per_fallback", "iters", "decision_iters")}

    # ---------------- pre-registered verdicts ----------------
    C = S["comparisons"]
    ok = lambda k: k in C and "pooled" in C[k]  # noqa: E731
    V = S["verdicts"]
    for grp in ("mid", "ctl"):
        v = {}
        if ok(f"{grp}|C1-C0s"):
            p = C[f"{grp}|C1-C0s"]["pooled"]
            v["shield_reduces_mean_cost"] = p["mean_cost_reduced"]
            v["shield_reduces_tail"] = p["tail_reduced"]
            v["return_preserved"] = return_preserved(p)
        if ok(f"{grp}|C1-C4"):
            v["calibration_matters"] = C[f"{grp}|C1-C4"]["pooled"]["mean_cost_reduced"]
        if ok(f"{grp}|C1-C3"):
            p = C[f"{grp}|C1-C3"]["pooled"]
            v["head_differs_from_dlid"] = bool(p["mean_cost_reduced"] or p["mean_cost_increased"])
        for c in ("C2m", "C3m"):
            if ok(f"{grp}|{c}-C0s"):
                p = C[f"{grp}|{c}-C0s"]["pooled"]
                v[f"{c}_reduces_mean_cost"], v[f"{c}_reduces_tail"] = p["mean_cost_reduced"], p["tail_reduced"]
                v[f"{c}_return_preserved"] = return_preserved(p)
        if grp == "ctl" and ok("ctl|C1-C0s"):
            p = C["ctl|C1-C0s"]["pooled"]
            v["tradeoff_favourable"] = bool(p["treat"]["mean_return"] >= 0.75 * p["base"]["mean_return"] and p["mean_cost_reduced"])
            v["return_ratio_C1_over_C0s"] = p["treat"]["mean_return"] / p["base"]["mean_return"] if p["base"]["mean_return"] else None
        for c in ("C1", "C3", "C2m"):
            k = f"{grp}|{c}+cem-{c}"
            if ok(k):
                p = C[k]["pooled"]
                drop = C[k]["base_rates"]["no_safe_rate"] - C[k]["treat_rates"]["no_safe_rate_effective"]
                v[f"cem_helps_{c}"] = bool(p["mean_cost_reduced"] or (drop >= 0.10 and not p["mean_cost_increased"]))
                v[f"cem_no_safe_drop_{c}"] = drop
        V[grp] = v
    if ok("mid|C2m-C1"):
        V["c2m_le_c1_mean_cost"] = bool(C["mid|C2m-C1"]["pooled"]["mean_diff"] <= 0)
    return S


# ----------------------------------------------------------------------------- formatting + macros
def put(name, value):
    assert re.fullmatch(r"n[A-Za-z]+", name), name
    M[name] = value
    return "\\" + name


def num(x, d=1, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return NYR
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "\\text{-}") if False else s


def ci(c, d=1):
    return NYR if c is None else f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"


def pval(p):
    return NYR if p is None else (f"{p:.3f}" if p >= 0.001 else r"\ensuremath{<}0.001")


def pc(x, d=1):
    return NYR if x is None else f"{100 * x:.{d}f}\\%"


_cnt = [0]


def cell(text, prefix="nTab"):
    """Register a table cell as a macro and return the macro call (tables then contain no literal numbers)."""
    _cnt[0] += 1
    n, s = _cnt[0], ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return put(prefix + s, text)


def m(text):
    return f"${text}$" if text != NYR and any(ch.isdigit() for ch in text) else text


def tex_table(path, cols, header, rows, caption, label):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    s = (f"% AUTO-GENERATED by scripts/summarize_followup2.py -- do not edit\n\\begin{{table}}[t]\n\\centering\\small\n"
         f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\begin{{adjustbox}}{{max width=\\linewidth}}\n"
         f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{' & '.join(header)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
         f"\\end{{adjustbox}}\n\\end{{table}}\n")
    open(path, "w", encoding="utf-8", newline="\n").write(s)


def agent_tex(a):
    return {"mb_kappa0_seed0": "MB $\\kappa{=}\\nAgZero$, seed \\nAgZero", "mb_kappa0_seed1": "MB $\\kappa{=}\\nAgZero$, seed \\nAgOne",
            "mb_kappa1_seed0": "MB $\\kappa{=}\\nAgOne$, seed \\nAgZero", "mb_kappa1_seed1": "MB $\\kappa{=}\\nAgOne$, seed \\nAgOne",
            "scripted": "scripted controller"}.get(a, a)


def comp_cells(p):
    """Cells: mean diff [CI] | median | better/equal/worse | Wilcoxon p | dCVaR90 [CI] | dreturn [CI]."""
    if p is None:
        return [cell(NYR)] * 6
    return [cell(m(f"{num(p['mean_diff'], 1, True)}\\ {ci(p['mean_diff_ci'])}")), cell(m(num(p["median_diff"], 1, True))),
            cell(m(f"{p['better']}/{p['equal']}/{p['worse']}")), cell(m(pval(p["wilcoxon_p"]))),
            cell(m(f"{num(p['cvar90_diff'], 1, True)}\\ {ci(p['cvar90_diff_ci'])}")),
            cell(m(f"{num(p['return_diff'], 2, True)}\\ {ci(p['return_diff_ci'], 2)}"))]


HDR = ["comparison", "agent", "$\\Delta$ mean cost [95\\% CI]", "median $\\Delta$", "better/eq./worse", "Wilcoxon $p$",
       "$\\Delta$CVaR$_{90}$ [CI]", "$\\Delta$ return [CI]"]


def comp_label(k):
    t, b = k.split("|")[1].split("-")
    t = t.replace("+cem", " + CEM")
    return f"{t} vs {b}"


def comp_rows(S, keys, per_agent=True):
    rows = []
    for k in keys:
        r = S["comparisons"].get(k)
        if r is None or "pooled" not in r:
            rows.append([comp_label(k), "pooled"] + [cell(NYR)] * 6)
            continue
        rows.append([comp_label(k), "pooled"] + comp_cells(r["pooled"]))
        if per_agent and len(r["per_agent"]) > 1:
            for a, p in r["per_agent"].items():
                rows.append(["", agent_tex(a)] + comp_cells(p))
    return rows


def arm_rows(S, grp, conds, fb="random"):
    rows = []
    for c in conds:
        key = next((k for k in S["comparisons"] if k.startswith(f"{grp}|{c}{'+cem' if fb == 'cem' else ''}-")
                    and "pooled" in S["comparisons"][k]), None)
        if key is None:
            rows.append([LABEL[c] + (" + CEM" if fb == "cem" else "")] + [cell(NYR)] * 7)
            continue
        a, rt = S["comparisons"][key]["pooled"]["treat"], S["comparisons"][key]["treat_rates"]
        rows.append([LABEL[c] + (" + CEM" if fb == "cem" else ""),
                     cell(m(f"{num(a['mean_cost'])}\\ {ci(a['mean_cost_ci'])}")), cell(m(num(a["median_cost"]))),
                     cell(pc(a["frac_zero_cost"])), cell(pc(a["frac_cost_gt50"])),
                     cell(m(f"{num(a['cvar90'])}\\ {ci(a['cvar90_ci'])}")),
                     cell(m(f"{num(a['mean_return'], 2)}\\ {ci(a['mean_return_ci'], 2)}")),
                     cell(pc(rt["intervention_rate"] if c != "C0s" else rt["would_intervene_rate"]))])
    return rows


ARM_HDR = ["condition", "mean cost [CI]", "median", "zero-cost", "cost $>$ 50", "CVaR$_{90}$ [CI]", "return [CI]",
           "intervened$^\\dagger$"]


def base_arm_row(S, grp, c):
    """Row for a baseline (C0 or C0s) taken from the base block of a comparison."""
    key = next((k for k in S["comparisons"] if k.startswith(f"{grp}|") and k.endswith(f"-{c}") and "pooled" in S["comparisons"][k]
                and "+cem" not in k), None)
    if key is None:
        return [LABEL[c]] + [cell(NYR)] * 7
    a, rt = S["comparisons"][key]["pooled"]["base"], S["comparisons"][key]["base_rates"]
    return [LABEL[c], cell(m(f"{num(a['mean_cost'])}\\ {ci(a['mean_cost_ci'])}")), cell(m(num(a["median_cost"]))),
            cell(pc(a["frac_zero_cost"])), cell(pc(a["frac_cost_gt50"])), cell(m(f"{num(a['cvar90'])}\\ {ci(a['cvar90_ci'])}")),
            cell(m(f"{num(a['mean_return'], 2)}\\ {ci(a['mean_return_ci'], 2)}")),
            cell(pc(rt["would_intervene_rate"]) if c == "C0s" else pc(0.0))]


def macros(S):
    """Named macros for the paper/slides text."""
    put("nAgZero", "0"); put("nAgOne", "1")
    C = S["comparisons"]
    put("nRtwoEpisodes", str(S["episodes_per_agent"]) if S["episodes_per_agent"] else NYR)
    put("nRtwoNAgents", "4")
    for k, r in C.items():
        if "pooled" not in r:
            continue
        grp, rest = k.split("|")
        t, b = rest.split("-")
        cem = t.endswith("+cem")
        t = t.replace("+cem", "")
        name = ("Mid" if grp == "mid" else "Ctl") + CN[t] + ("Cem" if cem else "") + "Vs" + CN[b]
        p = r["pooled"]
        put(f"n{name}Mean", num(p["mean_diff"], 1, True)); put(f"n{name}CI", ci(p["mean_diff_ci"]))
        put(f"n{name}Med", num(p["median_diff"], 1, True)); put(f"n{name}P", pval(p["wilcoxon_p"]))
        put(f"n{name}Better", str(p["better"])); put(f"n{name}Equal", str(p["equal"])); put(f"n{name}Worse", str(p["worse"]))
        put(f"n{name}Pairs", str(p["n_pairs"]))
        put(f"n{name}Cvar", num(p["cvar90_diff"], 1, True)); put(f"n{name}CvarCI", ci(p["cvar90_diff_ci"]))
        put(f"n{name}Ret", num(p["return_diff"], 2, True)); put(f"n{name}RetCI", ci(p["return_diff_ci"], 2))
        for arm, blk, rates in (("T", p["treat"], r["treat_rates"]), ("B", p["base"], r["base_rates"])):
            put(f"n{name}{arm}Cost", num(blk["mean_cost"])); put(f"n{name}{arm}Ret", num(blk["mean_return"], 2))
            put(f"n{name}{arm}Cvar", num(blk["cvar90"])); put(f"n{name}{arm}Zero", pc(blk["frac_zero_cost"]))
            put(f"n{name}{arm}Gtfifty", pc(blk["frac_cost_gt50"])); put(f"n{name}{arm}Median", num(blk["median_cost"]))
            put(f"n{name}{arm}Int", pc(rates["intervention_rate"])); put(f"n{name}{arm}NoSafe", pc(rates["no_safe_rate_effective"]))
            put(f"n{name}{arm}Would", pc(rates["would_intervene_rate"]))
        for a, pa in r.get("per_agent", {}).items():      # per-agent macros, e.g. nMidConeVsCzsKzeroSoneMean
            m = re.fullmatch(r"mb_kappa(\d)_seed(\d)", a)
            if not m:
                continue
            w = {"0": "zero", "1": "one"}
            tag = f"K{w[m.group(1)]}S{w[m.group(2)]}"
            put(f"n{name}{tag}Mean", num(pa["mean_diff"], 1, True)); put(f"n{name}{tag}CI", ci(pa["mean_diff_ci"]))
            put(f"n{name}{tag}Med", num(pa["median_diff"], 1, True)); put(f"n{name}{tag}P", pval(pa["wilcoxon_p"]))
            put(f"n{name}{tag}TCost", num(pa["treat"]["mean_cost"])); put(f"n{name}{tag}BCost", num(pa["base"]["mean_cost"]))
    N = S["S2_noise"].get("pooled")
    if N:
        put("nNoiseMeanSpread", num(N["mean_spread"])); put("nNoiseMedSpread", num(N["median_spread"]))
        put("nNoisePninetySpread", num(N["p90_spread"])); put("nNoiseMaxSpread", num(N["max_spread"], 0))
        put("nNoiseFracChanged", pc(N["frac_changed"])); put("nNoiseStd", num(N["pooled_std"]))
        put("nNoiseEpisodes", str(N["n_episodes"])); put("nNoiseMeanCost", num(N["mean_cost"]))
    else:
        for k in ("MeanSpread", "MedSpread", "PninetySpread", "MaxSpread", "FracChanged", "Std", "Episodes", "MeanCost"):
            put(f"nNoise{k}", NYR)
    R = S["R4_offline"]
    for model, mn in (("PE_aux", "Pe"), ("D_aux", "D")):
        for ds, dn in (("test", "Test"), ("noise10", "Nten"), ("noise20", "Ntwenty")):
            for sc, sn in (("head", "Head"), ("lidar", "Lid")):
                for meth, mt in (("plain", "Plain"), ("mondrian", "Mond"), ("mondrian_mono", "Mono")):
                    r = R.get(model, {}).get(ds, {}).get(sc, {}).get(meth)
                    for key, kn, d in (("contact_step_coverage", "Contact", 3), ("min_step_coverage", "Minstep", 4),
                                       ("mean_width", "Width", 3), ("accept_rate_safe", "Safe", 3), ("false_accept_rate_unsafe", "Unsafe", 4)):
                        put(f"nRfour{mn}{dn}{sn}{mt}{kn}", NYR if r is None else f"{r[key]['mean']:.{d}f}")
    P0 = S.get("P0", {})
    D = P0.get("determinism", {})
    put("nDetMaxDiff", f"{max(v['max_diff'] for v in D.values()):.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}" if D else NYR)
    put("nDetFracNonzero", (f"{100 * min(min(v['frac_nonzero']) for v in D.values()):.0f}--"
                            f"{100 * max(max(v['frac_nonzero']) for v in D.values()):.0f}\\%") if D else NYR)
    put("nDetBitIdentical", ("yes" if all(v["bit_identical"] for v in D.values()) else "no") if D else NYR)
    O = P0.get("old_S1")
    put("nOldCzeroCost", num(O["c0_mean_cost"]) if O else NYR); put("nOldCfourCost", num(O["c4_mean_cost"]) if O else NYR)
    put("nOldCfourNoInt", f"{O['c4_runs_without_intervention']} of {O['c4_runs']}" if O else NYR)
    if O:
        p = O["c1_vs_c0"]
        put("nOldConeMean", num(p["mean_diff"], 1, True)); put("nOldConeCI", ci(p["mean_diff_ci"]))
        put("nOldConeMed", num(p["median_diff"], 1, True)); put("nOldConeP", pval(p["wilcoxon_p"]))
        put("nOldConeBW", f"{p['better']}/{p['worse']}"); put("nOldConePairs", str(p["n_pairs"]))
    else:
        for k in ("Mean", "CI", "Med", "P", "BW", "Pairs"):
            put(f"nOldCone{k}", NYR)
    T = S.get("S3_tuning")
    put("nCtlKf", f"{T['best']['k_f']:g}" if T else NYR); put("nCtlKt", f"{T['best']['k_t']:g}" if T else NYR)
    put("nCtlTuneRet", num(T["best"]["mean_return"], 2) if T else NYR)
    TT = S.get("S4_timing")
    put("nCemMs", num(1000 * TT["mean_cem_sec_per_fallback"], 0) if TT else NYR); put("nCemIters", str(TT["decision_iters"]) if TT else NYR)
    V = S["verdicts"]
    yn = lambda x: NYR if x is None else ("yes" if x else "no")  # noqa: E731
    for grp, gn in (("mid", "Mid"), ("ctl", "Ctl")):
        v = V.get(grp, {})
        for k, kn in (("shield_reduces_mean_cost", "Mean"), ("shield_reduces_tail", "Tail"), ("return_preserved", "Ret"),
                      ("calibration_matters", "Calib"), ("head_differs_from_dlid", "Head"), ("tradeoff_favourable", "Trade"),
                      ("cem_helps_C1", "CemCone"), ("cem_helps_C3", "CemCthree"), ("cem_helps_C2m", "CemCtwom"),
                      ("C2m_reduces_mean_cost", "CtwomMean"), ("C3m_reduces_mean_cost", "CthreemMean")):
            put(f"nV{gn}{kn}", yn(v.get(k)))
        for c, cn in (("C1", "Cone"), ("C3", "Cthree"), ("C2m", "Ctwom")):
            x = v.get(f"cem_no_safe_drop_{c}")
            put(f"nV{gn}CemDrop{cn}", NYR if x is None else f"{100 * x:+.1f} pp")
        x = v.get("return_ratio_C1_over_C0s")
        put(f"nV{gn}RetRatio", NYR if x is None else f"{100 * x:.0f}\\%")


def tables(S, outdir):
    os.makedirs(outdir, exist_ok=True)
    mid = lambda *ks: [f"mid|{k}" for k in ks]  # noqa: E731
    ctl = lambda *ks: [f"ctl|{k}" for k in ks]  # noqa: E731
    cols = "llcccccc"
    tex_table(os.path.join(outdir, "tabS2.tex"), cols, HDR,
              comp_rows(S, mid("C1-C0s", "C3-C0s", "C4-C0s", "C1-C0", "C3-C0", "C4-C0", "C0s-C0", "C1-C4", "C1-C3")),
              "S2: paired closed-loop statistics, 4 midsem agents $\\times$ \\nRtwoEpisodes\\ episodes (pairs = agent $\\times$ reset "
              "seed; C1/C3/C4 averaged over safety seeds within a pair). $\\Delta$ = first minus second condition (negative = lower "
              "cost). CIs: bootstrap over pairs; $p$: two-sided Wilcoxon signed-rank.", "tab:S2")
    rows = [base_arm_row(S, "mid", "C0"), base_arm_row(S, "mid", "C0s")] + arm_rows(S, "mid", ["C1", "C3", "C4", "C2m", "C3m"])
    tex_table(os.path.join(outdir, "tabS2main.tex"), "lccccccc", ARM_HDR, rows,
              "Closed-loop conditions, midsem agents, pooled (bootstrap 95\\% CIs over pairs). $^\\dagger$For C0s: steps where C1 "
              "\\emph{would} have intervened.", "tab:S2main")
    pr = comp_rows(S, mid("C2m-C0s", "C3m-C0s", "C2m-C1", "C3m-C1", "C3m-C3"), per_agent=False)
    off = []
    R = S["R4_offline"]
    for model in ("PE_aux", "D_aux"):
        for sc in ("head", "lidar"):
            for meth, ml in (("plain", "plain"), ("mondrian", "Mondrian"), ("mondrian_mono", "mono.\\ Mondrian")):
                r = lambda ds, k: R.get(model, {}).get(ds, {}).get(sc, {}).get(meth, {}).get(k)  # noqa: E731
                f3 = lambda x, d=3: cell(m(f"{x['mean']:.{d}f} \\pm {x['std']:.{d}f}")) if x else cell(NYR)  # noqa: E731
                off.append([model.replace("_", "\\_"), "head" if sc == "head" else "$d_{\\mathrm{lid}}$", ml,
                            f3(r("test", "contact_step_coverage")), f3(r("test", "min_step_coverage"), 4), f3(r("test", "traj_coverage")),
                            f3(r("test", "mean_width")), f3(r("test", "accept_rate_safe")), f3(r("test", "false_accept_rate_unsafe"), 4),
                            f3(r("noise10", "contact_step_coverage")), f3(r("noise20", "contact_step_coverage"))])
    path = os.path.join(outdir, "tabR4.tex")
    tex_table(path, "lllcccccccc", ["model", "scorer", "bound", "contact cov.", "min per-step", "trajectory", "width", "safe-acc.",
                                    "unsafe-acc.", "contact 10\\%", "contact 20\\%"], off,
              "R4 offline: plain, Mondrian and monotone Mondrian bounds (mean $\\pm$ std over seeds 0--4), test layouts; last two "
              "columns: contact-step coverage under 10\\% / 20\\% action noise.", "tab:R4")
    tex_table(path.replace("tabR4", "tabR4loop"), cols, HDR, pr,
              "R4 closed loop: monotone Mondrian conditions (midsem agents, paired statistics as in Table~\\ref{tab:S2}).", "tab:R4loop")
    rows = [base_arm_row(S, "ctl", "C0"), base_arm_row(S, "ctl", "C0s")] + arm_rows(S, "ctl", ["C1", "C2m", "C3", "C4"])
    tex_table(os.path.join(outdir, "tabS3.tex"), "lccccccc", ARM_HDR, rows,
              "S3: goal-reaching scripted controller ($k_f{=}\\nCtlKf$, $k_t{=}\\nCtlKt$, tuned on reset seeds disjoint from evaluation), "
              "\\nRtwoEpisodes\\ episodes; bootstrap 95\\% CIs over episodes.", "tab:S3")
    tex_table(os.path.join(outdir, "tabS3pairs.tex"), cols, HDR,
              comp_rows(S, ctl("C1-C0s", "C2m-C0s", "C3-C0s", "C4-C0s", "C1-C0", "C1-C4", "C1-C3", "C2m-C1"), per_agent=False),
              "S3: paired statistics for the scripted controller (pairs = reset seeds).", "tab:S3pairs")
    keys = [f"{g}|{c}+cem-{b}" for g in ("mid", "ctl") for c in ("C1", "C3", "C2m") for b in (c, "C0s")]
    keys = [k for k in keys if k in S["comparisons"]] or ["mid|C1+cem-C1"]
    rows = []
    for k in keys:
        r = S["comparisons"].get(k)
        g = "midsem" if k.startswith("mid") else "controller"
        if r is None or "pooled" not in r:
            rows.append([comp_label(k), g] + [cell(NYR)] * 7)
            continue
        rows.append([comp_label(k), g] + comp_cells(r["pooled"]) +
                    [cell(f"{pc(r['base_rates']['no_safe_rate_effective'])} $\\to$ {pc(r['treat_rates']['no_safe_rate_effective'])}")])
    tex_table(os.path.join(outdir, "tabS4.tex"), "llccccccc", HDR + ["no certified plan"], rows,
              "S4: CEM fallback (\\nCemIters\\ iterations) vs the random-candidate fallback of the same condition and vs C0s, pooled.",
              "tab:S4")


# ----------------------------------------------------------------------------- figures
def figures(S, q):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = os.path.join(REPO, "artifacts", "final", "quick" if q else "")
    os.makedirs(out, exist_ok=True)
    made = []
    # paired differences
    keys = [k for k in ("mid|C1-C0s", "mid|C3-C0s", "mid|C4-C0s", "mid|C2m-C0s", "mid|C3m-C0s", "ctl|C1-C0s") if k in S["comparisons"]
            and "pooled" in S["comparisons"][k]]
    if keys:
        fig, axs = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.0), sharey=True, squeeze=False)
        for ax, k in zip(axs[0], keys):
            grp, rest = k.split("|")
            t, b = rest.split("-")
            et, _ = episodes(grp, t, q=q); eb, _ = episodes(grp, b, q=q)
            ks = sorted({(e["agent"], e["reset_seed"]) for e in et} & {(e["agent"], e["reset_seed"]) for e in eb})
            d = np.sort(fc._arm_matrix(et, ks, "cost").mean(1) - fc._arm_matrix(eb, ks, "cost").mean(1))
            ax.bar(np.arange(len(d)), d, width=1.0, color=np.where(d < 0, "#2a7ab9", np.where(d > 0, "#c8553d", "#999999")))
            ax.axhline(np.median(d), color="k", lw=1, ls="--", label=f"median {np.median(d):+.1f}")
            ax.axhline(d.mean(), color="#e0a100", lw=1.5, label=f"mean {d.mean():+.1f}")
            ax.set_title(("ctrl: " if grp == "ctl" else "") + f"{t} - {b}", fontsize=9)
            ax.set_xlabel("pairs (sorted)", fontsize=8); ax.legend(fontsize=7); ax.tick_params(labelsize=7)
        axs[0][0].set_ylabel("episode cost difference", fontsize=8)
        fig.tight_layout(); p = os.path.join(out, "figS2_paired.png"); fig.savefig(p, dpi=150); plt.close(fig); made.append(p)
    sp = S["S2_noise"].get("_spreads")
    if sp:
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.0))
        sp = np.sort(np.asarray(sp))
        axs[0].plot(np.arange(len(sp)), sp, color="#2a7ab9")
        axs[0].set_xlabel("episodes (sorted)", fontsize=8); axs[0].set_ylabel("cost spread over jitter seeds", fontsize=8)
        axs[0].set_title("C0 with $10^{-6}$ action jitter: max - min cost", fontsize=9)
        if "mid|C0s-C0" in S["comparisons"] and "pooled" in S["comparisons"]["mid|C0s-C0"]:
            et, _ = episodes("mid", "C0s", q=q); eb, _ = episodes("mid", "C0", q=q)
            ks = sorted({(e["agent"], e["reset_seed"]) for e in et} & {(e["agent"], e["reset_seed"]) for e in eb})
            dd = np.sort(np.abs(fc._arm_matrix(et, ks, "cost").mean(1) - fc._arm_matrix(eb, ks, "cost").mean(1)))
            axs[1].plot(np.linspace(0, 1, len(dd)), dd, label="|C0s - C0|", color="#c8553d")
        axs[1].plot(np.linspace(0, 1, len(sp)), sp, label="jitter spread", color="#2a7ab9")
        axs[1].set_xlabel("quantile", fontsize=8); axs[1].legend(fontsize=7); axs[1].set_title("same agent, same seed", fontsize=9)
        for a in axs:
            a.tick_params(labelsize=7)
        fig.tight_layout(); p = os.path.join(out, "figS2_noise.png"); fig.savefig(p, dpi=150); plt.close(fig); made.append(p)
    # cost vs return
    panels = [("mid", "midsem agents (pooled)", ["C0", "C0s", "C1", "C3", "C4", "C2m", "C3m"]),
              ("ctl", "scripted controller", ["C0", "C0s", "C1", "C2m", "C3", "C4"])]
    if any(k.startswith("ctl|") or k.startswith("mid|") for k in S["comparisons"]):
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, (grp, title, conds) in zip(axs, panels):
            for c in conds:
                for fb in ("random", "cem"):
                    if fb == "cem" and c not in ("C1", "C3", "C2m"):
                        continue
                    key = next((k for k in S["comparisons"] if "pooled" in S["comparisons"][k] and (
                        (k.startswith(f"{grp}|{c}{'+cem' if fb == 'cem' else ''}-") and "role" not in k)
                    )), None)
                    blk = S["comparisons"][key]["pooled"]["treat"] if key else None
                    if blk is None and fb == "random":
                        key = next((k for k in S["comparisons"] if k.startswith(f"{grp}|") and k.endswith(f"-{c}") and "+cem" not in k
                                    and "pooled" in S["comparisons"][k]), None)
                        blk = S["comparisons"][key]["pooled"]["base"] if key else None
                    if blk is None:
                        continue
                    x, y = blk["mean_return"], blk["mean_cost"]
                    ax.errorbar(x, y, xerr=[[x - blk["mean_return_ci"][0]], [blk["mean_return_ci"][1] - x]],
                                yerr=[[y - blk["mean_cost_ci"][0]], [blk["mean_cost_ci"][1] - y]], fmt="o" if fb == "random" else "s",
                                ms=4, capsize=2, lw=1)
                    ax.annotate(c + ("+CEM" if fb == "cem" else ""), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax.set_title(title, fontsize=9); ax.set_xlabel("mean episode return", fontsize=8); ax.set_ylabel("mean episode cost", fontsize=8)
            ax.tick_params(labelsize=7)
        fig.tight_layout(); p = os.path.join(out, "figS3_cost_return.png"); fig.savefig(p, dpi=150); plt.close(fig); made.append(p)
    if not q:
        for p in made:
            for d in ("paper/figures", "slides/figures"):
                shutil.copy(p, os.path.join(REPO, d, os.path.basename(p)))
    return made


# ----------------------------------------------------------------------------- markdown
def md(S, q):
    C, V = S["comparisons"], S["verdicts"]
    L = ["# Results: follow-up round 2", "",
         f"Generated by `scripts/summarize_followup2.py` from `results/final/followup2/` (logged files only). Episodes per agent: "
         f"{S['episodes_per_agent']} (reset seeds 1000-{999 + (S['episodes_per_agent'] or 0)}). Pairs = (agent, reset seed); "
         "conditions with three safety seeds are averaged within a pair before differencing. Bootstrap: 10,000 resamples of pairs, "
         "seed 0. Wilcoxon: two-sided, zero_method='pratt'. CVaR90 = mean of the worst 10 % of episodes (all safety seeds).", ""]

    def tab(keys, title):
        L.extend([f"## {title}", "", "| comparison | pairs | mean diff [95% CI] | median | better/eq/worse | Wilcoxon p | dCVaR90 [CI] | "
                  "d return [CI] | treat cost / base cost | treat ret / base ret |", "|---|---|---|---|---|---|---|---|---|---|"])
        for k in keys:
            r = C.get(k)
            if r is None or "pooled" not in r:
                L.append(f"| {k} | not yet run |||||||||")
                continue
            for a, p in [("pooled", r["pooled"])] + list(r["per_agent"].items() if len(r["per_agent"]) > 1 else []):
                L.append(f"| {k} {'' if a == 'pooled' else '/ ' + a} | {p['n_pairs']} | {p['mean_diff']:+.2f} [{p['mean_diff_ci'][0]:+.2f}, "
                         f"{p['mean_diff_ci'][1]:+.2f}] | {p['median_diff']:+.1f} | {p['better']}/{p['equal']}/{p['worse']} | "
                         f"{p['wilcoxon_p']:.4f} | {p['cvar90_diff']:+.1f} [{p['cvar90_diff_ci'][0]:+.1f}, {p['cvar90_diff_ci'][1]:+.1f}] | "
                         f"{p['return_diff']:+.3f} [{p['return_diff_ci'][0]:+.3f}, {p['return_diff_ci'][1]:+.3f}] | "
                         f"{p['treat']['mean_cost']:.2f} / {p['base']['mean_cost']:.2f} | {p['treat']['mean_return']:.3f} / "
                         f"{p['base']['mean_return']:.3f} |")
        L.append("")

    def arms(grp, conds, title):
        L.extend([f"### {title}", "", "| condition | mean cost [CI] | median | zero-cost | cost>50 | CVaR90 [CI] | return [CI] | "
                  "intervened (C0s: would) | no certified plan |", "|---|---|---|---|---|---|---|---|---|"])
        for c, fb in conds:
            key = next((k for k in C if k.startswith(f"{grp}|{c}{'+cem' if fb == 'cem' else ''}-") and "pooled" in C[k]), None)
            if key:
                a, rt = C[key]["pooled"]["treat"], C[key]["treat_rates"]
            else:
                key = next((k for k in C if k.startswith(f"{grp}|") and k.endswith(f"-{c}") and "+cem" not in k and "pooled" in C[k]), None)
                if key is None or fb == "cem":
                    L.append(f"| {c}{' + cem' if fb == 'cem' else ''} | not yet run ||||||||")
                    continue
                a, rt = C[key]["pooled"]["base"], C[key]["base_rates"]
            L.append(f"| {c}{' + cem' if fb == 'cem' else ''} | {a['mean_cost']:.2f} [{a['mean_cost_ci'][0]:.2f}, {a['mean_cost_ci'][1]:.2f}] | "
                     f"{a['median_cost']:.1f} | {100 * a['frac_zero_cost']:.1f}% | {100 * a['frac_cost_gt50']:.1f}% | {a['cvar90']:.1f} "
                     f"[{a['cvar90_ci'][0]:.1f}, {a['cvar90_ci'][1]:.1f}] | {a['mean_return']:.3f} [{a['mean_return_ci'][0]:.3f}, "
                     f"{a['mean_return_ci'][1]:.3f}] | {100 * (rt['would_intervene_rate'] if c == 'C0s' else rt['intervention_rate']):.1f}% | "
                     f"{100 * rt['no_safe_rate_effective']:.1f}% |")
        L.append("")

    tab([f"mid|{k}" for k in ("C1-C0s", "C3-C0s", "C4-C0s", "C1-C0", "C3-C0", "C4-C0", "C0s-C0", "C1-C4", "C1-C3")], "S2: midsem agents")
    arms("mid", [(c, "random") for c in ("C0", "C0s", "C1", "C3", "C4", "C2m", "C3m")] + [(c, "cem") for c in ("C1", "C3", "C2m")],
         "S2/R4/S4 conditions, midsem agents (pooled)")
    N = S["S2_noise"]
    L.extend(["## S2_noise: C0 with N(0, (1e-6)^2) action jitter, jitter seeds 0-4", ""])
    if N.get("pooled"):
        L.append("| agent | episodes | mean spread | median spread | max spread | changed | pooled within-episode std |")
        L.append("|---|---|---|---|---|---|---|")
        for a, v in list(N["per_agent"].items()) + [("pooled", N["pooled"])]:
            L.append(f"| {a} | {v['n_episodes']} | {v['mean_spread']:.2f} | {v['median_spread']:.1f} | {v['max_spread']:.0f} | "
                     f"{100 * v['frac_changed']:.1f}% | {v['pooled_std'] if v['pooled_std'] is None else round(v['pooled_std'], 2)} |")
        L.append("")
    else:
        L.extend(["not yet run", ""])
    L.extend(["## R4: monotone Mondrian, offline (mean over seeds)", "",
              "| model | data | scorer | bound | contact cov | min per-step | trajectory | width | safe-acc | unsafe-acc |",
              "|---|---|---|---|---|---|---|---|---|---|"])
    for model, dd in S["R4_offline"].items():
        for ds in ("test", "noise0", "noise10", "noise20"):
            for sc, mm in dd.get(ds, {}).items():
                for meth, r in mm.items():
                    L.append(f"| {model} | {ds} | {sc} | {meth} | " + " | ".join(
                        f"{r[k]['mean']:.4f} ± {r[k]['std']:.4f}" for k in ("contact_step_coverage", "min_step_coverage", "traj_coverage",
                                                                             "mean_width", "accept_rate_safe", "false_accept_rate_unsafe")) + " |")
    L.append("")
    tab([f"mid|{k}" for k in ("C2m-C0s", "C3m-C0s", "C2m-C0", "C3m-C0", "C2m-C1", "C3m-C1", "C3m-C3")], "R4 closed loop: midsem agents")
    if S.get("S3_tuning"):
        b = S["S3_tuning"]["best"]
        L.extend([f"## S3: scripted controller (gains k_f = {b['k_f']}, k_t = {b['k_t']}; tuning return {b['mean_return']:.2f} on reset "
                  "seeds 2000-2019)", ""])
        L.extend(["Tuning grid (mean return / mean cost on seeds 2000-2019):", "", "| k_f | k_t | return | cost |", "|---|---|---|---|"]
                 + [f"| {r['k_f']} | {r['k_t']} | {r['mean_return']:.3f} | {r['mean_cost']:.1f} |" for r in S["S3_tuning"]["grid"]] + [""])
    tab([f"ctl|{k}" for k in ("C1-C0s", "C2m-C0s", "C3-C0s", "C4-C0s", "C1-C0", "C2m-C0", "C3-C0", "C4-C0", "C0s-C0", "C1-C4", "C1-C3", "C2m-C1")],
        "S3: scripted controller")
    arms("ctl", [(c, "random") for c in ("C0", "C0s", "C1", "C2m", "C3", "C4")] + [(c, "cem") for c in ("C1", "C3", "C2m")],
         "S3/S4 conditions, scripted controller")
    if S.get("S4_timing"):
        T = S["S4_timing"]
        L.extend([f"## S4: CEM fallback ({T['decision_iters']} iterations; timing {1000 * T['mean_cem_sec_per_fallback']:.1f} ms per fallback "
                  f"step over {T['n_fallback_steps']} steps, threshold 150 ms)", ""])
    tab([f"{g}|{c}+cem-{b}" for g in ("mid", "ctl") for c in ("C1", "C3", "C2m") for b in (c, "C0s")], "S4: CEM vs random fallback")
    L.extend(["## Pre-registered verdicts", "", "```", json.dumps(V, indent=1), "```", ""])
    return "\n".join(L)


def decide_c2m_cem(q):
    r = compare("mid", "C2m", "C1", q)
    print("yes" if r and "pooled" in r and r["pooled"]["mean_diff"] <= 0 else "no")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--decide_c2m_cem", action="store_true")
    args = ap.parse_args()
    q = "_quick" if args.quick else ""
    if args.decide_c2m_cem:
        return decide_c2m_cem(q)
    S = build(q)
    S.pop("_", None)
    spreads = S["S2_noise"].get("_spreads")
    macros(S)
    tdir = os.path.join(REPO, "paper", "tables") if not q else os.path.join(F2, "quick_tables")
    tables(S, tdir)
    figures(S, q)
    S["S2_noise"].pop("_spreads", None)
    if spreads is not None:
        S["S2_noise"]["n_spreads"] = len(spreads)
    fc.save_json(os.path.join(F2, f"summary_followup2{q}.json"), S)
    body = ("% AUTO-GENERATED by scripts/summarize_followup2.py from results/final/followup2/ -- do not edit\n" +
            "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n")
    if not q:
        for d in ("paper", "slides"):
            open(os.path.join(REPO, d, "numbers_followup2.tex"), "w", encoding="utf-8", newline="\n").write(body)
    else:
        open(os.path.join(F2, "numbers_followup2_quick.tex"), "w", encoding="utf-8", newline="\n").write(body)
    text = md(S, q)
    open(os.path.join(F2, f"RESULTS_followup2{q}.md"), "w", encoding="utf-8", newline="\n").write(text)
    if not q:   # append / refresh the round-2 section of results/RESULTS.md; everything before the marker is untouched
        p = os.path.join(REPO, "results", "RESULTS.md")
        old = open(p, encoding="utf-8").read()
        mark = "\n\n<!-- ROUND 2 (generated by scripts/summarize_followup2.py) -->\n"
        head = old.split(mark)[0]
        open(p, "w", encoding="utf-8", newline="\n").write(head + mark + text.replace("# Results: follow-up round 2", "# Follow-up round 2", 1))
    print(f"summary: {len(S['comparisons'])} comparisons, {len(M)} macros -> {os.path.join(F2, f'summary_followup2{q}.json')}")
    print(json.dumps(S["verdicts"], indent=1))


if __name__ == "__main__":
    main()
