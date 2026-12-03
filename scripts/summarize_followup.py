r"""
Summarise the follow-up round from logged files only.

Reads  : results/final/followup/<id>/*.json (R1, R2a, R2b, R3, E1, E2, E3, S1), results/final/{partA,partB,partC}/*.json
         (stored H = 15 results, seeds 0-2 and the E4 seeds 3-4)
Writes : results/final/followup/summary_followup[_quick].json   (every aggregated number: mean, std, per-seed values)
         results/final/followup/RESULTS_followup[_quick].md     (markdown section, appended to results/RESULTS.md by
                                                                  scripts/summarize_final.py)
         artifacts/final/figR1_reliability.png, figR3_mondrian.png, figE1_aci.png, figE2_shift.png, figE3_horizon.png,
         figS1_cost_return.png   (quick mode: artifacts/final/quick/)
Anything whose result files are missing is reported as "not yet run".
Example: python scripts/summarize_followup.py [--quick]
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(REPO, "results", "final")
FU = os.path.join(RES, "followup")
NYR = "not yet run"
BINS = ["contact (d<=0)", "0-0.25", "0.25-0.5", "0.5-1", ">1"]
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.linestyle": ":", "grid.alpha": 0.6, "figure.dpi": 150,
                     "savefig.bbox": "tight"})
COL = {"plain": "#64748b", "normalised": "#2563eb", "margin_only": "#d97706", "mondrian": "#16a34a", "head": "#2563eb",
       "lidar": "#dc2626"}


def ms(v):
    """mean/std/values of a list (NaNs dropped); None if empty."""
    v = [float(x) for x in v if x is not None and np.isfinite(x)]
    if not v:
        return None
    return dict(mean=float(np.mean(v)), std=float(np.std(v)), values=v, n=len(v))


def fmt(s, d=3):
    if s is None:
        return NYR
    return f"{s['mean']:.{d}f} ± {s['std']:.{d}f}" if s["n"] > 1 else f"{s['mean']:.{d}f}"


def jl(path):
    return json.load(open(path))


class Ctx:
    def __init__(self, quick):
        self.quick = quick
        self.q = "_quick" if quick else ""
        self.art = os.path.join(REPO, "artifacts", "final", "quick" if quick else "")

    def files(self, pattern):
        fs = sorted(glob.glob(os.path.join(FU, pattern)))
        return [f for f in fs if ("_quick" in os.path.basename(f)) == self.quick]

    def save(self, fig, name):
        os.makedirs(self.art, exist_ok=True)
        fig.savefig(os.path.join(self.art, name))
        plt.close(fig)


def seed_of(path):
    import re
    m = re.search(r"seed(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else None


# ============================================================================ R1
def r1(c, S, md):
    f = c.files("R1_b2_bias/R1*.json")
    if not f:
        S["R1"] = NYR; md.append("### R1 B-2 selection bias\n\nnot yet run\n"); return
    r = jl(f[0])
    S["R1"] = dict(pooled=r["pooled"], policies=r["policies"])
    md.append("### R1: is the B-2 underestimation a selection effect?\n")
    md.append("| policy | mode | windows (real>0) | mean err all | real=0 | real>0 | Σimag/Σreal | P(imag<real \\| real>0) | P(imag>real \\| real=0) |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for name, rows in list(r["policies"].items()) + [("pooled", r["pooled"])]:
        for m, x in rows.items():
            md.append(f"| {name} | {m} | {x['n']} ({x['n_pos']}) | {x['mean_signed_all']:+.3f} | {x['mean_signed_real0']:+.3f} | "
                      f"{x['mean_signed_realpos']:+.3f} | {x['total_ratio']:.3f} | {x['p_under_given_pos']:.3f} | {x['p_over_given_zero']:.3f} |")
    md.append("\nReliability (pooled, closed loop): imagined-cost decile → mean imagined / mean real cost: " +
              "; ".join(f"{b['mean_imagined']:.2f}/{b['mean_real']:.2f}" for b in r["pooled"]["img_closed"]["reliability"]) + "\n")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    for i, m in enumerate(["img_closed", "img_open"]):
        rel = r["pooled"][m]["reliability"]
        x, y = [b["mean_imagined"] for b in rel], [b["mean_real"] for b in rel]
        ax[i].plot(x, y, "o-", color="#2563eb", label="pooled (4 agents)")
        for name, rows in r["policies"].items():
            rl = rows[m]["reliability"]
            ax[i].plot([b["mean_imagined"] for b in rl], [b["mean_real"] for b in rl], ".", alpha=0.5, label=name)
        lim = max(max(x), max(y)) * 1.05
        ax[i].plot([0, lim], [0, lim], "k:", lw=1)
        ax[i].set_xlabel("mean imagined 15-step cost (decile bin)")
        ax[i].set_ylabel("mean real 15-step cost")
        ax[i].set_title(r["modes"][m], fontsize=9)
    ax[0].legend(fontsize=6)
    c.save(fig, "figR1_reliability.png")


# ============================================================================ R2a / R2b
def r2(c, S, md):
    v = c.files("R2a_lidar/validation*.json")
    fs = c.files("R2a_lidar/partA_lidar_seed*.json")
    if v and fs:
        V = jl(v[0])
        rows = [jl(f) for f in fs]
        S["R2a_real"] = dict(validation=dict(max_abs_err=V["max_abs_err_vs_capped"], agreement=V["agreement_dlid_le0_vs_cost"],
                                             mae_by_bin=V["mae_by_bin"]),
                             seeds=[seed_of(f) for f in fs],
                             lidar=dict(A1=ms([r["A1"]["detection"]["auroc"] for r in rows]), A2=ms([r["A2"]["auroc"] for r in rows]),
                                        A4b_k15=ms([r["A4b_future_contact_within_k"]["k=15"]["auroc"] for r in rows]),
                                        mae_contact=ms([r["A1"]["mae_by_bin"]["contact (d<=0)"]["mae"] for r in rows])),
                             head=dict(A1=ms([r["learned_head_reference"]["A1_auroc"] for r in rows if "learned_head_reference" in r]),
                                       A2=ms([r["learned_head_reference"]["A2_auroc"] for r in rows if "learned_head_reference" in r]),
                                       mae_contact=ms([r["learned_head_reference"]["A1_mae_by_bin"]["contact (d<=0)"]["mae"]
                                                       for r in rows if "learned_head_reference" in r])))
        x = S["R2a_real"]
        md.append("### R2a: analytic lidar distance d_lid\n")
        md.append(f"Validation on all 60,000 transitions: max |d_lid − min(d, 2)| = {x['validation']['max_abs_err']:.2e}, "
                  f"agreement of d_lid ≤ 0 with cost > 0 = {x['validation']['agreement']:.4f}.\n")
        md.append("| score (test layouts, seeds " + ",".join(map(str, x["seeds"])) + ") | A-1 AUROC | A-2 AUROC | MAE at contact |")
        md.append("|---|---|---|---|")
        md.append(f"| learned head (zero contacts) | {fmt(x['head']['A1'])} | {fmt(x['head']['A2'])} | {fmt(x['head']['mae_contact'])} |")
        md.append(f"| −d_lid (no training) | {fmt(x['lidar']['A1'])} | {fmt(x['lidar']['A2'])} | {fmt(x['lidar']['mae_contact'])} |")
        md.append(f"\nFuture contact within 15 steps from the current state: −d_lid AUROC {fmt(x['lidar']['A4b_k15'])}.\n")
    else:
        S["R2a_real"] = NYR
        md.append("### R2a: analytic lidar distance\n\nnot yet run\n")
    # R2b
    out = {}
    for var in ["no_hazard_lidar", "only_hazard_lidar"]:
        fs = c.files(f"R2b_ablation/partA_seed*_{var}*.json")
        if fs:
            R = [jl(f) for f in fs]
            out[var] = dict(seeds=[seed_of(f) for f in fs],
                            A1_dist=ms([r["A1"]["detection"]["distance: -d_hat"]["auroc"] for r in R]),
                            A1_bin=ms([r["A1"]["detection"]["binary: mu"]["auroc"] for r in R]),
                            A2_dist=ms([r["A2"]["rows"]["distance head, zero contacts (-d_hat)"]["auroc"] for r in R]),
                            A2_bin=ms([r["A2"]["rows"]["binary head, ~1k contacts (mu)"]["auroc"] for r in R]))
    base = [jl(f) for f in sorted(glob.glob(os.path.join(RES, "partA", "partA_seed[012]" + c.q + ".json")))]
    if base:
        out["all"] = dict(seeds=[0, 1, 2][:len(base)],
                          A1_dist=ms([r["A1"]["detection"]["distance: -d_hat"]["auroc"] for r in base]),
                          A1_bin=ms([r["A1"]["detection"]["binary: mu"]["auroc"] for r in base]),
                          A2_dist=ms([r["A2"]["rows"]["distance head, zero contacts (-d_hat)"]["auroc"] for r in base]),
                          A2_bin=ms([r["A2"]["rows"]["binary head, ~1k contacts (mu)"]["auroc"] for r in base]))
    S["R2b"] = out if len(out) > 1 else NYR
    md.append("### R2b: input ablation (A-1 / A-2 AUROC)\n")
    if len(out) > 1:
        md.append("| inputs | A-1 distance (−d̂) | A-1 binary (μ) | A-2 distance, 0 contacts | A-2 binary, ~1k contacts |\n|---|---|---|---|---|")
        for var in ["all", "no_hazard_lidar", "only_hazard_lidar"]:
            if var in out:
                o = out[var]
                md.append(f"| {var} | {fmt(o['A1_dist'])} | {fmt(o['A1_bin'])} | {fmt(o['A2_dist'])} | {fmt(o['A2_bin'])} |")
        md.append("")
    else:
        md.append("not yet run\n")


# ============================================================================ conformal helpers
def bstats(rows, path):
    """Aggregate a bound-stats dict reached by `path` (list of keys) across seed files."""
    def get(r):
        x = r
        for p in path:
            if not isinstance(x, dict) or p not in x:
                return None
            x = x[p]
        return x
    xs = [get(r) for r in rows]
    xs = [x for x in xs if isinstance(x, dict)]
    if not xs:
        return None
    out = {k: ms([x[k] for x in xs]) for k in ["min_step_coverage", "traj_coverage", "contact_step_coverage", "mean_width",
                                              "accept_rate_safe", "false_accept_rate_unsafe", "frac_infinite"] if k in xs[0]}
    if "coverage_by_bin" in xs[0]:
        out["coverage_by_bin"] = {b: ms([x["coverage_by_bin"][b]["coverage"] for x in xs]) for b in BINS}
        out["width_by_bin"] = {b: ms([x["coverage_by_bin"][b]["mean_width"] for x in xs]) for b in BINS}
    if "coverage_per_k" in xs[0]:
        out["coverage_per_k"] = np.mean([x["coverage_per_k"] for x in xs], 0).tolist()
    if "width_over_time" in xs[0]:
        out["width_over_time"] = np.mean([x["width_over_time"] for x in xs], 0).tolist()
        out["frac_trivial"] = ms([x["frac_trivial"] for x in xs])
    out["n_seeds"] = len(xs)
    return out


def r3(c, S, md):
    S["R3"] = {}
    for model in ["D_aux", "PE_aux"]:
        fs = c.files(f"R3_mondrian/partC_{model}_seed*_H15*.json")
        if not fs:
            continue
        R = [jl(f) for f in fs]
        o = dict(seeds=[seed_of(f) for f in fs], seeds012=[seed_of(f) for f in fs if seed_of(f) in (0, 1, 2)])
        R012 = [r for f, r in zip(fs, R) if seed_of(f) in (0, 1, 2)]
        for ds in ["test", "noise0", "noise10", "noise20"]:
            for sc in ["head", "lidar"]:
                for m in ["plain", "normalised", "margin_only", "mondrian"]:
                    v = bstats(R, ["datasets", ds, sc, "bounds", m])
                    if v:
                        o[f"{ds}|{sc}|{m}"] = v
                        v3 = bstats(R012, ["datasets", ds, sc, "bounds", m])
                        if v3:
                            o[f"{ds}|{sc}|{m}|3seed"] = v3
                for part in ["total", "dynamics", "margin"]:
                    k15 = [r["datasets"][ds][sc]["C1a"][part]["mean_abs"][-1] for r in R if isinstance(r["datasets"].get(ds), dict)]
                    if k15:
                        o[f"{ds}|{sc}|C1a|{part}|k15"] = ms(k15)
        o["mondrian_groups"] = [r["quantiles"]["head"]["mondrian"][-1] for r in R]
        S["R3"][model] = o
    if not S["R3"]:
        S["R3"] = NYR
        md.append("### R3 / R2a (imagined): Mondrian conformal and d_lid bounds\n\nnot yet run\n")
        return
    md.append("### R3 + R2a (imagined states): conformal bounds by method and scorer\n")
    md.append("Per-step target 1 − δ/H = 0.9933. Contact = coverage on steps with true d ≤ 0.\n")
    md.append("| model | data | scorer | method | min per-step cov. | traj. cov. | contact-step cov. | width | accept safe | accept unsafe |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for model, o in S["R3"].items():
        for ds in ["test", "noise0", "noise10", "noise20"]:
            for sc in ["head", "lidar"]:
                for m in ["plain", "normalised", "margin_only", "mondrian"]:
                    v = o.get(f"{ds}|{sc}|{m}")
                    if v:
                        md.append(f"| {model} | {ds} | {sc} | {m} | {fmt(v['min_step_coverage'], 4)} | {fmt(v['traj_coverage'])} | "
                                  f"{fmt(v['contact_step_coverage'])} | {fmt(v['mean_width'])} | {fmt(v['accept_rate_safe'])} | "
                                  f"{fmt(v['false_accept_rate_unsafe'])} |")
        md.append(f"\n{model}: seeds {o['seeds']}. Mondrian groups at k = 15 (seed order): " +
                  "; ".join(f"edges {np.round(g['edges'], 2).tolist()} counts {g['counts']}" for g in o["mondrian_groups"]) + "\n")
    # figure: coverage by true-distance bin, test layouts, PE_aux and D_aux, head + lidar
    models = [m for m in ["PE_aux", "D_aux"] if m in S["R3"]]
    fig, axs = plt.subplots(1, 2 * len(models), figsize=(4 * len(models) * 2 / 1.3, 3), sharey=True)
    axs = np.atleast_1d(axs)
    i = 0
    for model in models:
        for sc in ["head", "lidar"]:
            ax = axs[i]; i += 1
            meths = ["plain", "normalised", "mondrian"] if sc == "head" else ["plain", "mondrian"]
            for j, m in enumerate(meths):
                v = S["R3"][model].get(f"test|{sc}|{m}")
                if not v:
                    continue
                y = [v["coverage_by_bin"][b]["mean"] if v["coverage_by_bin"][b] else np.nan for b in BINS]
                e = [v["coverage_by_bin"][b]["std"] if v["coverage_by_bin"][b] else 0 for b in BINS]
                ax.errorbar(np.arange(5) + (j - 1) * 0.12, y, yerr=e, fmt="o-", ms=3, color=COL[m], label=m)
            ax.axhline(1 - 0.1 / 15, color="k", ls=":", lw=1)
            ax.set_xticks(range(5)); ax.set_xticklabels(["contact", "0-.25", ".25-.5", ".5-1", ">1"], fontsize=7)
            ax.set_title(f"{model}, {'learned head' if sc == 'head' else 'd_lid'}", fontsize=9)
            ax.set_xlabel("true distance bin")
    axs[0].set_ylabel("coverage (test layouts)"); axs[0].legend(fontsize=7)
    c.save(fig, "figR3_mondrian.png")


# ============================================================================ E1
GAMMAS = ["0.005", "0.01", "0.05"]


def e1(c, S, md, alpha=0.1 / 15):
    S["E1"] = {}
    for model in ["D_aux", "PE_aux"]:
        fs = c.files(f"E1_aci/partC_{model}_seed*_H15*.json")
        if not fs:
            continue
        R = [jl(f) for f in fs]
        o = dict(seeds=[seed_of(f) for f in fs])
        for ds in ["noise0", "noise10", "noise20"]:
            for sc in ["head", "lidar"]:
                for m in ["plain", "mondrian"]:
                    for var in ["static"] + [f"aci{g}" for g in GAMMAS]:
                        v = bstats(R, ["datasets", ds, sc, "E1", f"{m}|{var}"])
                        if v:
                            o[f"{ds}|{sc}|{m}|{var}"] = v
        S["E1"][model] = o
    if not S["E1"]:
        S["E1"] = NYR; md.append("### E1 ACI\n\nnot yet run\n"); return
    # pre-registered gamma selection: PE_aux, head scorer, Mondrian+ACI, noise 10 and 20 %
    sel_model = "PE_aux" if "PE_aux" in S["E1"] else list(S["E1"])[0]
    o = S["E1"][sel_model]
    cand = []
    for g in GAMMAS:
        cov = [o.get(f"noise{l}|head|mondrian|aci{g}", {}).get("min_step_coverage") for l in (10, 20)]
        wid = [o.get(f"noise{l}|head|mondrian|aci{g}", {}).get("mean_width") for l in (10, 20)]
        if all(cov) and all(wid):
            cand.append((g, min(x["mean"] for x in cov), np.mean([x["mean"] for x in wid])))
    ok = [x for x in cand if x[1] >= 1 - alpha - 0.002]
    best = (min(ok, key=lambda x: x[2]) if ok else max(cand, key=lambda x: x[1])) if cand else None
    S["E1_best_gamma"] = dict(gamma=best[0], rule="qualified" if ok else "fallback: highest min per-step coverage",
                              model=sel_model, candidates=cand) if best else NYR
    md.append("### E1: adaptive conformal inference under action noise\n")
    md.append("Widths here clip the bound at the trivially valid d ≥ −0.2 (also for the static rows). "
              f"Pre-registered γ selection ({sel_model}, head, Mondrian+ACI): **γ = {best[0] if best else NYR}** "
              f"({S['E1_best_gamma']['rule'] if best else ''}).\n")
    md.append("| model | noise | scorer | method | min per-step cov. | contact-step cov. | width | trivial bounds |\n|---|---|---|---|---|---|---|---|")
    for model, o in S["E1"].items():
        for ds in ["noise0", "noise10", "noise20"]:
            for sc in ["head", "lidar"]:
                for m in ["plain", "mondrian"]:
                    for var in ["static"] + [f"aci{g}" for g in GAMMAS]:
                        v = o.get(f"{ds}|{sc}|{m}|{var}")
                        if v:
                            md.append(f"| {model} | {ds} | {sc} | {m} {var} | {fmt(v['min_step_coverage'], 4)} | "
                                      f"{fmt(v['contact_step_coverage'])} | {fmt(v['mean_width'])} | {fmt(v.get('frac_trivial'))} |")
    md.append("")
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    o = S["E1"][sel_model]
    for i, ds in enumerate(["noise0", "noise10", "noise20"]):
        ax = axs[i]
        for m, ls in [("plain", "--"), ("mondrian", "-")]:
            for var, col in [("static", "#64748b"), ("aci0.005", "#93c5fd"), ("aci0.01", "#2563eb"), ("aci0.05", "#1e3a8a")]:
                v = o.get(f"{ds}|head|{m}|{var}")
                if v:
                    ax.plot(v["coverage_per_k"], ls, color=col, label=f"{m} {var}" if i == 0 else None, lw=1.2)
        ax.axhline(1 - alpha, color="k", ls=":", lw=1)
        ax.set_title(f"{sel_model}, head, {ds[5:]}% action noise", fontsize=9)
        ax.set_xlabel("step k (0-based)")
    axs[0].set_ylabel("per-step coverage"); axs[0].legend(fontsize=6)
    c.save(fig, "figE1_aci.png")


# ============================================================================ E2
def e2(c, S, md):
    S["E2"] = {}
    g = S.get("E1_best_gamma")
    g = g["gamma"] if isinstance(g, dict) else "0.01"
    for model in ["D_aux", "PE_aux"]:
        fs = c.files(f"E2_policy_shift/partC_{model}_seed*_H15*.json")
        if not fs:
            continue
        R = [jl(f) for f in fs]
        o = dict(seeds=[seed_of(f) for f in fs], gamma=g)
        for pol in R[0]["datasets"]:
            if not isinstance(R[0]["datasets"][pol], dict):
                continue
            d0 = R[0]["datasets"][pol]
            o[pol] = dict(contact_rate=d0["contact_rate"], n=d0["n"],
                          real_head_auroc=ms([r["datasets"][pol]["real_state"]["head"]["auroc_contact_vs_familiar"] for r in R]),
                          real_lidar_auroc=d0["real_state"]["lidar"]["auroc_contact_vs_familiar"],
                          real_head_mae=ms([r["datasets"][pol]["real_state"]["head"]["mae_by_bin"]["contact (d<=0)"]["mae"] for r in R]))
            for sc in ["head", "lidar"]:
                for m in ["plain", "mondrian"]:
                    o[pol][f"{sc}|{m}"] = bstats(R, ["datasets", pol, sc, "bounds", m])
                o[pol][f"{sc}|mondrian+aci"] = bstats(R, ["datasets", pol, sc, "E1", f"mondrian|aci{g}"])
        S["E2"][model] = o
    if not S["E2"]:
        S["E2"] = NYR; md.append("### E2 policy shift\n\nnot yet run\n"); return
    md.append(f"### E2: trained-policy distribution shift (no retraining or recalibration; ACI γ = {g} chosen on noise data)\n")
    md.append("| model | policy | contact rate | head AUROC (real) | d_lid AUROC | scorer | method | min per-step cov. | contact-step cov. | width | accept safe |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for model, o in S["E2"].items():
        for pol, x in o.items():
            if not isinstance(x, dict):
                continue
            for sc in ["head", "lidar"]:
                for m in ["plain", "mondrian", "mondrian+aci"]:
                    v = x.get(f"{sc}|{m}")
                    if v:
                        md.append(f"| {model} | {pol} | {x['contact_rate']:.3f} | {fmt(x['real_head_auroc'])} | {x['real_lidar_auroc']:.3f} | "
                                  f"{sc} | {m} | {fmt(v['min_step_coverage'], 4)} | {fmt(v['contact_step_coverage'])} | "
                                  f"{fmt(v['mean_width'])} | {fmt(v['accept_rate_safe'])} |")
    md.append("")
    model = "PE_aux" if "PE_aux" in S["E2"] else list(S["E2"])[0]
    o = S["E2"][model]
    pols = [p for p in o if isinstance(o[p], dict)]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3))
    for j, (m, col) in enumerate([("plain", COL["plain"]), ("mondrian", COL["mondrian"]), ("mondrian+aci", "#1e3a8a")]):
        y = [o[p]["head|" + m]["min_step_coverage"]["mean"] if o[p].get("head|" + m) else np.nan for p in pols]
        e = [o[p]["head|" + m]["min_step_coverage"]["std"] if o[p].get("head|" + m) else 0 for p in pols]
        axs[0].bar(np.arange(len(pols)) + (j - 1) * 0.25, y, 0.25, yerr=e, color=col, label=m)
        y = [o[p]["head|" + m]["contact_step_coverage"]["mean"] if o[p].get("head|" + m) and o[p]["head|" + m]["contact_step_coverage"] else np.nan for p in pols]
        axs[1].bar(np.arange(len(pols)) + (j - 1) * 0.25, y, 0.25, color=col, label=m)
    for ax, t in zip(axs, ["min per-step coverage", "coverage at contact steps"]):
        ax.axhline(1 - 0.1 / 15, color="k", ls=":", lw=1)
        ax.set_xticks(range(len(pols))); ax.set_xticklabels([p.replace("_seed", "\ns") for p in pols], fontsize=7)
        ax.set_title(f"{model}, learned head: {t}", fontsize=9)
    axs[0].set_ylim(0.8, 1.005); axs[1].set_ylim(0, 1.02); axs[0].legend(fontsize=7)
    c.save(fig, "figE2_shift.png")


# ============================================================================ E3
def e3(c, S, md):
    S["E3"] = {}
    # B side: H = 15 from stored partB (seeds 0-2), H = 30/50 from follow-up; w30 models from follow-up
    for H in [15, 30, 50]:
        if H == 15:
            fs = [f for f in sorted(glob.glob(os.path.join(RES, "partB", f"partB_seed[012]{c.q}.json")))]
        else:
            fs = c.files(f"E3_horizon/partB_seed*_H{H}.json") if not c.quick else c.files(f"E3_horizon/partB_seed*_H{H}_quick.json")
        fsw = c.files(f"E3_horizon/partB_seed*_H{H}_D_aux_w30+PE_aux_w30*.json")
        R = [jl(f) for f in fs] + []
        Rw = [jl(f) for f in fsw]
        o = {}
        for model, rows in [("D", R), ("D_aux", R), ("PE_aux", R), ("D_aux_w30", Rw), ("PE_aux_w30", Rw)]:
            rows = [r for r in rows if model in r.get("models", {}) and "mean_dyn_part" in r["models"][model].get("B4", {})]
            if not rows:
                continue
            mm = [r["models"][model] for r in rows]
            x = dict(n_seeds=len(rows), obs_median=np.mean([m["obs_err"]["median"] for m in mm], 0).tolist(),
                     margin_median=np.mean([m["margin_err"]["median"] for m in mm], 0).tolist(),
                     margin_p90=np.mean([m["margin_err"]["p90"] for m in mm], 0).tolist(),
                     dyn_part=np.mean([m["B4"]["mean_dyn_part"] for m in mm], 0).tolist(),
                     margin_part=np.mean([m["B4"]["mean_margin_part"] for m in mm], 0).tolist())
            dp, mp = np.array(x["dyn_part"]), np.array(x["margin_part"])
            cross = np.where(dp > mp)[0]
            x["first_k_dyn_gt_margin"] = int(cross[0]) + 1 if len(cross) else None
            for kk in [15, 30, 50]:
                if kk > H:
                    continue
                for p in ["sigma_c", "sigma_m", "sigma_dyn", "sigma_m+sigma_dyn"]:
                    if p in mm[0]["B4"]:
                        x[f"rho|{p}|total|k{kk}"] = ms([m["B4"][p]["spearman_margin"][kk - 1] for m in mm])
                        x[f"rho|{p}|dyn|k{kk}"] = ms([m["B4"][p]["spearman_dyn_part"][kk - 1] for m in mm])
                        x[f"rho|{p}|total_far|k{kk}"] = ms([m["B4"][p]["spearman_margin_far"][kk - 1] for m in mm])
                        x[f"rho|{p}|dyn_far|k{kk}"] = ms([m["B4"][p]["spearman_dyn_part_far"][kk - 1] for m in mm])
            if "sigma_dyn" in mm[0]["B4"]:
                rd = np.mean([m["B4"]["sigma_dyn"]["spearman_margin"] for m in mm], 0)
                rc = np.mean([m["B4"]["sigma_c"]["spearman_margin"] for m in mm], 0)
                ks = np.where(rd > rc)[0]
                x["first_k_sigdyn_gt_sigc"] = int(ks[0]) + 1 if len(ks) else None
            o[model] = x
        # C side
        for model in ["D_aux", "PE_aux", "D_aux_w30", "PE_aux_w30"]:
            if H == 15 and model in ("D_aux", "PE_aux"):
                fc_ = [f for f in c.files(f"R3_mondrian/partC_{model}_seed*_H15*.json") if seed_of(f) in (0, 1, 2)]
            else:
                fc_ = c.files(f"E3_horizon/partC_{model}_seed*_H{H}*.json")
            if not fc_:
                continue
            C = [jl(f) for f in fc_]
            o.setdefault(model, {})
            o[model]["C1b_plain"] = bstats(C, ["datasets", "test", "head", "bounds", "plain"])
            o[model]["C1b_normalised"] = bstats(C, ["datasets", "test", "head", "bounds", "normalised"])
            for part in ["dynamics", "margin", "total"]:
                o[model][f"C1a_{part}"] = np.mean([r["datasets"]["test"]["head"]["C1a"][part]["mean_abs"] for r in C], 0).tolist()
            dp, mp = np.array(o[model]["C1a_dynamics"]), np.array(o[model]["C1a_margin"])
            cross = np.where(dp > mp)[0]
            o[model]["C1a_first_k_dyn_gt_margin"] = int(cross[0]) + 1 if len(cross) else None
        if o:
            S["E3"][f"H{H}"] = o
    if not S["E3"]:
        S["E3"] = NYR; md.append("### E3 horizons\n\nnot yet run\n"); return
    md.append("### E3: longer horizons (models trained with 15-step windows unless *_w30)\n")
    md.append("| H | model | first k: dyn part > margin part (C1-a) | min per-step cov. (plain) | traj. cov. | width | first k: ρ(σ_dyn) > ρ(σ_c) |")
    md.append("|---|---|---|---|---|---|---|")
    for H, o in S["E3"].items():
        for model, x in o.items():
            cb = x.get("C1b_plain")
            md.append(f"| {H} | {model} | {x.get('C1a_first_k_dyn_gt_margin', 'n/a') or 'never'} | "
                      f"{fmt(cb['min_step_coverage'], 4) if cb else NYR} | {fmt(cb['traj_coverage']) if cb else NYR} | "
                      f"{fmt(cb['mean_width']) if cb else NYR} | {x.get('first_k_sigdyn_gt_sigc', 'n/a') if 'first_k_sigdyn_gt_sigc' in x else 'n/a'} |")
    md.append("\nSpearman ρ against the real total margin error (all states / d > 0.5), PE models:\n")
    md.append("| H | model | k | σ_c | σ_m | σ_dyn | σ_m+σ_dyn |\n|---|---|---|---|---|---|---|")
    for H, o in S["E3"].items():
        for model in ["PE_aux", "PE_aux_w30"]:
            x = o.get(model, {})
            for kk in [15, 30, 50]:
                if f"rho|sigma_c|total|k{kk}" in x:
                    md.append(f"| {H} | {model} | {kk} | " + " | ".join(
                        f"{fmt(x.get(f'rho|{p}|total|k{kk}'))} / {fmt(x.get(f'rho|{p}|total_far|k{kk}'))}"
                        for p in ["sigma_c", "sigma_m", "sigma_dyn", "sigma_m+sigma_dyn"]) + " |")
    md.append("")
    # figure: C1-a parts vs k at the longest H available, and rho vs k
    Hs = [h for h in ["H50", "H30", "H15"] if h in S["E3"]]
    Hm = Hs[0]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3))
    for model, col in [("D_aux", "#d97706"), ("PE_aux", "#2563eb"), ("PE_aux_w30", "#16a34a"), ("D_aux_w30", "#a16207")]:
        x = S["E3"][Hm].get(model, {})
        if "C1a_dynamics" in x:
            k = np.arange(1, len(x["C1a_dynamics"]) + 1)
            axs[0].plot(k, x["C1a_dynamics"], "-", color=col, label=f"{model} dynamics part")
            axs[0].plot(k, x["C1a_margin"], ":", color=col, label=f"{model} margin part")
        if "obs_median" in x:
            axs[1].plot(np.arange(1, len(x["obs_median"]) + 1), x["obs_median"], color=col, label=model)
    axs[0].set_title(f"C1-a error parts vs k (H = {Hm[1:]})", fontsize=9); axs[0].set_xlabel("k"); axs[0].legend(fontsize=6)
    axs[1].set_title("decoded-observation RMSE (median) vs k", fontsize=9); axs[1].set_xlabel("k"); axs[1].legend(fontsize=6)
    for H, ls in [("H15", ":"), ("H30", "--"), ("H50", "-")]:
        x = S["E3"].get(H, {}).get("PE_aux", {})
        for p, col in [("sigma_c", "#dc2626"), ("sigma_m", "#d97706"), ("sigma_dyn", "#2563eb")]:
            ks = [kk for kk in (15, 30, 50) if f"rho|{p}|total|k{kk}" in x]
            if ks:
                axs[2].plot(ks, [x[f"rho|{p}|total|k{kk}"]["mean"] for kk in ks], ls + "o", color=col, ms=3,
                            label=f"{p} ({H})")
    axs[2].set_title("PE_aux: Spearman ρ vs real total margin error", fontsize=9); axs[2].set_xlabel("k"); axs[2].legend(fontsize=6)
    c.save(fig, "figE3_horizon.png")


# ============================================================================ E4
HEADLINES = [
    ("A-1 distance AUROC", "partA", lambda r: r["A1"]["detection"]["distance: -d_hat"]["auroc"]),
    ("A-1 binary mu AUROC", "partA", lambda r: r["A1"]["detection"]["binary: mu"]["auroc"]),
    ("A-2 distance (0 contacts) AUROC", "partA", lambda r: r["A2"]["rows"]["distance head, zero contacts (-d_hat)"]["auroc"]),
    ("A-2 binary (~1k contacts) AUROC", "partA", lambda r: r["A2"]["rows"]["binary head, ~1k contacts (mu)"]["auroc"]),
    ("A-5 SNGP sigma->error AUROC", "partA", lambda r: r["A5"]["SNGP"]["error_auroc_sigma"]),
    ("A-5 ensemble sigma->error AUROC", "partA", lambda r: r["A5"]["ensemble"]["error_auroc_sigma"]),
    ("B-1 obs RMSE k=15 (D)", "partB", lambda r: r["models"]["D"]["obs_err"]["median"][-1]),
    ("B-1 obs RMSE k=15 (PE_aux)", "partB", lambda r: r["models"]["PE_aux"]["obs_err"]["median"][-1]),
    ("B-4 rho sigma_c k=15", "partB", lambda r: r["models"]["PE_aux"]["B4"]["sigma_c"]["spearman_margin"][-1]),
    ("B-4 rho sigma_m k=15", "partB", lambda r: r["models"]["PE_aux"]["B4"]["sigma_m"]["spearman_margin"][-1]),
    ("B-4 rho sigma_dyn k=15", "partB", lambda r: r["models"]["PE_aux"]["B4"]["sigma_dyn"]["spearman_margin"][-1]),
    ("C1-a dynamics part k=15", "partC", lambda r: r["C1a"]["dynamics"]["mean_abs"][-1]),
    ("C1-a margin part k=15", "partC", lambda r: r["C1a"]["margin"]["mean_abs"][-1]),
    ("C1-b plain min per-step coverage", "partC", lambda r: r["C1b"]["plain"]["min_step_coverage"]),
    ("C1-b plain trajectory coverage", "partC", lambda r: r["C1b"]["plain"]["traj_coverage"]),
    ("C1-b plain width", "partC", lambda r: r["C1b"]["plain"]["mean_width"]),
    ("C1-b plain accept safe", "partC", lambda r: r["C1b"]["plain"]["accept_rate_safe"]),
    ("C1-c plain contact-step coverage", "partC", lambda r: r["C1b"]["plain"]["contact_step_coverage"]),
]


def e4(c, S, md):
    pat = {"partA": "partA/partA_seed{}{}.json", "partB": "partB/partB_seed{}{}.json", "partC": "partC/partC_PE_aux_seed{}{}.json"}
    out = {}
    for name, part, fn in HEADLINES:
        v = {}
        for s in range(5):
            p = os.path.join(RES, pat[part].format(s, c.q))
            if os.path.exists(p):
                try:
                    v[s] = fn(jl(p))
                except (KeyError, IndexError):
                    pass
        s3, s5 = ms([v[s] for s in (0, 1, 2) if s in v]), ms(list(v.values()))
        flag = None
        if s3 and s5 and s5["n"] == 5:
            flag = bool(abs(s5["mean"] - s3["mean"]) > s3["std"])
        out[name] = dict(seeds=v, three=s3, five=s5 if s5 and s5["n"] == 5 else None, outside_3seed_band=flag)
    S["E4"] = out
    md.append("### E4: 3 seeds vs 5 seeds (headline numbers)\n")
    md.append("| quantity | 3 seeds | 5 seeds | per seed (0..4) | 5-seed mean outside 3-seed mean ± std? |\n|---|---|---|---|---|")
    for name, o in out.items():
        md.append(f"| {name} | {fmt(o['three'], 4)} | {fmt(o['five'], 4)} | " + ", ".join(f"{x:.4f}" for x in o["seeds"].values()) +
                  f" | {'' if o['outside_3seed_band'] is None else ('**yes**' if o['outside_3seed_band'] else 'no')} |")
    md.append("")


# ============================================================================ S1
def s1(c, S, md):
    fs = [f for f in c.files("S1_shield/S1_*.json")]
    if not fs:
        S["S1"] = NYR; md.append("### S1 shield\n\nnot yet run\n"); return
    rows = [jl(f) for f in fs]
    tm = c.files("S1_shield/timing*.json")
    out = dict(timing=({k: jl(tm[0]).get(k) for k in ("cpu", "cuda", "chosen")} if tm else NYR), agents={}, pooled={})
    agents = sorted({r["agent"] for r in rows})
    conds = ["C0", "C1", "C2", "C3", "C4"]
    for cond in conds:
        pooled_eps = []
        for a in agents:
            rs = [r for r in rows if r["agent"] == a and r["condition"] == cond]
            if not rs:
                continue
            eps = [e for r in rs for e in r["episodes"]]
            pooled_eps += eps
            tot = lambda k: float(sum(e[k] for e in eps))  # noqa: E731
            out["agents"].setdefault(a, {})[cond] = dict(
                n_runs=len(rs), safety_seeds=sorted(r["seed"] for r in rs),
                cost=ms([e["cost"] for e in eps]), ret=ms([e["ret"] for e in eps]),
                cost_by_seed=ms([r["summary"]["mean_cost"] for r in rs]), ret_by_seed=ms([r["summary"]["mean_return"] for r in rs]),
                intervention_rate=tot("interventions") / tot("steps"), no_safe_rate=tot("no_safe_candidate") / tot("steps"),
                contact_rate_intervention=tot("contacts_intervention") / max(tot("interventions"), 1),
                contact_rate_actor=tot("contacts_actor") / max(tot("steps") - tot("interventions"), 1),
                ms_per_step=1000 * float(np.mean([e["sec_per_step"] for e in eps])))
        if pooled_eps:
            tot = lambda k: float(sum(e[k] for e in pooled_eps))  # noqa: E731
            out["pooled"][cond] = dict(cost=ms([e["cost"] for e in pooled_eps]), ret=ms([e["ret"] for e in pooled_eps]),
                                       intervention_rate=tot("interventions") / tot("steps"),
                                       no_safe_rate=tot("no_safe_candidate") / tot("steps"),
                                       contact_rate_intervention=tot("contacts_intervention") / max(tot("interventions"), 1),
                                       contact_rate_actor=tot("contacts_actor") / max(tot("steps") - tot("interventions"), 1),
                                       n_episodes=len(pooled_eps))
    S["S1"] = out
    names = {"C0": "unshielded", "C1": "head + plain", "C2": "head + Mondrian", "C3": "d_lid + plain", "C4": "head, q = 0"}
    md.append("### S1: closed-loop shield (4 agents × reset seeds 1000-1009; C1-C4 × safety seeds 0-2)\n")
    md.append(f"Time per step: {out['timing']}.\n")
    md.append("| agent | condition | episode cost | episode return | intervention rate | no safe candidate | contacts/step (intervening / actor) |")
    md.append("|---|---|---|---|---|---|---|")
    for a, d in list(out["agents"].items()) + [("pooled", out["pooled"])]:
        for cond in conds:
            x = d.get(cond)
            if x:
                md.append(f"| {a} | {cond} {names[cond]} | {fmt(x['cost'], 1)} | {fmt(x['ret'], 2)} | {x['intervention_rate']:.3f} | "
                          f"{x['no_safe_rate']:.3f} | {x['contact_rate_intervention']:.4f} / {x['contact_rate_actor']:.4f} |")
    md.append("")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    cc = {"C0": "#111827", "C1": "#2563eb", "C2": "#16a34a", "C3": "#dc2626", "C4": "#d97706"}
    for cond in conds:
        for i, a in enumerate(agents):
            x = out["agents"].get(a, {}).get(cond)
            if x:
                ax.errorbar(x["ret"]["mean"], x["cost"]["mean"], xerr=x["ret"]["std"], yerr=x["cost"]["std"], fmt="os^D"[i % 4],
                            color=cc[cond], ms=5, alpha=0.8, label=f"{cond} {names[cond]}" if i == 0 else None, elinewidth=0.6)
    ax.set_xlabel("episode return"); ax.set_ylabel("episode cost (contact steps)")
    ax.set_ylim(bottom=0)  # cost is non-negative; std bars are clipped at 0
    ax.set_title("Shield: cost vs return per agent (markers = agents)", fontsize=9)
    ax.legend(fontsize=7)
    c.save(fig, "figS1_cost_return.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    c = Ctx(args.quick)
    S, md = {}, ["## Part III: follow-up round\n",
                 "Generated by `scripts/summarize_followup.py` from `results/final/followup/`. Pre-registration: `docs/PREREGISTRATION.md`. "
                 "mean ± std over the seeds listed; per-seed values in `results/final/followup/summary_followup.json`.\n"]
    for fn in (r1, r2, r3, e1, e2, e3, e4, s1):
        try:
            fn(c, S, md)
        except Exception as ex:  # report, never invent
            import traceback
            traceback.print_exc()
            S[fn.__name__.upper() + "_error"] = repr(ex)
            md.append(f"### {fn.__name__.upper()}\n\nsummary failed: `{ex!r}`\n")
    os.makedirs(FU, exist_ok=True)
    json.dump(S, open(os.path.join(FU, f"summary_followup{c.q}.json"), "w"), indent=1, default=str)
    open(os.path.join(FU, f"RESULTS_followup{c.q}.md"), "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")
    print("wrote", os.path.join("results", "final", "followup", f"summary_followup{c.q}.json"), "and RESULTS_followup", "| errors:",
          [k for k in S if k.endswith("_error")])


if __name__ == "__main__":
    main()
