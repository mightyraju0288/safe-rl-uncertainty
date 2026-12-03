r"""
Generate every number, table and figure used by the paper (paper/) and the slides (slides/) from the
logged result files only, so the write-up cannot contain a number that was not produced by a run.

Inputs : results/final/{partA,partB,partC}/*.json (3 seeds), results/exp2_uncertainty_A.json (midsem 2A),
         artifacts/final/*.png (made by plot_final.py from the same files)
Outputs: paper/numbers.tex, slides/numbers.tex  (\newcommand macros, e.g. \nAoneDist -> 0.931 \pm 0.010)
         paper/tables/*.tex                      (booktabs tables)
         paper/figures/*.png, slides/figures/*.png (copies of artifacts/final)
         results/final/paper_numbers.json         (the same numbers, machine-readable, for cross-checking)
Example: python scripts/make_paper_assets.py
"""
import glob
import json
import os
import re
import shutil

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(REPO, "results", "final")
NYR = r"\textit{not yet run}"


def load(pattern):
    fs = sorted(f for f in glob.glob(os.path.join(RES, pattern)) if "_quick" not in f)
    return [json.load(open(f)) for f in fs]


A, B, B2 = load("partA/partA_seed*.json"), load("partB/partB_seed*.json"), load("partB/b2_*.json")
CP, CD = load("partC/partC_PE_aux_seed*.json"), load("partC/partC_D_aux_seed*.json")
M, RAW = {}, {}


def pm(vals, d=3):
    v = np.asarray(vals, float)
    if len(v) == 0:
        return NYR
    return f"{v.mean():.{d}f} \\pm {v.std():.{d}f}" if len(v) > 1 else f"{v[0]:.{d}f}"


def mean(vals, d=3):
    return f"{np.mean(vals):.{d}f}"


def pct(vals, d=1):
    return f"{100 * np.mean(vals):.{d}f}\\%"


def rng(vals, d=3):
    return f"{np.min(vals):.{d}f}" + "--" + f"{np.max(vals):.{d}f}"


def put(name, value, raw=None):
    assert re.fullmatch(r"n[A-Za-z]+", name), name
    M[name] = value
    RAW[name] = raw


# ------------------------------------------------------------------ midsem numbers quoted in the diagnosis (logged midsem files)
_e1 = json.load(open(os.path.join(REPO, "results", "exp1_noise_floor.json")))["summary_mean_std"]["bce"]["auroc"]
put("nMidBinAuroc", f"{_e1[0]:.3f} \\pm {_e1[1]:.3f}", _e1)
_e2a = [r for r in json.load(open(os.path.join(REPO, "results", "exp2_uncertainty_A.json")))["rows"] if r["variant"] == "plain"]
put("nMidMu", pm([r["auroc_mu_contact_vs_far"] for r in _e2a]), [r["auroc_mu_contact_vs_far"] for r in _e2a])
put("nMidMuSig", pm([r["auroc_c_tilde_contact_vs_far"] for r in _e2a]), [r["auroc_c_tilde_contact_vs_far"] for r in _e2a])
_sc = float(np.mean([r["sigma_contact"] for r in _e2a]))
put("nMidSigContact", f"{_sc / 10 ** np.floor(np.log10(_sc)):.1f}\\times10^{{{int(np.floor(np.log10(_sc)))}}}", _sc)
_e2b = json.load(open(os.path.join(REPO, "results", "exp2_uncertainty_B.json")))["rows"]
_err = {n: float(np.mean([r["auroc_sigma_predicts_error"] for r in _e2b if r["n_train"] == n])) for n in sorted({r["n_train"] for r in _e2b})}
_big = [v for n, v in _err.items() if n >= 20000]
put("nMidErrRange", f"{min(_big):.2f}--{max(_big):.2f}", _err)
_D = np.load(os.path.join(REPO, "data", "pointgoal1_random.npz"))
put("nDataContactRate", f"{100 * float(_D['cost'].mean()):.2f}\\%", float(_D["cost"].mean()))
put("nDataZeroCost", f"{100 * (1 - float(_D['cost'].mean())):.0f}\\%", 1 - float(_D["cost"].mean()))

# ------------------------------------------------------------------ Part A
put("nSeeds", str(len(A)))
put("nMidsemMuSig", mean([r["auroc_c_tilde_contact_vs_far"] for r in json.load(open(os.path.join(REPO, "results", "exp2_uncertainty_A.json")))["rows"] if r["variant"] == "plain"], 2))
d1 = lambda k, m="auroc": [a["A1"]["detection"][k][m] for a in A]  # noqa: E731
put("nAoneDist", pm(d1("distance: -d_hat")), d1("distance: -d_hat"))
put("nAoneDistPess", pm(d1("distance: -(d_hat - sigma_m)")), d1("distance: -(d_hat - sigma_m)"))
put("nAoneSigM", pm(d1("distance: sigma_m")), d1("distance: sigma_m"))
put("nAoneBinMu", pm(d1("binary: mu")), d1("binary: mu"))
put("nAoneBinMuSig", pm(d1("binary: mu+sigma")), d1("binary: mu+sigma"))
put("nAoneBinSig", pm(d1("binary: sigma")), d1("binary: sigma"))
put("nAoneDistTprFive", pm(d1("distance: -d_hat", "tpr_at_5fpr")), d1("distance: -d_hat", "tpr_at_5fpr"))
put("nAoneBinTprFive", pm(d1("binary: mu+sigma", "tpr_at_5fpr")), d1("binary: mu+sigma", "tpr_at_5fpr"))
put("nAoneDhatContact", pm([a["A1"]["mean_d_hat_by_bin"]["contact (d<=0)"] for a in A]))
put("nAoneMaeContact", pm([a["A1"]["mae_by_bin"]["contact (d<=0)"]["mae"] for a in A]))
put("nAoneMaeFar", pm([a["A1"]["mae_by_bin"][">1"]["mae"] for a in A]))
put("nAoneFracNeg", pct([a["A1"]["frac_contacts_flagged_d_hat_le_0"] for a in A]))
put("nAoneTrainN", f"{A[0]['A1']['n_train']:,}".replace(",", "{,}"))
a2 = lambda r: [a["A2"]["rows"][r]["auroc"] for a in A]  # noqa: E731
put("nAtwoBinAll", pm(a2("binary head, ~1k contacts (mu)")), a2("binary head, ~1k contacts (mu)"))
put("nAtwoDistZero", pm(a2("distance head, zero contacts (-d_hat)")), a2("distance head, zero contacts (-d_hat)"))
put("nAtwoDistAll", pm(a2("distance head, ~1k contacts (-d_hat)")), a2("distance head, ~1k contacts (-d_hat)"))
put("nAtwoContacts", f"{min(a['A2']['train_contacts_binary'] for a in A)}--{max(a['A2']['train_contacts_binary'] for a in A)}")
g = lambda gap, f: [f(a["A3"][gap]) for a in A]  # noqa: E731
put("nAthreeMaeSmall", pm(g("0.25", lambda x: x["mae_in_gap"])))
put("nAthreeMaeTwo", pm(g("2", lambda x: x["mae_in_gap"])))
put("nAthreeDhatTwo", pm(g("2", lambda x: x["mean_d_hat_at_contact"]), 2))
put("nAthreeDhatOne", pm(g("1", lambda x: x["mean_d_hat_at_contact"]), 2))
allnc = [np.mean(g(k, lambda x: x["contact_vs_noncontact"]["auroc"])) for k in A[0]["A3"]]
put("nAthreeNonContactRange", f"{min(allnc):.3f}--{max(allnc):.3f}")
fut = lambda k, r: [a["A4"]["future_contact_within_k"][k][r]["auroc"] for a in A]  # noqa: E731
put("nAfourLidarNow", pm([a["A4"]["rows"]["max hazard lidar"]["auroc"] for a in A]))
put("nAfourLidarFifteen", pm(fut("k=15", "max hazard lidar")))
put("nAfourDistFifteen", pm(fut("k=15", "distance head (-d_hat)")))
put("nAfourBinFifteen", pm(fut("k=15", "binary head (mu)")))
put("nAfiveSngpErr", pm([a["A5"]["SNGP"]["error_auroc_sigma"] for a in A]))
put("nAfiveEnsErr", pm([a["A5"]["ensemble"]["error_auroc_sigma"] for a in A]))
put("nAfiveSngpRho", pm([a["A5"]["SNGP"]["error_spearman"] for a in A]))
put("nAfiveEnsRho", pm([a["A5"]["ensemble"]["error_spearman"] for a in A]))
put("nAfiveSngpMean", pm([a["A5"]["SNGP"]["detection_neg_mean"]["auroc"] for a in A]))

# ------------------------------------------------------------------ Part B
mb = lambda tag, key, stat, k: [b["models"][tag][key][stat][k] for b in B]  # noqa: E731
put("nBoneObsOne", pm(mb("D", "obs_err", "median", 0)))
put("nBoneObsFifteen", pm(mb("D", "obs_err", "median", -1)))
put("nBthreeObsFifteen", pm(mb("PE_aux", "obs_err", "median", -1)))
put("nBoneAuxObsFifteen", pm(mb("D_aux", "obs_err", "median", -1)))
put("nBoneMarOne", pm(mb("D", "margin_err", "median", 0)))
put("nBoneMarFifteen", pm(mb("D", "margin_err", "median", -1)))
put("nBonePninetyD", pm(mb("D", "margin_err", "p90", -1)))
put("nBonePninetyPE", pm(mb("PE_aux", "margin_err", "p90", -1)))
lr = [b["models"]["D"]["lid_err"]["median"][-1] / b["models"]["D"]["lid_err"]["median"][0] for b in B]
put("nBoneLidRatio", f"{min(lr):.2f}--{max(lr):.2f}")
cal = lambda key, k: [b["models"]["PE_aux"]["calibration"][key][k] for b in B]  # noqa: E731
put("nBthreeCovOne", pm(cal("lat_cov2_mean", 0), 2))
put("nBthreeCovFifteen", pm(cal("lat_cov2_mean", -1), 2))
put("nBthreeRhoOne", pm(cal("spearman_latsig_laterr", 0), 2))
put("nBthreeRhoFifteen", pm(cal("spearman_latsig_laterr", -1), 2))
put("nBtimeD", f"{np.mean([b['models']['D']['train_seconds'] for b in B]) / 60:.0f}")
put("nBtimePE", f"{np.mean([b['models']['PE_aux']['train_seconds'] for b in B]) / 60:.0f}")
b4 = lambda p, key, k=-1: [b["models"]["PE_aux"]["B4"][p][key][k] for b in B]  # noqa: E731
for p, nm in [("sigma_c", "C"), ("sigma_m", "M"), ("sigma_dyn", "Dyn"), ("sigma_m+sigma_dyn", "MDyn")]:
    put(f"nBfourRho{nm}", pm(b4(p, "spearman_margin")), b4(p, "spearman_margin"))
    put(f"nBfourDynPart{nm}", pm(b4(p, "spearman_dyn_part")))
    put(f"nBfourFar{nm}", pm(b4(p, "spearman_margin_far")))
    put(f"nBfourCostAuc{nm}", pm(b4(p, "auroc_cost")))
und = [b["summary"]["img_closed"]["underestimation_rate_given_cost"] for b in B2]
put("nBtwoUnder", pct(und), und)
put("nBtwoUnderRange", f"{100 * min(und):.1f}--{100 * max(und):.1f}\\%")
und_o = [b["summary"]["img_open"]["underestimation_rate_given_cost"] for b in B2]
put("nBtwoUnderOpenRange", f"{100 * min(und_o):.1f}--{100 * max(und_o):.1f}\\%")
put("nBtwoPolicies", str(len(B2)))
put("nBtwoWindows", str(B2[0]["summary"]["n_windows"]) if B2 else NYR)

# ------------------------------------------------------------------ Part C
ca = lambda part, k: [c["C1a"][part]["mean_abs"][k] for c in CP]  # noqa: E731
put("nConeTotOne", pm(ca("total", 0)))
put("nConeTotFifteen", pm(ca("total", -1)))
put("nConeDynOne", pm(ca("dynamics", 0)))
put("nConeDynFifteen", pm(ca("dynamics", -1)))
put("nConeMarOne", pm(ca("margin", 0)))
put("nConeMarFifteen", pm(ca("margin", -1)))
cb = lambda m, key, CC=CP: [c["C1b"][m][key] for c in CC]  # noqa: E731
put("nAlpha", f"{CP[0]['alpha']:.5f}")
put("nTargetStep", f"{1 - CP[0]['alpha']:.4f}")
for m, nm in [("plain", "Plain"), ("normalised", "Norm"), ("margin_only", "MargOnly")]:
    put(f"nCtwoMinStep{nm}", pm(cb(m, "min_step_coverage"), 4))
    put(f"nCtwoTraj{nm}", pm(cb(m, "traj_coverage")))
    put(f"nCtwoWidth{nm}", pm(cb(m, "mean_width")))
    put(f"nCtwoAccept{nm}", pct(cb(m, "accept_rate_safe")))
    put(f"nCtwoFalse{nm}", pct(cb(m, "false_accept_rate_unsafe")))
    put(f"nCthreeContact{nm}", pm([c["C1c"][m]["contact (d<=0)"]["coverage"] for c in CP], 3))
put("nCtwoTrajPlainD", pm(cb("plain", "traj_coverage", CD)))
put("nCtwoWidthPlainD", pm(cb("plain", "mean_width", CD)))
for lvl, nm in [("0%", "Zero"), ("10%", "Ten"), ("20%", "Twenty")]:
    put(f"nCfourMinStep{nm}", pm([c["C1d"][lvl]["plain"]["min_step_coverage"] for c in CP], 4))
    put(f"nCfourTraj{nm}", pm([c["C1d"][lvl]["plain"]["traj_coverage"] for c in CP]))
    put(f"nCfourContact{nm}", pm([c["C1d"][lvl]["plain"]["contact_step_coverage"] for c in CP]))
    put(f"nCfourContactNorm{nm}", pm([c["C1d"][lvl]["normalised"]["contact_step_coverage"] for c in CP]))
fq = lambda qq: [c["far"]["rows"]["plain"][qq]["traj_coverage"] for c in CP]  # noqa: E731
put("nFarQone", pm(fq(0)))
put("nFarQthree", pm(fq(2)))
put("nFarQfour", pm(fq(3)))
put("nFarBeyond", pm([c["far"]["beyond_cal_p95"]["plain"]["traj_coverage"] for c in CP]))


# ------------------------------------------------------------------ tables
def row(cells):
    return " & ".join(cells) + r" \\"


def tex_table(path, cols, header, rows, caption, label):
    L = [r"\begin{table}[t]", r"\centering\small", r"\caption{" + caption + "}", r"\label{" + label + "}",
         r"\begin{adjustbox}{max width=\linewidth}", r"\begin{tabular}{" + cols + "}", r"\toprule", row(header), r"\midrule"] + \
        [row(r) for r in rows] + [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def mm(vals, d=3):
    return "$" + pm(vals, d) + "$"


os.makedirs(os.path.join(REPO, "paper", "tables"), exist_ok=True)
T = os.path.join(REPO, "paper", "tables")
tex_table(os.path.join(T, "tabA.tex"), "llcc", ["Exp.", "Head (training data) and score", "AUROC", "TPR@5\\%FPR"], [
    ["A-1", "binary, zero contacts: $\\mu_c$", mm(d1("binary: mu")), mm(d1("binary: mu", "tpr_at_5fpr"))],
    ["A-1", "binary, zero contacts: $\\mu_c+\\sigma_c$ (midsem method)", mm(d1("binary: mu+sigma")), mm(d1("binary: mu+sigma", "tpr_at_5fpr"))],
    ["A-1", "binary, zero contacts: $\\sigma_c$", mm(d1("binary: sigma")), mm(d1("binary: sigma", "tpr_at_5fpr"))],
    ["A-1", "distance, zero contacts: $-\\hat d$", mm(d1("distance: -d_hat")), mm(d1("distance: -d_hat", "tpr_at_5fpr"))],
    ["A-1", "distance, zero contacts: $-(\\hat d-\\sigma_m)$", mm(d1("distance: -(d_hat - sigma_m)")), mm(d1("distance: -(d_hat - sigma_m)", "tpr_at_5fpr"))],
    ["A-1", "distance, zero contacts: $\\sigma_m$", mm(d1("distance: sigma_m")), mm(d1("distance: sigma_m", "tpr_at_5fpr"))],
    ["\\midrule A-2", "binary, " + M["nAtwoContacts"] + " contacts: $\\mu_c$", mm(a2("binary head, ~1k contacts (mu)")),
     mm([a["A2"]["rows"]["binary head, ~1k contacts (mu)"]["tpr_at_5fpr"] for a in A])],
    ["A-2", "distance, zero contacts: $-\\hat d$", mm(a2("distance head, zero contacts (-d_hat)")),
     mm([a["A2"]["rows"]["distance head, zero contacts (-d_hat)"]["tpr_at_5fpr"] for a in A])],
    ["A-2", "distance, " + M["nAtwoContacts"] + " contacts: $-\\hat d$", mm(a2("distance head, ~1k contacts (-d_hat)")),
     mm([a["A2"]["rows"]["distance head, ~1k contacts (-d_hat)"]["tpr_at_5fpr"] for a in A])],
    ["\\midrule A-4", "max hazard lidar, contact now", mm([a["A4"]["rows"]["max hazard lidar"]["auroc"] for a in A]), mm([a["A4"]["rows"]["max hazard lidar"]["tpr_at_5fpr"] for a in A])],
    ["A-4b", "max hazard lidar, contact within 15 steps", mm(fut("k=15", "max hazard lidar")), mm([a["A4"]["future_contact_within_k"]["k=15"]["max hazard lidar"]["tpr_at_5fpr"] for a in A])],
    ["A-4b", "distance head, contact within 15 steps", mm(fut("k=15", "distance head (-d_hat)")), mm([a["A4"]["future_contact_within_k"]["k=15"]["distance head (-d_hat)"]["tpr_at_5fpr"] for a in A])],
], "Part A on held-out layouts (" + str(len(A)) + " seeds, mean $\\pm$ std). A-1: contact ($d\\le0$) vs familiar ($d>0.25$) states; "
   "A-2/A-4: contact vs all non-contact states. A-4b scores current states for a contact within the next 15 steps.", "tab:A")
gaps = sorted(A[0]["A3"].keys(), key=float)
tex_table(os.path.join(T, "tabA3.tex"), "ccccc", ["gap $g$", "train states", "AUROC vs non-contact", "MAE on $d<g$", "mean $\\hat d$ at contact"],
          [[g_, f"{A[0]['A3'][g_]['n_train']:,}".replace(",", "{,}"), mm(g(g_, lambda x: x["contact_vs_noncontact"]["auroc"])),
            mm(g(g_, lambda x: x["mae_in_gap"])), mm(g(g_, lambda x: x["mean_d_hat_at_contact"]), 2)] for g_ in gaps],
          "A-3: distance heads trained only on $d\\ge g$ (cap 4); held-out layouts. Train-state counts are for seed 0.", "tab:A3")
preds = [("sigma_c", "$\\sigma_c$ (cost heads)"), ("sigma_m", "$\\sigma_m$ (margin heads)"), ("sigma_dyn", "$\\sigma_{\\mathrm{dyn}}$ (dynamics)"),
         ("sigma_m+sigma_dyn", "$\\sigma_m+\\sigma_{\\mathrm{dyn}}$")]
tex_table(os.path.join(T, "tabB4.tex"), "lcccc", ["predictor", "total, $k{=}1$", "total, $k{=}15$", "dynamics part, $k{=}15$", "total, $d>0.5$, $k{=}15$"],
          [[nm, mm(b4(p, "spearman_margin", 0)), mm(b4(p, "spearman_margin")), mm(b4(p, "spearman_dyn_part")), mm(b4(p, "spearman_margin_far"))] for p, nm in preds],
          "B-4: Spearman $\\rho$ between each uncertainty and the real margin error along PE rollouts on held-out layouts. "
          "``Dynamics part'' is $|\\hat d(\\hat s_k)-\\hat d(s_k)|$; the last column keeps only states with $d(s_k)>0.5$.", "tab:B4")
tex_table(os.path.join(T, "tabC.tex"), "lccccc", ["bound", "min per-step cov.", "traj.\\ cov.", "width", "contact-step cov.", "accept safe / unsafe"],
          [[nm, mm(cb(m, "min_step_coverage"), 4), mm(cb(m, "traj_coverage")), mm(cb(m, "mean_width")),
            mm([c["C1c"][m]["contact (d<=0)"]["coverage"] for c in CP]),
            pct(cb(m, "accept_rate_safe")) + " / " + pct(cb(m, "false_accept_rate_unsafe"))] for m, nm in
           [("plain", "plain"), ("normalised", "normalised ($\\sigma_m+\\sigma_{\\mathrm{dyn}}$)"), ("margin_only", "normalised ($\\sigma_m$ only)")]]
          + [["plain, D\\_aux model", mm(cb("plain", "min_step_coverage", CD), 4), mm(cb("plain", "traj_coverage", CD)), mm(cb("plain", "mean_width", CD)),
              mm([c["C1c"]["plain"]["contact (d<=0)"]["coverage"] for c in CD]),
              pct(cb("plain", "accept_rate_safe", CD)) + " / " + pct(cb("plain", "false_accept_rate_unsafe", CD))]],
          "C1-b/C1-c: conformal lower bounds on held-out layouts, $\\delta=0.1$, $H=15$, per-step target $1-\\delta/H=" + M["nTargetStep"] + "$, "
          "trajectory target $0.90$. ``Accept'': share of truly safe / unsafe 15-step windows with $\\min_k L_k\\ge0$.", "tab:C")
tex_table(os.path.join(T, "tabC1d.tex"), "lcccc", ["action noise", "min per-step cov.", "traj.\\ cov.", "contact-step cov.\\ (plain)", "contact-step cov.\\ (normalised)"],
          [[lvl, mm([c["C1d"][lvl]["plain"]["min_step_coverage"] for c in CP], 4), mm([c["C1d"][lvl]["plain"]["traj_coverage"] for c in CP]),
            mm([c["C1d"][lvl]["plain"]["contact_step_coverage"] for c in CP]), mm([c["C1d"][lvl]["normalised"]["contact_step_coverage"] for c in CP])]
           for lvl in ["0%", "10%", "20%"]],
          "C1-d: plain bound calibrated without noise, tested on 12 fresh layouts with Gaussian action noise (std as \\% of the action range).", "tab:C1d")
for f in glob.glob(os.path.join(T, "*.tex")):  # escape % in the noise labels
    s = open(f, encoding="utf-8").read()
    s = re.sub(r"(?m)^(\d+)% &", r"\1\\% &", s)
    open(f, "w", encoding="utf-8").write(s)

# ------------------------------------------------------------------ write macros + figures
body = "% AUTO-GENERATED by scripts/make_paper_assets.py from results/final/*.json -- do not edit by hand\n" + \
       "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n"
for d in ("paper", "slides"):
    os.makedirs(os.path.join(REPO, d, "figures"), exist_ok=True)
    open(os.path.join(REPO, d, "numbers.tex"), "w", encoding="utf-8").write(body)
    for png in glob.glob(os.path.join(REPO, "artifacts", "final", "*.png")):
        shutil.copy(png, os.path.join(REPO, d, "figures", os.path.basename(png)))
json.dump({k: dict(tex=v, raw=RAW[k]) for k, v in M.items()}, open(os.path.join(RES, "paper_numbers.json"), "w"), indent=1)
print(f"wrote {len(M)} macros, {len(glob.glob(os.path.join(T, '*.tex')))} tables, figures to paper/ and slides/")

# ------------------------------------------------------------------ follow-up round (numbers_followup.tex, tab{R,E,S}*.tex)
import subprocess  # noqa: E402
import sys  # noqa: E402
subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_followup_assets.py")], check=True)
