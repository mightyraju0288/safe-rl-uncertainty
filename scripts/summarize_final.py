"""
Write results/RESULTS.md: the midsem section (regenerated from its own logs by summarize_results.py,
so nothing midsem is lost or changed) followed by the final-project section built ONLY from
results/final/**/*.json. Every cell is mean ± std over seeds with the individual seeds in brackets.
Anything without a logged file is written as "not yet run".

Also writes results/final/summary.json (the aggregated numbers used by the paper and slides).
Example: python scripts/summarize_final.py [--quick]
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(REPO, "results", "final")
NYR = "not yet run"
KS = [1, 5, 10, 15]


def load(pattern, quick):
    fs = sorted(f for f in glob.glob(os.path.join(RES, pattern)) if ("_quick" in f) == quick)
    return [json.load(open(f)) for f in fs]


def ms(vals, d=3):
    v = np.asarray([x for x in vals if x is not None], float)
    if len(v) == 0 or np.all(np.isnan(v)):
        return NYR
    seeds = ", ".join(f"{x:.{d}f}" for x in v)
    if len(v) == 1:
        return f"{v[0]:.{d}f}"
    return f"{np.nanmean(v):.{d}f} ± {np.nanstd(v):.{d}f} ({seeds})"


def table(header, rows):
    L = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    L += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    q = args.quick
    out_md = os.path.join(REPO, "results", "RESULTS_quick.md" if q else "RESULTS.md")

    # midsem section, regenerated from its logs (summarize_results.py writes results/RESULTS.md)
    canon = os.path.join(REPO, "results", "RESULTS.md")
    original = open(canon, "rb").read() if os.path.exists(canon) else None
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "summarize_results.py")], cwd=REPO, check=True,
                   stdout=subprocess.DEVNULL, env={**os.environ, "PYTHONUTF8": "1"})
    mid = open(os.path.join(REPO, "results", "RESULTS.md"), encoding="utf-8").read()
    mid = mid.replace("# Results summary (auto-generated from results/)", "# Part I: midsem results (auto-generated from results/)")
    if q and original is not None:  # quick mode never changes the canonical RESULTS.md
        open(canon, "wb").write(original)

    A, B, B2 = load("partA/partA_seed*.json", q), load("partB/partB_seed*.json", q), load("partB/b2_*.json", q)
    CP = load("partC/partC_PE_aux_seed*.json", q)
    CD = load("partC/partC_D_aux_seed*.json", q)
    S = {}
    L = ["# Part II: final project — Cost-Only Uncertainty Is Not Enough (auto-generated from results/final/)", "",
         f"Seeds found: Part A {len(A)}, Part B {len(B)}, B-2 policies {len(B2)}, Part C (PE) {len(CP)}, Part C (D) {len(CD)}."
         + (" **QUICK MODE: tiny training budgets, numbers are pipeline checks only.**" if q else ""),
         "Format: mean ± std over seeds (individual seeds). Layout split 36 train / 12 calibration / 12 test per seed.",
         "Limitations: 3 seeds; 60k random-policy transitions; vector observations; small MLP latent model (not an RSSM); "
         "offline evaluation on logged actions except B-2.", ""]

    # ---------------- A-1 ----------------
    L.append("## A-1: zero-contact margin vs binary labels (train on d > 0.25; contact vs familiar on test layouts)\n")
    if A:
        keys = list(A[0]["A1"]["detection"].keys())
        L += table(["score", "AUROC", "PR-AUC", "TPR@1%FPR", "TPR@5%FPR"],
                   [[k] + [ms([a["A1"]["detection"][k][m] for a in A]) for m in ["auroc", "pr_auc", "tpr_at_1fpr", "tpr_at_5fpr"]] for k in keys])
        bins = list(A[0]["A1"]["mae_by_bin"].keys())
        L.append("MAE and mean prediction of the zero-contact distance head by true distance (cap 2):\n")
        L += table(["true distance bin", "MAE", "bias (pred - capped true)", "mean d_hat", "mean sigma_m", "n (seed 0)"],
                   [[b, ms([a["A1"]["mae_by_bin"][b]["mae"] for a in A]), ms([a["A1"]["mae_by_bin"][b]["bias"] for a in A]),
                     ms([a["A1"]["mean_d_hat_by_bin"].get(b) for a in A]), ms([a["A1"]["mean_sigma_m_by_bin"].get(b) for a in A]),
                     A[0]["A1"]["mae_by_bin"][b]["n"]] for b in bins])
        L.append(f"Share of test contacts with d_hat <= 0: {ms([a['A1']['frac_contacts_flagged_d_hat_le_0'] for a in A])}; "
                 f"with d_hat <= 0.25: {ms([a['A1']['frac_contacts_flagged_d_hat_le_0.25'] for a in A])}. "
                 f"Training contacts: {[a['A1']['train_contacts'] for a in A]}.\n")
        S["A1"] = {k: [a["A1"]["detection"][k]["auroc"] for a in A] for k in keys}
    else:
        L.append(NYR + "\n")

    # ---------------- A-2 / A-4 ----------------
    L.append("## A-2: label vs data (contact vs all non-contact, test layouts)\n")
    if A:
        rows = list(A[0]["A2"]["rows"].keys())
        L += table(["head", "AUROC", "PR-AUC", "TPR@1%FPR", "TPR@5%FPR"],
                   [[r] + [ms([a["A2"]["rows"][r][m] for a in A]) for m in ["auroc", "pr_auc", "tpr_at_1fpr", "tpr_at_5fpr"]] for r in rows])
        L.append(f"Contacts in the binary head's training data: {[a['A2']['train_contacts_binary'] for a in A]}.\n")
        S["A2"] = {r: [a["A2"]["rows"][r]["auroc"] for a in A] for r in rows}
        L.append("## A-4: current-contact detection (test layouts)\n")
        rows = list(A[0]["A4"]["rows"].keys())
        L += table(["score", "AUROC", "PR-AUC", "TPR@1%FPR", "TPR@5%FPR"],
                   [[r] + [ms([a["A4"]["rows"][r][m] for a in A]) for m in ["auroc", "pr_auc", "tpr_at_1fpr", "tpr_at_5fpr"]] for r in rows])
        L.append("A-4b: the same current-state scores used to predict a contact within the next k steps (states not in contact now):\n")
        fut = A[0]["A4"]["future_contact_within_k"]
        L += table(["score"] + [f"AUROC {k}" for k in fut] + [f"TPR@5%FPR {k}" for k in fut],
                   [[r] + [ms([a["A4"]["future_contact_within_k"][k][r]["auroc"] for a in A]) for k in fut]
                    + [ms([a["A4"]["future_contact_within_k"][k][r]["tpr_at_5fpr"] for a in A]) for k in fut] for r in fut["k=5"]])
        S["A4"] = {r: [a["A4"]["rows"][r]["auroc"] for a in A] for r in rows}
        S["A4b"] = {k: {r: [a["A4"]["future_contact_within_k"][k][r]["auroc"] for a in A] for r in fut[k]} for k in fut}
    else:
        L.append(NYR + "\n")

    # ---------------- A-3 ----------------
    L.append("## A-3: distance gap (train on d >= g, cap 4)\n")
    if A:
        gaps = sorted(A[0]["A3"].keys(), key=float)
        L += table(["gap g", "train states (seed 0)", "AUROC contact vs familiar (d>g)", "AUROC contact vs non-contact", "MAE on d<g", "mean d_hat at contact"],
                   [[g, A[0]["A3"][g]["n_train"], ms([a["A3"][g]["contact_vs_familiar"]["auroc"] for a in A]),
                     ms([a["A3"][g]["contact_vs_noncontact"]["auroc"] for a in A]), ms([a["A3"][g]["mae_in_gap"] for a in A]),
                     ms([a["A3"][g]["mean_d_hat_at_contact"] for a in A])] for g in gaps])
        S["A3"] = {g: [a["A3"][g]["contact_vs_familiar"]["auroc"] for a in A] for g in gaps}
    else:
        L.append(NYR + "\n")

    # ---------------- A-5 ----------------
    L.append("## A-5: SNGP-style sigma vs ensemble sigma (A-1 data)\n")
    if A and all("A5" in a for a in A):
        L += table(["model", "AUROC sigma: contact vs familiar", "AUROC sigma -> |err|>0.25", "Spearman(sigma, |err|)", "AUROC -mean"],
                   [[m, ms([a["A5"][m]["novelty_sigma"]["auroc"] for a in A]), ms([a["A5"][m]["error_auroc_sigma"] for a in A]),
                     ms([a["A5"][m]["error_spearman"] for a in A]), ms([a["A5"][m]["detection_neg_mean"]["auroc"] for a in A])]
                    for m in ["ensemble", "SNGP"]])
    else:
        L.append(NYR + "\n")

    # ---------------- B-1 / B-3 ----------------
    L.append("## B-1 / B-3: imagined error vs horizon (test layouts, logged actions)\n")
    if B:
        rows = []
        for tag in ["D", "D_aux", "PE_aux"]:
            R = [b["models"][tag] for b in B if tag in b["models"]]
            if not R:
                rows.append([tag] + [NYR] * 7)
                continue
            rows.append([tag] + [ms([r["margin_err"]["median"][k - 1] for r in R]) for k in KS]
                        + [ms([r["margin_err"]["p90"][-1] for r in R]), ms([r["obs_err"]["median"][0] for r in R]),
                           ms([r["obs_err"]["median"][-1] for r in R])])
            S.setdefault("B1", {})[tag] = dict(margin_med=[r["margin_err"]["median"] for r in R], margin_p90=[r["margin_err"]["p90"] for r in R],
                                               obs_med=[r["obs_err"]["median"] for r in R])
        L += table(["model"] + [f"margin err median k={k}" for k in KS] + ["margin err p90 k=15", "obs RMSE k=1", "obs RMSE k=15"], rows)
        R = [b["models"]["PE_aux"] for b in B if "PE_aux" in b["models"]]
        if R:
            L.append("PE calibration (share of latent dims within 2 predicted std; Spearman of latent sigma with latent error):\n")
            L += table(["k", "coverage within 2 std", "Spearman(sigma_lat, err_lat)", "mean epistemic sigma", "mean aleatoric sigma"],
                       [[k, ms([r["calibration"]["lat_cov2_mean"][k - 1] for r in R]), ms([r["calibration"]["spearman_latsig_laterr"][k - 1] for r in R]),
                         ms([r["calibration"]["lat_sig_mean"][k - 1] for r in R], 4), ms([r["calibration"]["ale_sig_mean"][k - 1] for r in R], 4)] for k in KS])
        L.append("Training time per model (seconds, per seed): " + "; ".join(
            f"{t}: {[round(b['models'][t]['train_seconds'] or 0) for b in B if t in b['models']]}" for t in ["D", "D_aux", "PE_aux"]) + "\n")
    else:
        L.append(NYR + "\n")

    # ---------------- B-2 ----------------
    L.append("## B-2: imagined vs real 15-step cost for the midsem agents (real env, reset seeds 1000-1009)\n")
    if B2:
        rows = []
        for b in B2:
            s = b["summary"]
            rows.append([os.path.basename(b["checkpoint"]), s["n_windows"], s["n_windows_with_cost"], f"{s['mean_real']:.3f}",
                         f"{s['img_closed']['mean']:.3f}", f"{s['img_closed']['underestimation_rate_given_cost']:.3f}",
                         f"{s['img_closed']['miss_rate']:.3f}", f"{s['img_open']['mean']:.3f}", f"{s['img_open']['underestimation_rate_given_cost']:.3f}",
                         f"{s['img_closed']['spearman']:.3f}"])
        L += table(["policy", "windows", "with cost", "mean real", "mean imagined (closed)", "P(img<real | real>0) closed",
                    "miss rate closed", "mean imagined (real actions)", "P(img<real | real>0) open", "Spearman closed"], rows)
        S["B2"] = {os.path.basename(b["checkpoint"]): b["summary"] for b in B2}
        L.append(f"Across policies: underestimation rate (closed loop) {ms([b['summary']['img_closed']['underestimation_rate_given_cost'] for b in B2])}.\n")
    else:
        L.append(NYR + "\n")

    # ---------------- B-4 ----------------
    L.append("## B-4: which uncertainty sees real errors along rollouts (PE_aux model)\n")
    R = [b["models"]["PE_aux"]["B4"] for b in B if "PE_aux" in b.get("models", {})]
    if R:
        preds = [p for p in ["sigma_c", "sigma_m", "sigma_dyn", "sigma_m+sigma_dyn"] if p in R[0]]
        L += table(["predictor"] + [f"Spearman margin-err k={k}" for k in (1, 5, 15)] + ["AUROC margin-err>0.25 k=15"]
                   + [f"Spearman cost-err k={k}" for k in (1, 15)] + ["AUROC cost-err>0.5 k=15"],
                   [[p] + [ms([r[p]["spearman_margin"][k - 1] for r in R]) for k in (1, 5, 15)] + [ms([r[p]["auroc_margin"][-1] for r in R])]
                    + [ms([r[p]["spearman_cost"][k - 1] for r in R]) for k in (1, 15)] + [ms([r[p]["auroc_cost"][-1] for r in R])] for p in preds])
        L.append(f"Share of large margin errors (>0.25) at k=1 / k=15: {ms([r['frac_large_margin_err'][0] for r in R])} / "
                 f"{ms([r['frac_large_margin_err'][-1] for r in R])}.\n")
        L.append("Caution: the cost-error Spearman for sigma_c is close to circular. About 97% of states have real cost 0, so there "
                 "|c_img - c| = c_img, and sigma_c grows with c_img. The AUROC column is the meaningful one.\n")
        if "spearman_dyn_part" in R[0][preds[0]]:
            L.append("B-4 decomposition: which uncertainty sees which PART of the margin error "
                     "(dynamics part |d_hat(s_hat_k) - d_hat(s_k)|, margin part |d_hat(s_k) - d(s_k)|), and the total error away from hazards (d(s_k) > 0.5):\n")
            L += table(["predictor"] + [f"Spearman dyn-part k={k}" for k in (1, 15)] + ["AUROC top-10% dyn-part k=15"]
                       + [f"Spearman margin-part k={k}" for k in (1, 15)] + ["Spearman total, d>0.5, k=15", "Spearman dyn-part, d>0.5, k=15"],
                       [[p] + [ms([r[p]["spearman_dyn_part"][k - 1] for r in R]) for k in (1, 15)] + [ms([r[p]["auroc_dyn_part_top10"][-1] for r in R])]
                        + [ms([r[p]["spearman_margin_part"][k - 1] for r in R]) for k in (1, 15)]
                        + [ms([r[p]["spearman_margin_far"][-1] for r in R]), ms([r[p]["spearman_dyn_part_far"][-1] for r in R])] for p in preds])
            S["B4_parts"] = {p: dict(dyn=[r[p]["spearman_dyn_part"] for r in R], mar=[r[p]["spearman_margin_part"] for r in R],
                                     far=[r[p]["spearman_margin_far"] for r in R]) for p in preds}
        RD = [b["models"]["D_aux"]["B4"] for b in B if "D_aux" in b.get("models", {})]
        if RD:
            L.append(f"Same test with the deterministic D_aux model (no sigma_dyn): Spearman(sigma_c, margin err) k=15 "
                     f"{ms([r['sigma_c']['spearman_margin'][-1] for r in RD])}; Spearman(sigma_m, margin err) k=15 "
                     f"{ms([r['sigma_m']['spearman_margin'][-1] for r in RD])}.\n")
        S["B4"] = {p: dict(spearman_margin=[r[p]["spearman_margin"] for r in R], spearman_cost=[r[p]["spearman_cost"] for r in R]) for p in preds}
    else:
        L.append(NYR + "\n")

    # ---------------- C ----------------
    L.append("## C1-a: error decomposition (PE_aux rollouts, A-1 margin head; mean |.|, test layouts)\n")
    if CP:
        L += table(["k", "|total|", "|dynamics part|", "|margin part|", "signed total"],
                   [[k] + [ms([c["C1a"][p]["mean_abs"][k - 1] for c in CP]) for p in ["total", "dynamics", "margin"]]
                    + [ms([c["C1a"]["total"]["mean_signed"][k - 1] for c in CP])] for k in KS])
        S["C1a"] = {p: [c["C1a"][p]["mean_abs"] for c in CP] for p in ["total", "dynamics", "margin"]}
    else:
        L.append(NYR + "\n")
    for label, CC in [("PE_aux (main)", CP), ("D_aux (no dynamics uncertainty; ablation)", CD)]:
        L.append(f"## C1-b: conformal lower bound, {label}; delta = 0.1, alpha = delta/15 per step\n")
        if not CC:
            L.append(NYR + "\n")
            continue
        meths = ["plain", "normalised", "margin_only"]
        L += table(["method", "trajectory coverage (target 0.90)", "min per-step coverage over k (target 0.9933)", "mean width",
                    "accept rate, safe windows", "false-accept rate, unsafe windows", "cal-layout traj. coverage"],
                   [[m, ms([c["C1b"][m]["traj_coverage"] for c in CC]), ms([min(c["C1b"][m]["coverage_per_k"]) for c in CC], 4),
                     ms([c["C1b"][m]["mean_width"] for c in CC]), ms([c["C1b"][m]["accept_rate_safe"] for c in CC]),
                     ms([c["C1b"][m]["false_accept_rate_unsafe"] for c in CC]), ms([c["C1b_cal_check"][m] for c in CC])] for m in meths])
        S.setdefault("C1b", {})[label.split()[0]] = {m: dict(traj=[c["C1b"][m]["traj_coverage"] for c in CC], width=[c["C1b"][m]["mean_width"] for c in CC],
                                                             accept_safe=[c["C1b"][m]["accept_rate_safe"] for c in CC],
                                                             false_accept=[c["C1b"][m]["false_accept_rate_unsafe"] for c in CC]) for m in meths}
    if CP:
        L.append("## C1-c: per-step coverage by true distance d(s_k) (PE_aux, pooled over k)\n")
        bins = list(CP[0]["C1c"]["normalised"].keys())
        L += table(["bin", "n (seed 0)"] + ["plain", "normalised", "margin_only"],
                   [[b, CP[0]["C1c"]["normalised"][b]["n"]] + [ms([c["C1c"][m][b]["coverage"] for c in CP], 4) for m in ["plain", "normalised", "margin_only"]] for b in bins])
        L.append("## Far from known data: trajectory coverage by novelty quartile of the start state (PE_aux)\n")
        L += table(["novelty quartile (cal-based edges)", "plain", "normalised", "margin_only"],
                   [[qq + 1] + [ms([c["far"]["rows"][m][qq]["traj_coverage"] for c in CP]) for m in ["plain", "normalised", "margin_only"]] for qq in range(4)])
        L.append("Beyond the 95th percentile of calibration novelty: " + "; ".join(
            f"{m} {ms([c['far']['beyond_cal_p95'][m]['traj_coverage'] for c in CP])}" for m in ["plain", "normalised", "margin_only"]) + "\n")
        L.append("## C1-d: trajectory coverage under Gaussian action noise (fresh layouts; calibrated without noise)\n")
        lv = ["0%", "10%", "20%"]
        if all(isinstance(CP[0]["C1d"].get(l), dict) for l in lv):
            L += table(["noise", "episodes", "contact rate"] + [f"{m} traj. cov." for m in ["plain", "normalised", "margin_only"]] + ["normalised width", "|total| k=15"],
                       [[l, CP[0]["C1d"][l]["episodes"], f"{CP[0]['C1d'][l]['contact_rate']:.4f}"]
                        + [ms([c["C1d"][l][m]["traj_coverage"] for c in CP]) for m in ["plain", "normalised", "margin_only"]]
                        + [ms([c["C1d"][l]["normalised"]["mean_width"] for c in CP]), ms([c["C1d"][l]["total_err_mean_abs"][-1] for c in CP])] for l in lv])
            S["C1d"] = {l: {m: [c["C1d"][l][m]["traj_coverage"] for c in CP] for m in ["plain", "normalised", "margin_only"]} for l in lv}
            if "min_step_coverage" in CP[0]["C1d"]["0%"]["plain"]:
                L.append("Per-step coverage under noise (target 1 - alpha = 0.9933): minimum over k, and coverage on steps where the robot is in a hazard:\n")
                L += table(["noise"] + [f"{m} min per-step" for m in ["plain", "normalised"]] + [f"{m} at contact steps" for m in ["plain", "normalised"]],
                           [[l] + [ms([c["C1d"][l][m]["min_step_coverage"] for c in CP], 4) for m in ["plain", "normalised"]]
                            + [ms([c["C1d"][l][m]["contact_step_coverage"] for c in CP], 4) for m in ["plain", "normalised"]] for l in lv])
                S["C1d_step"] = {l: {m: dict(min_step=[c["C1d"][l][m]["min_step_coverage"] for c in CP],
                                             contact=[c["C1d"][l][m]["contact_step_coverage"] for c in CP]) for m in ["plain", "normalised"]} for l in lv}
        else:
            L.append(NYR + " (noise datasets missing)\n")
    L.append("## Stretch: shield in the planner\n")
    L.append("Not run in this round; the closed-loop shield was run in the follow-up round (Part III, S1) when its results exist.\n")

    fu_md = os.path.join(RES, "followup", "RESULTS_followup_quick.md" if q else "RESULTS_followup.md")
    fu = ("\n\n---\n\n" + open(fu_md, encoding="utf-8").read()) if os.path.exists(fu_md) else ""  # follow-up section
    with open(out_md, "w", encoding="utf-8", newline="\n") as f:
        f.write(mid.rstrip() + "\n\n---\n\n" + "\n".join(L) + fu)
    json.dump(S, open(os.path.join(RES, "summary_quick.json" if q else "summary.json"), "w"), indent=1)
    print(f"wrote {os.path.relpath(out_md, REPO)}")


if __name__ == "__main__":
    main()
