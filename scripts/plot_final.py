"""
Figures for the final project, read ONLY from logged files in results/final/ (and the midsem
results/exp2_uncertainty_A.json for the 0.29 reference). Missing inputs -> that figure is skipped.

Outputs (artifacts/final/):
  figA1_zero_contact.png     A-1: AUROC contact-vs-familiar per score (seeds as dots) + MAE by distance bin
  figA3_gap.png              A-3: AUROC and MAE-in-gap vs training gap
  figB1_error_vs_k.png       B-1/B-3: margin error and observation RMSE vs k (median, p90) for D, D+aux, PE+aux
  figB2_imagined_vs_real.png B-2: imagined vs real 15-step cost per midsem agent
  figB4_uncertainty.png      B-4: Spearman(sigma, real error) vs k for sigma_c, sigma_m, sigma_dyn
  figC1a_decomposition.png   C1-a: |total|, |dynamics part|, |margin part| vs k
  figC1b_coverage.png        C1-b: coverage and width vs k, plain / normalised / margin-only
  figC1cd_bins_noise.png     C1-c coverage per distance bin; C1-d trajectory coverage vs action noise; novelty
Example: python scripts/plot_final.py [--quick]
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(REPO, "results", "final")
ART = os.path.join(REPO, "artifacts", "final")
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.linestyle": ":", "grid.alpha": 0.6,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
C = {"D": "#64748b", "D_aux": "#d97706", "PE_aux": "#2563eb", "plain": "#64748b", "normalised": "#2563eb",
     "margin_only": "#d97706", "sigma_c": "#dc2626", "sigma_m": "#d97706", "sigma_dyn": "#2563eb",
     "sigma_m+sigma_dyn": "#16a34a", "total": "#111827", "dynamics": "#2563eb", "margin": "#d97706"}


def load(pattern, quick):
    files = sorted(glob.glob(os.path.join(RES, pattern)))
    files = [f for f in files if ("_quick" in f) == quick]
    return [json.load(open(f)) for f in files]


def seed_band(ax, ys, x, label, color, ls="-"):
    Y = np.asarray(ys, float)
    m, s = np.nanmean(Y, 0), np.nanstd(Y, 0)
    ax.plot(x, m, ls, color=color, label=f"{label} (n={len(Y)})", lw=1.6)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)
    for y in Y:
        ax.plot(x, y, ls, color=color, lw=0.5, alpha=0.5)


def save(fig, name):
    os.makedirs(ART, exist_ok=True)
    fig.savefig(os.path.join(ART, name))
    plt.close(fig)
    print("  wrote", os.path.relpath(os.path.join(ART, name), REPO))


def fig_a(A):
    if not A:
        return
    keys = ["distance: -d_hat", "distance: -(d_hat - sigma_m)", "distance: sigma_m", "binary: mu", "binary: mu+sigma", "binary: sigma"]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
    for i, k in enumerate(keys):
        v = [a["A1"]["detection"][k]["auroc"] for a in A]
        ax[0].bar(i, np.mean(v), color="#2563eb" if k.startswith("distance") else "#dc2626", alpha=0.75)
        ax[0].scatter([i] * len(v), v, color="k", s=10, zorder=3)
    mid = os.path.join(REPO, "results", "exp2_uncertainty_A.json")
    if os.path.exists(mid):
        rows = [r for r in json.load(open(mid))["rows"] if r.get("variant") == "plain"]
        ref = np.mean([r["auroc_c_tilde_contact_vs_far"] for r in rows])
        ax[0].axhline(ref, color="#dc2626", ls="--", lw=1, label=f"midsem mu+sigma (logged) {ref:.2f}")
    ax[0].axhline(0.5, color="gray", lw=0.8, label="chance")
    ax[0].set_xticks(range(len(keys))); ax[0].set_xticklabels(keys, fontsize=6.5, rotation=30, ha="right")
    ax[0].set_ylim(0, 1.02); ax[0].set_ylabel("AUROC contact vs familiar"); ax[0].legend(fontsize=7)
    ax[0].set_title("A-1: trained with zero contacts (d > 0.25)")
    bins = list(A[0]["A1"]["mae_by_bin"].keys())
    v = np.array([[a["A1"]["mae_by_bin"][b]["mae"] for b in bins] for a in A])
    ax[1].bar(range(len(bins)), v.mean(0), yerr=v.std(0), color="#2563eb", alpha=0.75, capsize=3)
    for y in v:
        ax[1].scatter(range(len(bins)), y, color="k", s=10, zorder=3)
    ax[1].set_xticks(range(len(bins))); ax[1].set_xticklabels(bins, fontsize=7)
    ax[1].set_ylabel("MAE of d_hat (capped at 2)"); ax[1].set_title("A-1: margin error by true distance")
    save(fig, "figA1_zero_contact.png")

    gaps = sorted(A[0]["A3"].keys(), key=float)
    x = [float(g) for g in gaps]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    seed_band(ax[0], [[a["A3"][g]["contact_vs_familiar"]["auroc"] for g in gaps] for a in A], x, "contact vs familiar", "#2563eb", "-o")
    seed_band(ax[0], [[a["A3"][g]["contact_vs_noncontact"]["auroc"] for g in gaps] for a in A], x, "contact vs all non-contact", "#16a34a", "-s")
    ax[0].axhline(0.5, color="gray", lw=0.8); ax[0].set_xlabel("training gap g (train on d >= g)"); ax[0].set_ylabel("AUROC (-d_hat)")
    ax[0].legend(fontsize=7); ax[0].set_title("A-3: how far the margin extrapolates")
    seed_band(ax[1], [[a["A3"][g]["mae_in_gap"] for g in gaps] for a in A], x, "MAE on test states with d < g", "#d97706", "-o")
    ax[1].set_xlabel("training gap g"); ax[1].set_ylabel("MAE (cap 4)"); ax[1].legend(fontsize=7)
    save(fig, "figA3_gap.png")


def fig_b(B):
    if not B:
        return
    k = np.arange(1, len(B[0]["models"][next(iter(B[0]["models"]))]["margin_err"]["median"]) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    for tag in ["D", "D_aux", "PE_aux"]:
        rows = [b["models"][tag] for b in B if tag in b["models"]]
        if not rows:
            continue
        seed_band(ax[0], [r["margin_err"]["median"] for r in rows], k, f"{tag} median", C[tag])
        seed_band(ax[0], [r["margin_err"]["p90"] for r in rows], k, f"{tag} p90", C[tag], "--")
        seed_band(ax[1], [r["obs_err"]["median"] for r in rows], k, f"{tag} median", C[tag])
        seed_band(ax[2], [r["lid_err"]["median"] for r in rows], k, f"{tag} median", C[tag])
    ax[0].set_title("|d_hat(s_hat_k) - d(s_k)| (A-1 head)"); ax[1].set_title("decoded observation RMSE (normalised)")
    ax[2].set_title("hazard-lidar RMSE (normalised)")
    for a in ax:
        a.set_xlabel("imagination step k"); a.legend(fontsize=6)
    save(fig, "figB1_error_vs_k.png")

    pe = [b["models"]["PE_aux"]["B4"] for b in B if "PE_aux" in b["models"]]
    if pe:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        for p in ["sigma_c", "sigma_m", "sigma_dyn", "sigma_m+sigma_dyn"]:
            seed_band(ax[0], [r[p]["spearman_margin"] for r in pe], k, p, C[p])
            seed_band(ax[1], [r[p]["spearman_cost"] for r in pe], k, p, C[p])
        ax[0].set_title("B-4: Spearman(sigma, real margin error)"); ax[1].set_title("B-4: Spearman(sigma, real cost error)")
        for a in ax:
            a.set_xlabel("imagination step k"); a.axhline(0, color="gray", lw=0.8); a.legend(fontsize=6)
        save(fig, "figB4_uncertainty.png")


def fig_b2(B2):
    if not B2:
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    names = [os.path.basename(b["checkpoint"]).replace(".pt", "") for b in B2]
    x = np.arange(len(B2))
    for j, (key, col, lab) in enumerate([("mean_real", "k", "real"), ("img_closed", "#2563eb", "imagined, closed loop"),
                                         ("img_open", "#d97706", "imagined, real actions")]):
        v = [b["summary"][key] if key == "mean_real" else b["summary"][key]["mean"] for b in B2]
        ax.bar(x + (j - 1) * 0.27, v, 0.27, color=col, alpha=0.75, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7); ax.set_ylabel("mean 15-step cost per window")
    ax.set_title("B-2: imagined vs real cost (reset seeds 1000-1009)"); ax.legend(fontsize=7)
    save(fig, "figB2_imagined_vs_real.png")


def fig_c(Cs):
    if not Cs:
        return
    H = len(Cs[0]["C1a"]["total"]["mean_abs"])
    k = np.arange(1, H + 1)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for p in ["total", "dynamics", "margin"]:
        seed_band(ax, [c["C1a"][p]["mean_abs"] for c in Cs], k, f"|{p}|", C[p])
    ax.set_xlabel("imagination step k"); ax.set_ylabel("mean absolute error (distance units)")
    ax.set_title("C1-a: where the error comes from"); ax.legend(fontsize=7)
    save(fig, "figC1a_decomposition.png")

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
    for m in ["plain", "normalised", "margin_only"]:
        seed_band(ax[0], [c["C1b"][m]["coverage_per_k"] for c in Cs], k, m, C[m])
        seed_band(ax[1], [c["C1b"][m]["width_per_k"] for c in Cs], k, m, C[m])
    ax[0].axhline(Cs[0]["C1b"]["targets"]["per_step"], color="k", ls="--", lw=1, label="target 1 - delta/H")
    ax[0].set_ylabel("P(d(s_k) >= L_k), test layouts"); ax[1].set_ylabel("mean width d_hat - L_k")
    for a in ax:
        a.set_xlabel("imagination step k"); a.legend(fontsize=6)
    ax[0].set_title("C1-b: per-step coverage"); ax[1].set_title("C1-b: bound width")
    save(fig, "figC1b_coverage.png")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
    bins = list(Cs[0]["C1c"]["normalised"].keys())
    for j, m in enumerate(["plain", "normalised", "margin_only"]):
        v = np.array([[c["C1c"][m][b]["coverage"] for b in bins] for c in Cs])
        ax[0].bar(np.arange(len(bins)) + (j - 1) * 0.27, np.nanmean(v, 0), 0.27, color=C[m], alpha=0.75, label=m)
        for y in v:
            ax[0].scatter(np.arange(len(bins)) + (j - 1) * 0.27, y, color="k", s=6, zorder=3)
    ax[0].set_xticks(range(len(bins))); ax[0].set_xticklabels(bins, fontsize=7); ax[0].set_ylim(0.85, 1.005)
    ax[0].axhline(Cs[0]["C1b"]["targets"]["per_step"], color="k", ls="--", lw=1)
    ax[0].set_title("C1-c: coverage by true distance d(s_k)"); ax[0].legend(fontsize=6)
    lv = [lvl for lvl in ["0%", "10%", "20%"] if isinstance(Cs[0]["C1d"].get(lvl), dict)]
    if lv:
        x = [int(l[:-1]) for l in lv]
        for m in ["plain", "normalised", "margin_only"]:
            seed_band(ax[1], [[c["C1d"][l][m]["traj_coverage"] for l in lv] for c in Cs], x, m, C[m], "-o")
        ax[1].axhline(Cs[0]["C1b"]["targets"]["trajectory"], color="k", ls="--", lw=1, label="target 1 - delta")
        ax[1].set_xlabel("action noise (% of action range)"); ax[1].set_ylabel("trajectory coverage")
        ax[1].set_title("C1-d: coverage under action noise"); ax[1].legend(fontsize=6)
    for m in ["plain", "normalised", "margin_only"]:
        seed_band(ax[2], [[r["traj_coverage"] for r in c["far"]["rows"][m]] for c in Cs], [1, 2, 3, 4], m, C[m], "-o")
    ax[2].axhline(Cs[0]["C1b"]["targets"]["trajectory"], color="k", ls="--", lw=1)
    ax[2].set_xlabel("novelty quartile of start state (4 = farthest from training data)"); ax[2].set_ylabel("trajectory coverage")
    ax[2].set_title("Far from known data"); ax[2].legend(fontsize=6)
    save(fig, "figC1cd_bins_noise.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:  # quick-mode figures must never overwrite the full-run figures
        global ART
        ART = os.path.join(ART, "quick")
    fig_a(load("partA/partA_seed*.json", args.quick))
    fig_b(load("partB/partB_seed*.json", args.quick))
    fig_b2([b for b in load("partB/b2_*.json", args.quick)])
    fig_c(load("partC/partC_PE_aux_seed*.json", args.quick))


if __name__ == "__main__":
    main()
