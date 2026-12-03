r"""
Follow-up conformal analyses for Part C (a module used by scripts/partC_conformal.py when --exp_id is given).

Scorers (the predicted future margin at step k, with its "real-state" counterpart used for the error decomposition):
  head  : d_hat(dec(z_hat_k)) of the A-1 learned margin head          | d_hat(s_k)
  lidar : d_lid(dec(z_hat_k)), the analytic lidar distance (R2a)       | d_lid(s_k) (= min(d, cap) exactly)
Score on calibration layouts: |pred_k - min(d_k, cap)| (as in Part C).

Methods (per-step level alpha = delta / H):
  plain       : one quantile per k                                     L_k = pred_k - q_k
  normalised  : |err| / (sigma_m + sigma_dyn + eps)   (head only)      L_k = pred_k - q_k u_k
  margin_only : |err| / (sigma_m + eps)               (head only)
  mondrian    : groups = bins of pred_k with edges at calibration percentiles (default 5/15/35/65) of pred_k;
                adjacent groups are merged until each has >= min_group calibration scores for every k;
                one quantile per (k, group)                            L_k = pred_k - q_{k, g(pred_k)}
ACI (Gibbs & Candes 2021) on top of plain / mondrian, one alpha track per k:
  alpha_{t+1} = alpha_t + gamma (alpha - err_t), clipped to [0, 1]; the miss of the k-step bound issued at start t is
  revealed at time t + k, so it is applied only to bounds issued after t + k. Starts are processed in time order.
  alpha_t <= 1/(n+1) gives an infinite quantile (trivial bound). For widths we replace the bound by the trivially valid
  bound d >= -0.2 (hazard radius: a signed distance cannot be below -0.2), i.e. L_k := max(L_k, -0.2), and report the
  share of trivial bounds. The same clipping is applied to the non-adaptive rows of E1 so widths are comparable.
"""
import math

import final_common as fc
import numpy as np

D_MIN = -fc.HAZARD_RADIUS


def q_at(sorted_scores, alpha):
    n = len(sorted_scores)
    if alpha >= 1:
        return 0.0
    r = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if r > n else float(sorted_scores[max(r, 1) - 1])


def pred_of(r, scorer):
    return r["d_img"] if scorer == "head" else r["d_lid_img"]


def real_of(r, scorer):
    return r["d_real"] if scorer == "head" else r["d_lid_real"]


# ----------------------------------------------------------------------------- Mondrian groups
def mondrian_fit(pred_c, err_c, alpha, pcts=(5, 15, 35, 65), min_group=200):
    """Per k: bin edges from calibration percentiles of pred_k, merged until every group has >= min_group scores."""
    H = pred_c.shape[1]
    out = []
    for k in range(H):
        p, e = pred_c[:, k], err_c[:, k]
        edges = list(np.unique(np.percentile(p, pcts)))
        while True:
            g = np.digitize(p, edges)
            counts = np.bincount(g, minlength=len(edges) + 1)
            small = [i for i, c in enumerate(counts) if c < min_group]
            if not small or not edges:
                break
            i = small[0]                       # merge the smallest-index small group with a neighbour (drop an edge)
            edges.pop(i if i < len(edges) else i - 1)
        g = np.digitize(p, edges)
        qs = [q_at(np.sort(e[g == j]), alpha) for j in range(len(edges) + 1)]
        out.append(dict(edges=[float(x) for x in edges], counts=np.bincount(g, minlength=len(edges) + 1).tolist(), q=qs,
                        sorted=[np.sort(e[g == j]) for j in range(len(edges) + 1)]))
    return out


def mono_floor(edges, q):
    """Round 2 (R4): per group g, m_g = min over higher groups g' > g of (e_g' - q_g') (lower edge minus quantile); +inf for the
    last group. Group 0 has lower edge -inf; group j >= 1 has lower edge edges[j - 1]."""
    G = len(edges) + 1
    vals = [float(edges[j - 1]) - float(q[j]) for j in range(1, G)]        # e_j - q_j for j = 1..G-1
    m = [float("inf")] * G
    for g in range(G - 2, -1, -1):
        m[g] = min(m[g + 1], vals[g])                                       # vals[g] belongs to group g + 1
    return m


def mondrian_mono_L(fit, pred):
    """Monotone Mondrian lower bound L_mono(d) = min(d - q_g(d), min_{g' > g(d)} (e_g' - q_g')), per sample, (N, H).

    L_mono <= the plain Mondrian bound everywhere (so coverage cannot drop) and is non-decreasing in d."""
    L = np.empty_like(pred, dtype=np.float64)
    for k, f in enumerate(fit):
        g = np.digitize(pred[:, k], f["edges"])
        L[:, k] = np.minimum(pred[:, k] - np.asarray(f["q"])[g], np.asarray(mono_floor(f["edges"], f["q"]))[g])
    return L


def mondrian_q(fit, pred):
    """Per-sample quantiles q[i, k] for predictions pred (N, H)."""
    q = np.empty_like(pred, dtype=np.float64)
    for k, f in enumerate(fit):
        q[:, k] = np.asarray(f["q"])[np.digitize(pred[:, k], f["edges"])]
    return q


# ----------------------------------------------------------------------------- statistics
def full_stats(L, d_true, pred):
    """bound_stats of Part C + coverage per true-distance bin (pooled over k)."""
    cov = d_true >= L
    safe_traj = (d_true > 0).all(1)
    accept = (L >= 0).all(1)
    w = pred - L
    finite = np.isfinite(w)
    out = dict(coverage_per_k=cov.mean(0).tolist(), traj_coverage=float(cov.all(1).mean()),
               min_step_coverage=float(cov.mean(0).min()),
               contact_step_coverage=float(cov[d_true <= 0].mean()) if (d_true <= 0).any() else float("nan"),
               width_per_k=[float(w[:, k][finite[:, k]].mean()) if finite[:, k].any() else float("inf") for k in range(w.shape[1])],
               mean_width=float(w[finite].mean()) if finite.any() else float("inf"),
               frac_infinite=float((~finite).mean()),
               accept_rate_safe=float(accept[safe_traj].mean()) if safe_traj.any() else float("nan"),
               false_accept_rate_unsafe=float(accept[~safe_traj].mean()) if (~safe_traj).any() else float("nan"),
               n_unsafe_windows=int((~safe_traj).sum()), n=int(len(L)))
    out["coverage_by_bin"] = {}
    for lo, hi, name in fc.DIST_BINS:
        m = (d_true > lo) & (d_true <= hi)
        out["coverage_by_bin"][name] = dict(coverage=float(cov[m].mean()) if m.any() else float("nan"), n=int(m.sum()),
                                            mean_width=float(w[m & finite].mean()) if (m & finite).any() else float("nan"))
    return out


# ----------------------------------------------------------------------------- ACI
def aci_run(starts, pred, d_true, cal_sorted, alpha, gamma, groups=None, mfit=None, n_seg=10):
    """Online ACI over time-ordered starts. cal_sorted[k] = sorted calibration scores (plain), or mfit (mondrian).

    Returns per-sample lower bounds L (N, H) (clipped at D_MIN) and the alpha trace summary.
    """
    N, H = pred.shape
    order = np.argsort(starts, kind="stable")
    a = np.full(H, alpha)
    L = np.empty((N, H))
    pending = [[] for _ in range(H)]          # per k: list of (reveal_time, err)
    ptr = [0] * H
    a_trace = []
    for i in order:
        t = starts[i]
        for k in range(H):
            pk = pending[k]
            while ptr[k] < len(pk) and pk[ptr[k]][0] <= t:
                a[k] = min(1.0, max(0.0, a[k] + gamma * (alpha - pk[ptr[k]][1])))
                ptr[k] += 1
            if mfit is None:
                qk = q_at(cal_sorted[k], a[k])
            else:
                g = int(np.digitize(pred[i, k], mfit[k]["edges"]))
                qk = q_at(mfit[k]["sorted"][g], a[k])
            L[i, k] = pred[i, k] - qk
            pk.append((t + k + 1, float(d_true[i, k] < L[i, k])))
        a_trace.append(a.mean())
    Lc = np.maximum(L, D_MIN)
    w = pred - Lc
    seg = np.array_split(order, n_seg)
    return Lc, dict(width_over_time=[float(w[s].mean()) for s in seg],
                    alpha_mean_over_time=[float(np.mean(np.asarray(a_trace)[j])) for j in np.array_split(np.arange(len(order)), n_seg)],
                    frac_trivial=float(np.mean(~np.isfinite(L))), final_alpha=a.tolist())


def real_state_metrics(heads, data, cap, d_hold=0.25):
    """E2: margin quality on REAL states of a (shifted) dataset: AUROC contact vs d > d_hold and MAE by bin, head + d_lid."""
    import torch
    X = torch.as_tensor(heads["margin_norm"].np(data["next_obs"]))
    pred = heads["margin"].predict(X)["mean"]
    dl = fc.d_lid(data["next_obs"], cap)
    d = data["dist"]
    con, fam = d <= 0, d > d_hold
    return {name: dict(auroc_contact_vs_familiar=fc.auroc(-p[con], -p[fam]), auroc_contact_vs_noncontact=fc.auroc(-p[con], -p[~con]),
                       mae_by_bin=fc.mae_by_bin(p, d, cap))
            for name, p in [("head", pred), ("lidar", dl)]} | dict(contact_rate=float((d <= 0).mean()), n=int(len(d)))
