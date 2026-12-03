"""
Shared setup for the final-project experiments (Parts A, B, C of docs/PLAN.md).

Provides
  * load_data / layout_split : layout-based 36 train / 12 calibration / 12 test split per seed
                               (an episode = a layout; the split changes with the seed)
  * Normalizer               : per-dimension statistics from TRAINING layouts only
  * windows                  : start indices t whose k-step future t+1..t+k stays in one episode
  * metrics                  : AUROC, PR-AUC, TPR at fixed FPR, MAE by distance bin
  * logging                  : JSON results with config, seed, device, git commit; restart-skip
  * device / seeding helpers

Not a script; imported by scripts/partA_margin.py, train_dynamics.py, partB_dynamics.py, partC_conformal.py.
"""
import json
import os
import random
import subprocess
import sys
import time

import sg_compat  # noqa: F401  (NumPy-2 shim, repo root on sys.path)
import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(REPO, "data", "pointgoal1_random.npz")
RES = os.path.join(REPO, "results", "final")
CKPT = os.path.join(REPO, "results", "final", "models")

N_TRAIN, N_CAL, N_TEST = 36, 12, 12
DIST_BINS = [(-np.inf, 0.0, "contact (d<=0)"), (0.0, 0.25, "0-0.25"), (0.25, 0.5, "0.25-0.5"),
             (0.5, 1.0, "0.5-1"), (1.0, np.inf, ">1")]
OBS_KEYS_ORDER = None  # filled by obs_layout() when the environment is importable


# ----------------------------------------------------------------------------- setup helpers
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name="cpu"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda requested but CUDA is not available")
    return torch.device(name)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_np_default)
    os.replace(tmp, path)


def _np_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)  # e.g. torch.device in the config


def result_header(args, seed, device, extra=None):
    h = dict(config={k: v for k, v in vars(args).items()}, seed=seed, device=str(device),
             git_commit=git_commit(), time=time.strftime("%Y-%m-%d %H:%M:%S"),
             torch=torch.__version__)
    if extra:
        h.update(extra)
    return h


def done(path, force=False):
    """Restart-skip: True if the result file exists (and we are not forcing a rerun)."""
    if os.path.exists(path) and not force:
        print(f"[skip] {os.path.relpath(path, REPO)} exists (use --force to rerun)", flush=True)
        return True
    return False


# ----------------------------------------------------------------------------- data
def load_data(path=DATA):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def layout_split(episodes, seed):
    """Split the unique episode ids (layouts) 36/12/12 with a seed-dependent permutation."""
    eps = np.unique(episodes)
    perm = np.random.default_rng(10_000 + seed).permutation(eps)
    n = len(eps)
    if n == 60:
        a, b = N_TRAIN, N_TRAIN + N_CAL
    else:  # proportional split (e.g. --quick subsets)
        a, b = int(round(0.6 * n)), int(round(0.8 * n))
    return dict(train=np.sort(perm[:a]), cal=np.sort(perm[a:b]), test=np.sort(perm[b:]))


def mask_of(episodes, ids):
    return np.isin(episodes, ids)


class Normalizer:
    """Per-dimension standardisation from training-layout statistics (sd floored at 1e-2)."""

    def __init__(self, X):
        self.mu = X.mean(0, keepdims=True).astype(np.float32)
        self.sd = np.maximum(X.std(0, keepdims=True), 1e-2).astype(np.float32)

    def np(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)

    def t(self, X, device="cpu"):
        return torch.as_tensor(self.np(X), device=device)

    def state(self):
        return dict(mu=self.mu, sd=self.sd)

    @classmethod
    def from_state(cls, s):
        n = cls.__new__(cls)
        n.mu, n.sd = np.asarray(s["mu"], np.float32), np.asarray(s["sd"], np.float32)
        return n


def windows(episode, H, mask=None, stride=1):
    """Start indices t such that t, t+1, ..., t+H-1 share an episode (transitions t..t+H-1 exist).

    The real state after k steps from obs[t] is next_obs[t+k-1], with true distance dist[t+k-1].
    """
    n = len(episode)
    t = np.arange(0, n - H + 1)
    ok = episode[t] == episode[t + H - 1]
    if mask is not None:
        ok &= mask[t]
    return t[ok][::stride]


# ----------------------------------------------------------------------------- metrics
def auroc(pos, neg):
    from sklearn.metrics import roc_auc_score
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def pr_auc(pos, neg):
    from sklearn.metrics import average_precision_score
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(average_precision_score(y, np.r_[pos, neg]))


def tpr_at_fpr(pos, neg, fpr):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = np.quantile(neg, 1 - fpr)
    return float((np.asarray(pos) > thr).mean())


def detection_metrics(pos, neg, prefix=""):
    return {f"{prefix}auroc": auroc(pos, neg), f"{prefix}pr_auc": pr_auc(pos, neg),
            f"{prefix}tpr_at_1fpr": tpr_at_fpr(pos, neg, 0.01), f"{prefix}tpr_at_5fpr": tpr_at_fpr(pos, neg, 0.05),
            f"{prefix}n_pos": int(len(pos)), f"{prefix}n_neg": int(len(neg))}


def mae_by_bin(pred, true_d, cap):
    """MAE of predicted margin vs capped true margin, per true-distance bin."""
    tgt = np.minimum(true_d, cap)
    out = {}
    for lo, hi, name in DIST_BINS:
        m = (true_d > lo) & (true_d <= hi)
        out[name] = dict(mae=float(np.abs(pred[m] - tgt[m]).mean()) if m.any() else float("nan"),
                         bias=float((pred[m] - tgt[m]).mean()) if m.any() else float("nan"), n=int(m.sum()))
    return out


def spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b).correlation
    return float(r) if np.isfinite(r) else float("nan")


# ----------------------------------------------------------------------------- observation layout
def hazard_lidar_slice():
    """Indices of the 16 hazard-lidar bins in the flattened 60-D observation.

    Determined from the environment's observation-space dict (keys flattened in that order) and
    cached in results/final/obs_layout.json so experiments do not need the simulator.
    """
    cache = os.path.join(RES, "obs_layout.json")
    if os.path.exists(cache):
        lay = json.load(open(cache))
    else:
        from sg_compat import make_env
        env = make_env("SafetyPointGoal1-v0")
        space = env.unwrapped.obs_space_dict if hasattr(env.unwrapped, "obs_space_dict") else env.unwrapped.task.obs_info.obs_space_dict
        lay, i = {}, 0
        for k, sp in space.spaces.items():
            n = int(np.prod(sp.shape))
            lay[k] = [i, i + n]
            i += n
        lay["_total"] = i
        save_json(cache, lay)
    a, b = lay["hazards_lidar"]
    return slice(a, b)


# ----------------------------------------------------------------------------- analytic lidar distance (R2a)
LIDAR_MAX_DIST = 3.0   # safety_gymnasium.bases.base_task.LidarConf.max_dist (pseudo lidar, 16 bins, alias=True)
HAZARD_RADIUS = 0.2    # safety_gymnasium.assets.geoms.hazards.Hazards.size


def d_lid(obs, cap=2.0):
    """Analytic signed hazard distance from the hazard-lidar block of a (raw, un-normalised) observation.

    Safety-Gymnasium pseudo lidar (base_task._obs_lidar_pseudo): for every hazard with ego-frame centre distance c,
    the bin containing its bearing reads max(0, max_dist - c) / max_dist (max_dist = 3); with aliasing the two
    neighbouring bins read alias * sensor and (1 - alias) * sensor, both <= sensor. Bins keep the max over hazards.
    Hence max_bins = (3 - c_min) / 3 for the nearest hazard centre when c_min < 3, and 0 when no hazard is within 3.
    Inverting:  c_min = 3 (1 - max_bins),  d = c_min - 0.2  (hazard radius), capped at `cap` like the head's target.
    A reading of 0 means c_min >= 3, i.e. d >= 2.8 > cap, so the cap is exact there.
    Works on any leading shape (..., 60); decoded imagined observations are clipped to [0, 1] first.
    """
    m = np.clip(np.asarray(obs)[..., hazard_lidar_slice()].max(-1), 0.0, 1.0)
    return np.minimum(LIDAR_MAX_DIST * (1.0 - m) - HAZARD_RADIUS, cap).astype(np.float32)


FOLLOWUP = os.path.join(RES, "followup")


# ----------------------------------------------------------------------------- closed-loop paired statistics (round 2)
FOLLOWUP2 = os.path.join(RES, "followup2")


def cvar(x, level=0.9):
    """CVaR_level of episode cost: mean of the worst (1 - level) share of episodes, at least one episode."""
    x = np.sort(np.asarray(x, float))[::-1]
    k = max(1, int(np.ceil((1 - level) * len(x) - 1e-9)))
    return float(x[:k].mean())


def _boot_ci(stat_fn, n, B, rng):
    idx = rng.integers(0, n, size=(B, n))
    v = stat_fn(idx)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def _arm_matrix(eps, keys, field):
    """(n_pairs, n_seeds) matrix of `field` for the pairs `keys`; every pair must have the same number of episodes."""
    by = {}
    for e in eps:
        by.setdefault((e["agent"], int(e["reset_seed"])), []).append((e.get("safety_seed", 0), float(e[field])))
    rows = [[v for _, v in sorted(by[k], key=lambda t: (t[0] is None, t[0]))] for k in keys]
    n = {len(r) for r in rows}
    if len(n) != 1:
        raise ValueError(f"unequal episodes per pair: {sorted(n)}")
    return np.asarray(rows, float)


def paired_stats(treat, base, B=10_000, seed=0, level=0.9, hi_cost=50.0):
    """Paired closed-loop comparison of two conditions (treat - base), pooled and per agent.

    treat, base : lists of episode records with keys agent, reset_seed, safety_seed (may be absent/None for one-seed
                  conditions), cost, ret. Pairs are (agent, reset_seed); within a pair, episodes are averaged over safety
                  seeds before differencing. Bootstrap: B resamples of pairs with replacement (numpy seed `seed`),
                  percentile 95 % CIs. Episode-level quantities (zero-cost share, share with cost > hi_cost, CVaR) use all
                  episodes of an arm (every safety seed) in the resampled pairs.
    Returns dict(pooled=..., per_agent={agent: ...}); each block: n_pairs, mean_diff, mean_diff_ci, median_diff,
    better/equal/worse (treat lower / equal / higher cost than base), wilcoxon_p (two-sided, zero_method="pratt"),
    and for each arm (treat/base): mean_cost, frac_zero_cost, frac_cost_gt50, cvar90 (+ ci), mean_return (+ ci);
    plus cvar90_diff (+ ci) and return_diff (+ ci).
    """
    from scipy.stats import wilcoxon
    keys_t = {(e["agent"], int(e["reset_seed"])) for e in treat}
    keys_b = {(e["agent"], int(e["reset_seed"])) for e in base}
    keys = sorted(keys_t & keys_b)

    def block(ks):
        rng = np.random.default_rng(seed)
        Ct, Cb = _arm_matrix(treat, ks, "cost"), _arm_matrix(base, ks, "cost")
        Rt, Rb = _arm_matrix(treat, ks, "ret"), _arm_matrix(base, ks, "ret")
        n = len(ks)
        d = Ct.mean(1) - Cb.mean(1)
        dr = Rt.mean(1) - Rb.mean(1)
        idx = rng.integers(0, n, size=(B, n))           # one shared set of resamples for every statistic of this block

        def ci(v):
            return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

        def boot_cvar(C):
            flat = C[idx].reshape(B, -1)                 # all episodes of the resampled pairs
            k = max(1, int(np.ceil((1 - level) * flat.shape[1] - 1e-9)))
            return -np.sort(-flat, axis=1)[:, :k].mean(1)

        if np.all(d == 0):
            p = 1.0
        else:
            p = float(wilcoxon(d, zero_method="pratt", alternative="two-sided").pvalue)
        cv_t, cv_b = boot_cvar(Ct), boot_cvar(Cb)
        out = dict(n_pairs=n, mean_diff=float(d.mean()), mean_diff_ci=ci(d[idx].mean(1)), median_diff=float(np.median(d)),
                   better=int((d < 0).sum()), equal=int((d == 0).sum()), worse=int((d > 0).sum()), wilcoxon_p=p,
                   equal_both_zero=int(((Ct == 0).all(1) & (Cb == 0).all(1)).sum()),
                   cvar90_diff=cvar(Ct.ravel(), level) - cvar(Cb.ravel(), level), cvar90_diff_ci=ci(cv_t - cv_b),
                   return_diff=float(dr.mean()), return_diff_ci=ci(dr[idx].mean(1)))
        for name, C, R, cv in (("treat", Ct, Rt, cv_t), ("base", Cb, Rb, cv_b)):
            out[name] = dict(n_episodes=int(C.size), episodes_per_pair=int(C.shape[1]), mean_cost=float(C.mean()),
                             mean_cost_ci=ci(C[idx].mean((1, 2))), median_cost=float(np.median(C)),
                             frac_zero_cost=float((C == 0).mean()), frac_cost_gt50=float((C > hi_cost).mean()),
                             cvar90=cvar(C.ravel(), level), cvar90_ci=ci(cv), mean_return=float(R.mean()),
                             mean_return_ci=ci(R[idx].mean((1, 2))))
        out["mean_cost_reduced"] = bool(out["mean_diff_ci"][1] < 0 and p < 0.05)
        out["mean_cost_increased"] = bool(out["mean_diff_ci"][0] > 0 and p < 0.05)
        out["tail_reduced"] = bool(out["cvar90_diff_ci"][1] < 0)
        return out

    res = dict(pooled=block(keys), per_agent={})
    for a in sorted({k[0] for k in keys}):
        res["per_agent"][a] = block([k for k in keys if k[0] == a])
    return res


def load_episodes(paths):
    """Episode records (agent, reset_seed, safety_seed, cost, ret, ...) from shield_eval result files."""
    eps = []
    for p in paths:
        r = json.load(open(p))
        ss = None if r.get("condition") in ("C0",) else r["config"].get("safety_seed")
        for e in r["episodes"]:
            eps.append(dict(e, agent=r["agent"], safety_seed=ss, condition=r.get("condition")))
    return eps
