"""
Part B: dynamics. How does imagined error grow with horizon, does a probabilistic ensemble reduce it,
and which uncertainty (cost-head sigma_c or dynamics sigma_dyn) sees real safety errors along rollouts?

  B-1  error vs k = 1..15 for the deterministic model D (midsem architecture) and D + aux distance loss:
       latent error, decoded-observation RMSE, hazard-lidar RMSE, margin error |d_hat(s_hat_k) - d(s_k)|
       (median and 90th percentile), from real start states on TEST layouts under the logged actions.
  B-3  the same for the PETS-style probabilistic ensemble (PE + aux), plus calibration of its uncertainty:
       share of latent dims within 2 predicted std, Spearman(latent sigma, latent error).
  B-4  For each model and each k: sigma_c (binary cost-ensemble disagreement on the imagined state),
       sigma_dyn (member disagreement in predicted margin), sigma_m (margin-head disagreement) as predictors of
       the real margin error and real cost error: Spearman rho and AUROC for "large error"
       (margin error > 0.25; cost error > 0.5).

Inputs : results/final/models/heads_seed{S}.pt (from partA_margin.py),
         results/final/models/dyn_{D,D_aux,PE_aux}_seed{S}.pt (from train_dynamics.py)
Outputs: results/final/partB/partB_seed{S}.json
Example: python scripts/partB_dynamics.py --seed 0 [--quick]
Follow-up (E3; defaults reproduce the stored results): --horizon H (alias of --H). A non-default horizon, or --exp_id,
writes results/final/followup/<exp_id, default E3_horizon>/partB_seed{S}_H{H}[_{models}].json instead.
  python scripts/partB_dynamics.py --seed 0 --horizon 50 --models D,D_aux,PE_aux
"""
import argparse
import os

import final_common as fc
import numpy as np
import torch

from rollout_eval import evaluate, load_heads
from train_dynamics import load_model

MODELS = ["D", "D_aux", "PE_aux"]


def per_k(x, fn):
    return [float(fn(x[:, k])) for k in range(x.shape[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--H", type=int, default=15)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--margin_thr", type=float, default=0.25)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--exp_id", default=None)
    ap.add_argument("--out_path", default=None)
    args = ap.parse_args()
    if args.horizon is not None:
        args.H = args.horizon
    if args.quick:
        args.stride = 20
    torch.set_num_threads(1)
    fc.set_seed(args.seed)
    dev = fc.get_device(args.device)
    q = "_quick" if args.quick else ""
    out_path = os.path.join(fc.RES, "partB", f"partB_seed{args.seed}{q}.json")
    if args.H != 15 or args.exp_id:
        mtag = "" if args.models == ",".join(MODELS) else "_" + args.models.replace(",", "+")
        out_path = os.path.join(fc.FOLLOWUP, args.exp_id or "E3_horizon", f"partB_seed{args.seed}_H{args.H}{mtag}{q}.json")
    if args.out_path:
        out_path = args.out_path
    if fc.done(out_path, args.force):
        return

    D = fc.load_data()
    heads = load_heads(args.seed, args.quick)
    split = fc.layout_split(D["episode"], args.seed)
    assert all(np.array_equal(split[k], heads["split"][k]) for k in split), "split mismatch between Part A and B"
    te = fc.mask_of(D["episode"], split["test"])
    starts = fc.windows(D["episode"], args.H, mask=te, stride=args.stride)
    cap = heads["cap"]
    res = fc.result_header(args, args.seed, dev, dict(n_starts=int(len(starts)), test_layouts=split["test"].tolist()))
    res["models"] = {}
    for tag in args.models.split(","):
        path = os.path.join(fc.CKPT, f"dyn_{tag}{q}_seed{args.seed}.pt")
        if not os.path.exists(path):
            print(f"   [missing] {path}; skipping {tag}", flush=True)
            continue
        model, dn, ck = load_model(path, dev)
        R = evaluate(model, dn, heads, D, starts, H=args.H, device=dev)
        d_cap = np.minimum(R["d_true"], cap)
        e_m = np.abs(R["d_img"] - d_cap)                   # total margin error at step k
        e_c = np.abs(R["c_img"] - R["c_true"])             # real cost error
        r = dict(train_seconds=ck.get("train_seconds"), members=int(model.M))
        for name, x in [("lat_err", R["lat_err"]), ("obs_err", R["obs_err"]), ("lid_err", R["lid_err"]), ("margin_err", e_m)]:
            r[name] = dict(median=per_k(x, np.median), p90=per_k(x, lambda v: np.quantile(v, 0.9)), mean=per_k(x, np.mean))
        r["img_cost_mean"] = per_k(R["c_img"], np.mean)
        r["real_cost_mean"] = per_k(R["c_true"], np.mean)
        if model.M > 1:
            r["calibration"] = dict(lat_sig_mean=per_k(R["lat_sig"], np.mean), ale_sig_mean=per_k(R["ale_sig"], np.mean),
                                    lat_cov2_mean=per_k(R["lat_cov2"], np.mean),
                                    spearman_latsig_laterr=[fc.spearman(R["lat_sig"][:, k], R["lat_err"][:, k]) for k in range(args.H)])
        # B-4: which uncertainty predicts which real error, per horizon step
        b4 = {}
        preds = {"sigma_c": R["sig_c"], "sigma_m": R["sig_m"]}
        if model.M > 1:
            preds["sigma_dyn"] = R["sig_dyn"]
            preds["sigma_m+sigma_dyn"] = R["sig_m"] + R["sig_dyn"]
        # decomposition of the margin error (C1-a style): which uncertainty sees which part?
        e_dyn = np.abs(R["d_img"] - R["d_real"])           # dynamics part |d_hat(s_hat_k) - d_hat(s_k)|
        e_mar = np.abs(R["d_real"] - d_cap)                # margin part   |d_hat(s_k) - d_cap(s_k)|
        far = R["d_true"] > 0.5                            # away from hazards: removes the proximity confound
        for pname, P in preds.items():
            rows = dict(spearman_margin=[], auroc_margin=[], spearman_cost=[], auroc_cost=[],
                        spearman_dyn_part=[], spearman_margin_part=[], spearman_margin_far=[], spearman_dyn_part_far=[],
                        auroc_dyn_part_top10=[])
            for k in range(args.H):
                bm, bc = e_m[:, k] > args.margin_thr, e_c[:, k] > 0.5
                rows["spearman_margin"].append(fc.spearman(P[:, k], e_m[:, k]))
                rows["auroc_margin"].append(fc.auroc(P[bm, k], P[~bm, k]))
                rows["spearman_cost"].append(fc.spearman(P[:, k], e_c[:, k]))
                rows["auroc_cost"].append(fc.auroc(P[bc, k], P[~bc, k]))
                rows["spearman_dyn_part"].append(fc.spearman(P[:, k], e_dyn[:, k]))
                rows["spearman_margin_part"].append(fc.spearman(P[:, k], e_mar[:, k]))
                f = far[:, k]
                rows["spearman_margin_far"].append(fc.spearman(P[f, k], e_m[f, k]))
                rows["spearman_dyn_part_far"].append(fc.spearman(P[f, k], e_dyn[f, k]))
                top = e_dyn[:, k] > np.quantile(e_dyn[:, k], 0.9)
                rows["auroc_dyn_part_top10"].append(fc.auroc(P[top, k], P[~top, k]))
            b4[pname] = rows
        b4["mean_dyn_part"] = per_k(e_dyn, np.mean)
        b4["mean_margin_part"] = per_k(e_mar, np.mean)
        b4["frac_large_margin_err"] = per_k(e_m > args.margin_thr, np.mean)
        b4["frac_large_cost_err"] = per_k(e_c > 0.5, np.mean)
        r["B4"] = b4
        res["models"][tag] = r
        print(f"[B s{args.seed}] {tag:<7} margin err median k=1 {r['margin_err']['median'][0]:.3f} k=15 "
              f"{r['margin_err']['median'][-1]:.3f} | obs RMSE k=1 {r['obs_err']['median'][0]:.3f} k=15 {r['obs_err']['median'][-1]:.3f}",
              flush=True)
    fc.save_json(out_path, res)
    print(f"[B s{args.seed}] saved -> {os.path.relpath(out_path, fc.REPO)}", flush=True)


if __name__ == "__main__":
    main()
