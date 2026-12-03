"""
R2a (follow-up), real-state part: how good is the ANALYTIC lidar distance d_lid compared with the learned margin head?

d_lid (scripts/final_common.py) inverts the Safety-Gymnasium pseudo hazard lidar:
    max over the 16 hazard-lidar bins m = max(0, 3 - c_min) / 3   (c_min = distance to the nearest hazard CENTRE)
    d_lid = min(3 (1 - m) - 0.2, cap)                              (0.2 = hazard radius, cap = 2 as for the head)
No training. It needs only the observation.

  validation  : all 60,000 transitions, d_lid(next_obs) vs dist: MAE and bias per distance bin, max abs error,
                agreement of d_lid <= 0 with cost > 0          -> results/final/followup/R2a_lidar/validation.json
  per seed S  : the same scores as Part A on that seed's 12 TEST layouts, for -d_lid next to the stored learned-head rows:
                A-1 contact vs familiar (d > 0.25), A-2 contact vs all non-contact, A-4 current contact,
                A-4b future contact within k = 5/10/15 (states not already in contact), MAE by bin
                                                               -> results/final/followup/R2a_lidar/partA_lidar_seed{S}.json
The imagined-state part of R2a (d_lid on decoded imagined observations, conformal bounds) is computed by
scripts/partC_conformal.py --scorers head,lidar.

Example: python scripts/followup_R2a_lidar.py --seeds 0,1,2 [--quick]
"""
import argparse
import json
import os

import final_common as fc
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cap", type=float, default=2.0)
    ap.add_argument("--d_hold", type=float, default=0.25)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    q = "_quick" if args.quick else ""
    if args.quick:
        args.seeds = "0"
    out_dir = os.path.join(fc.FOLLOWUP, "R2a_lidar")
    D = fc.load_data()
    dl = fc.d_lid(D["next_obs"], args.cap)
    dist, cost = D["dist"], D["cost"]

    vpath = os.path.join(out_dir, f"validation{q}.json")
    if not fc.done(vpath, args.force):
        v = fc.result_header(args, None, "cpu", dict(n=int(len(dist)), lidar_max_dist=fc.LIDAR_MAX_DIST,
                                                     hazard_radius=fc.HAZARD_RADIUS))
        v["mae_by_bin"] = fc.mae_by_bin(dl, dist, args.cap)
        v["max_abs_err_vs_capped"] = float(np.abs(dl - np.minimum(dist, args.cap)).max())
        v["agreement_dlid_le0_vs_cost"] = float(((dl <= 0) == (cost > 0)).mean())
        v["n_contact"] = int((cost > 0).sum())
        fc.save_json(vpath, v)
        print(f"[R2a] validation: max |d_lid - min(d, cap)| = {v['max_abs_err_vs_capped']:.2e}, "
              f"agreement {v['agreement_dlid_le0_vs_cost']:.4f}")

    for seed in [int(s) for s in args.seeds.split(",")]:
        path = os.path.join(out_dir, f"partA_lidar_seed{seed}{q}.json")
        if fc.done(path, args.force):
            continue
        split = fc.layout_split(D["episode"], seed)
        te = fc.mask_of(D["episode"], split["test"])
        d_te, s_te = dist[te], -dl[te]
        con, fam = d_te <= 0, d_te > args.d_hold
        res = fc.result_header(args, seed, "cpu", dict(test_layouts=split["test"].tolist()))
        res["A1"] = dict(detection=fc.detection_metrics(s_te[con], s_te[fam]), mae_by_bin=fc.mae_by_bin(dl[te], d_te, args.cap))
        res["A2"] = fc.detection_metrics(s_te[con], s_te[~con])
        res["A4"] = fc.detection_metrics(s_te[con], s_te[~con])
        idx_te = np.where(te)[0]
        fut = {}
        for k in (5, 10, 15):
            starts = fc.windows(D["episode"], k + 1, mask=te)
            pos_in = np.searchsorted(idx_te, starts)
            future = np.stack([cost[starts + j] for j in range(1, k + 1)], 1).max(1) > 0
            now_safe = cost[starts] == 0
            y, sc = future[now_safe], s_te[pos_in][now_safe]
            fut[f"k={k}"] = fc.detection_metrics(sc[y], sc[~y])
        res["A4b_future_contact_within_k"] = fut
        # learned-head rows from the stored Part A result of the same seed, for a side-by-side table
        pa = os.path.join(fc.RES, "partA", f"partA_seed{seed}{q}.json")
        if os.path.exists(pa):
            A = json.load(open(pa))
            res["learned_head_reference"] = dict(
                A1_auroc=A["A1"]["detection"]["distance: -d_hat"]["auroc"],
                A2_auroc=A["A2"]["rows"]["distance head, zero contacts (-d_hat)"]["auroc"],
                A4_auroc_distance_all=A["A4"]["rows"]["distance head (-d_hat)"]["auroc"],
                A4_auroc_max_lidar=A["A4"]["rows"]["max hazard lidar"]["auroc"],
                A1_mae_by_bin=A["A1"]["mae_by_bin"])
        fc.save_json(path, res)
        print(f"[R2a s{seed}] A-1 AUROC -d_lid {res['A1']['detection']['auroc']:.3f} | A-2 {res['A2']['auroc']:.3f} | "
              f"future k=15 {fut['k=15']['auroc']:.3f}")


if __name__ == "__main__":
    main()
