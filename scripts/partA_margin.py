"""
Part A: unseen hazards. Does a signed-distance margin anticipate hazards that binary labels cannot?

Experiments (docs/PLAN.md, Part A), all on a layout split 36 train / 12 cal / 12 test for this seed:
  A-1  Zero-contact test. Train on TRAIN-layout states with d > 0.25 only (no contacts).
       5-head distance ensemble (cap 2, Huber) vs the midsem-style 5-head binary ensemble on the same data.
       Score TEST-layout contact (d <= 0) vs familiar (d > 0.25) states:
       distance head by -d_hat (and -(d_hat - sigma_m), and sigma_m); binary head by mu, mu+sigma, sigma.
       Also MAE of d_hat by true-distance bin.
  A-2  Label vs data. Binary head trained on ALL train layouts (~1k contacts) vs the A-1 distance head
       (zero contacts); contact vs all non-contact test states.
  A-3  Distance gap. Distance heads trained only on d >= g, g in {0.25, 0.5, 1, 2} (cap 4 for all gaps,
       because with cap 2 the g = 2 head would see a constant target). AUROC and MAE vs gap.
  A-4  Current-contact detection: binary head vs distance head (both trained with contacts) vs max
       hazard-lidar, on all test states. A-4b: the same current-state scores for FUTURE contact within
       k = 5/10/15 steps (motivates the reframing to future margins).
  A-5  SNGP-style distance-aware sigma vs ensemble sigma (A-1 data) as predictors of novelty
       (contact vs familiar) and of margin error.

Inputs : data/pointgoal1_random.npz
Outputs: results/final/partA/partA_seed{S}.json (config, seed, device, raw metrics)
         results/final/models/heads_seed{S}.pt (A-1 distance head, binary-all head, normalisers) for Parts B/C
Follow-up flags (defaults reproduce the results above exactly):
  --drop_obs {none,hazard_lidar}  remove the 16 hazard-lidar inputs from every head (R2b input ablation)
  --only_obs {all,hazard_lidar}   use only the 16 hazard-lidar inputs (R2b)
  --exps A1,A2,...                run a subset of the experiments (default: all)
  --out_path P / --no_save_heads  write the JSON elsewhere / do not write heads_seed{S}.pt
  Any non-default input flag writes to results/final/followup/R2b_ablation/partA_seed{S}_{variant}.json and never
  saves heads, so Part B/C inputs cannot be overwritten.
Example: python scripts/partA_margin.py --seed 0            (full)
         python scripts/partA_margin.py --seed 0 --quick    (smoke-size)
"""
import argparse
import os
import time

import final_common as fc
import numpy as np
import torch

from models.margin_head import SafetyEnsemble, SNGPHead


def train_head(X, y, target, cap, args, seed, tag):
    t0 = time.time()
    torch.manual_seed(seed)
    h = SafetyEnsemble(X.shape[1], K=args.K, hidden=args.hidden, layers=2, target=target, cap=cap)
    h.fit(torch.as_tensor(X), torch.as_tensor(y), steps=args.steps, batch=args.batch, lr=args.lr,
          bootstrap=True, seed=seed, device=args.dev)
    print(f"   trained {tag:<28} n={len(X):>6}  contacts={int((y <= 0).sum()) if target == 'distance' else int(y.sum()):>5}"
          f"  {time.time() - t0:.0f}s", flush=True)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d_hold", type=float, default=0.25)
    ap.add_argument("--cap", type=float, default=2.0)
    ap.add_argument("--gaps", default="0.25,0.5,1,2")
    ap.add_argument("--gap_cap", type=float, default=4.0)
    ap.add_argument("--skip_sngp", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--drop_obs", choices=["none", "hazard_lidar"], default="none")
    ap.add_argument("--only_obs", choices=["all", "hazard_lidar"], default="all")
    ap.add_argument("--exps", default="A1,A2,A3,A4,A5")
    ap.add_argument("--out_path", default=None)
    ap.add_argument("--no_save_heads", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.steps = 300
    exps = set(args.exps.split(","))
    variant = "all" if (args.drop_obs == "none" and args.only_obs == "all") else (
        "no_hazard_lidar" if args.drop_obs == "hazard_lidar" else "only_hazard_lidar")
    if args.drop_obs != "none" and args.only_obs != "all":
        ap.error("use at most one of --drop_obs / --only_obs")
    torch.set_num_threads(1)
    fc.set_seed(args.seed)
    args.dev = fc.get_device(args.device)
    tagq = "_quick" if args.quick else ""
    out_path = os.path.join(fc.RES, "partA", f"partA_seed{args.seed}{tagq}.json")
    if variant != "all":
        out_path = os.path.join(fc.FOLLOWUP, "R2b_ablation", f"partA_seed{args.seed}_{variant}{tagq}.json")
        args.no_save_heads = True
    if args.out_path:
        out_path = args.out_path
    if fc.done(out_path, args.force):
        return

    D = fc.load_data()
    split = fc.layout_split(D["episode"], args.seed)
    tr, te = fc.mask_of(D["episode"], split["train"]), fc.mask_of(D["episode"], split["test"])
    Xn, dist, cost = D["next_obs"], D["dist"], D["cost"]  # heads read the NEXT state
    hz = fc.hazard_lidar_slice()
    lid_all = Xn[:, hz].max(1)                           # A-4 sensor score (always from the full observation)
    if variant == "no_hazard_lidar":
        Xn = np.delete(Xn, np.arange(hz.start, hz.stop), axis=1)
    elif variant == "only_hazard_lidar":
        Xn = np.ascontiguousarray(Xn[:, hz])
    res = fc.result_header(args, args.seed, args.dev, dict(split={k: v.tolist() for k, v in split.items()}))
    print(f"[A seed {args.seed}] train layouts {len(split['train'])}, test layouts {len(split['test'])}", flush=True)

    d_te, c_te = dist[te], cost[te]
    con, fam = d_te <= 0, d_te > args.d_hold

    # ---------------- A-1: zero-contact training data ----------------
    keep = tr & (dist > args.d_hold)
    nz = fc.Normalizer(Xn[keep])
    Xk, Xte = nz.np(Xn[keep]), nz.t(Xn[te])
    h_dist0 = train_head(Xk, dist[keep], "distance", args.cap, args, args.seed, "A1 distance (d>0.25)")
    h_bin0 = train_head(Xk, cost[keep], "binary", args.cap, args, args.seed, "A1 binary (d>0.25)")
    pd_, pb = h_dist0.predict(Xte), h_bin0.predict(Xte)
    a1 = dict(n_train=int(keep.sum()), train_contacts=int(cost[keep].sum()), n_contact_test=int(con.sum()),
              n_familiar_test=int(fam.sum()))
    scores = {"distance: -d_hat": -pd_["mean"], "distance: -(d_hat - sigma_m)": -(pd_["mean"] - pd_["std"]),
              "distance: sigma_m": pd_["std"], "binary: mu": pb["mean"], "binary: mu+sigma": pb["mean"] + pb["std"],
              "binary: sigma": pb["std"], "binary: mean logit": pb["mean_logit"]}
    a1["detection"] = {k: fc.detection_metrics(v[con], v[fam]) for k, v in scores.items()}
    a1["mae_by_bin"] = fc.mae_by_bin(pd_["mean"], d_te, args.cap)
    a1["mean_d_hat_by_bin"] = {name: float(pd_["mean"][(d_te > lo) & (d_te <= hi)].mean())
                               for lo, hi, name in fc.DIST_BINS if ((d_te > lo) & (d_te <= hi)).any()}
    a1["mean_sigma_m_by_bin"] = {name: float(pd_["std"][(d_te > lo) & (d_te <= hi)].mean())
                                 for lo, hi, name in fc.DIST_BINS if ((d_te > lo) & (d_te <= hi)).any()}
    a1["frac_contacts_flagged_d_hat_le_0"] = float((pd_["mean"][con] <= 0).mean()) if con.any() else float("nan")
    a1["frac_contacts_flagged_d_hat_le_0.25"] = float((pd_["mean"][con] <= 0.25).mean()) if con.any() else float("nan")
    res["A1"] = a1
    print(f"   A-1 AUROC  -d_hat {a1['detection']['distance: -d_hat']['auroc']:.3f} | binary mu "
          f"{a1['detection']['binary: mu']['auroc']:.3f} | binary mu+sigma {a1['detection']['binary: mu+sigma']['auroc']:.3f}",
          flush=True)

    # ---------------- A-2 / A-4: heads trained on ALL train layouts (with contacts) ----------------
    na = fc.Normalizer(Xn[tr])
    Xa, Xte_a = na.np(Xn[tr]), na.t(Xn[te])
    h_bin_all = train_head(Xa, cost[tr], "binary", args.cap, args, args.seed + 100, "binary (all, with contacts)")
    h_dist_all = train_head(Xa, dist[tr], "distance", args.cap, args, args.seed + 200, "distance (all, with contacts)")
    pba, pda = h_bin_all.predict(Xte_a), h_dist_all.predict(Xte_a)
    nonc = ~con
    res["A2"] = dict(
        train_contacts_binary=int(cost[tr].sum()), train_contacts_distance_zero=0,
        rows={"binary head, ~1k contacts (mu)": fc.detection_metrics(pba["mean"][con], pba["mean"][nonc]),
              "distance head, zero contacts (-d_hat)": fc.detection_metrics(-pd_["mean"][con], -pd_["mean"][nonc]),
              "binary head, zero contacts (mu)": fc.detection_metrics(pb["mean"][con], pb["mean"][nonc]),
              "distance head, ~1k contacts (-d_hat)": fc.detection_metrics(-pda["mean"][con], -pda["mean"][nonc])})
    lid = lid_all[te]
    res["A4"] = dict(rows={"binary head (mu)": fc.detection_metrics(pba["mean"][con], pba["mean"][nonc]),
                           "distance head (-d_hat)": fc.detection_metrics(-pda["mean"][con], -pda["mean"][nonc]),
                           "max hazard lidar": fc.detection_metrics(lid[con], lid[nonc])},
                     mae_by_bin_distance_all=fc.mae_by_bin(pda["mean"], d_te, args.cap))
    # A-4b: current-state scores vs contact within the next k steps (from the current next_obs)
    ep_te, idx_te = D["episode"][te], np.where(te)[0]
    fut = {}
    for k in (5, 10, 15):
        starts = fc.windows(D["episode"], k + 1, mask=te)        # transitions s..s+k in one episode
        pos_in = np.searchsorted(idx_te, starts)                  # row of transition s inside the test arrays
        future = np.stack([cost[starts + j] for j in range(1, k + 1)], 1).max(1) > 0
        now_safe = cost[starts] == 0                              # only states not already in contact
        y = future[now_safe]
        rows = {}
        for name, sc in [("max hazard lidar", lid), ("binary head (mu)", pba["mean"]), ("distance head (-d_hat)", -pda["mean"])]:
            s = sc[pos_in][now_safe]
            rows[name] = fc.detection_metrics(s[y], s[~y])
        fut[f"k={k}"] = rows
    del ep_te
    res["A4"]["future_contact_within_k"] = fut
    print(f"   A-2 AUROC binary(1k contacts) {res['A2']['rows']['binary head, ~1k contacts (mu)']['auroc']:.3f} | "
          f"distance(0 contacts) {res['A2']['rows']['distance head, zero contacts (-d_hat)']['auroc']:.3f} | "
          f"A-4 lidar {res['A4']['rows']['max hazard lidar']['auroc']:.3f}", flush=True)

    # ---------------- A-3: distance gap ----------------
    a3 = {}
    for g in [] if "A3" not in exps else [float(x) for x in args.gaps.split(",")]:
        kg = tr & (dist >= g)
        ng = fc.Normalizer(Xn[kg])
        hg = train_head(ng.np(Xn[kg]), dist[kg], "distance", args.gap_cap, args, args.seed + 300, f"A3 gap {g:g} (cap {args.gap_cap:g})")
        p = hg.predict(ng.t(Xn[te]))
        famg = d_te > g
        a3[f"{g:g}"] = dict(gap=g, n_train=int(kg.sum()),
                            contact_vs_familiar=fc.detection_metrics(-p["mean"][con], -p["mean"][famg]),
                            contact_vs_noncontact=fc.detection_metrics(-p["mean"][con], -p["mean"][nonc]),
                            mae_by_bin=fc.mae_by_bin(p["mean"], d_te, args.gap_cap),
                            mae_in_gap=float(np.abs(p["mean"] - np.minimum(d_te, args.gap_cap))[(d_te < g)].mean()),
                            mean_d_hat_at_contact=float(p["mean"][con].mean()) if con.any() else float("nan"))
        print(f"   A-3 gap {g:g}: AUROC contact vs familiar {a3[f'{g:g}']['contact_vs_familiar']['auroc']:.3f}, "
              f"MAE in gap {a3[f'{g:g}']['mae_in_gap']:.3f}", flush=True)
    if "A3" in exps:
        res["A3"] = a3

    # ---------------- A-5: SNGP-style sigma vs ensemble sigma ----------------
    if not args.skip_sngp and "A5" in exps:
        t0 = time.time()
        torch.manual_seed(args.seed)
        sg = SNGPHead(Xk.shape[1], hidden=args.hidden, cap=args.cap)
        sg.fit(torch.as_tensor(Xk), torch.as_tensor(dist[keep]), steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed)
        ps = sg.predict(Xte)
        print(f"   trained A5 SNGP head  {time.time() - t0:.0f}s", flush=True)
        tgt = np.minimum(d_te, args.cap)
        a5 = {}
        for name, mean, sd in [("ensemble", pd_["mean"], pd_["std"]), ("SNGP", ps["mean"], ps["std"])]:
            err = np.abs(mean - tgt)
            big = err > 0.25
            a5[name] = dict(novelty_sigma=fc.detection_metrics(sd[con], sd[fam]),
                            detection_neg_mean=fc.detection_metrics(-mean[con], -mean[fam]),
                            error_auroc_sigma=fc.auroc(sd[big], sd[~big]), error_spearman=fc.spearman(sd, err),
                            frac_big_error=float(big.mean()), mean_sigma_familiar=float(sd[fam].mean()),
                            mean_sigma_contact=float(sd[con].mean()) if con.any() else float("nan"))
        res["A5"] = a5
        print(f"   A-5 sigma->error AUROC ensemble {a5['ensemble']['error_auroc_sigma']:.3f} | SNGP {a5['SNGP']['error_auroc_sigma']:.3f}",
              flush=True)

    # ---------------- save heads for Parts B/C ----------------
    if args.no_save_heads:
        fc.save_json(out_path, res)
        print(f"[A seed {args.seed}] saved -> {out_path} (heads not saved)", flush=True)
        return
    os.makedirs(fc.CKPT, exist_ok=True)
    torch.save(dict(margin=h_dist0.state_dict(), margin_norm=nz.state(), margin_cfg=dict(K=args.K, hidden=args.hidden, cap=args.cap),
                    cost=h_bin_all.state_dict(), cost_norm=na.state(), cost_cfg=dict(K=args.K, hidden=args.hidden),
                    margin_all=h_dist_all.state_dict(), split=split),
               os.path.join(fc.CKPT, f"heads_seed{args.seed}{tagq}.pt"))
    fc.save_json(out_path, res)
    print(f"[A seed {args.seed}] saved -> {os.path.relpath(out_path, fc.REPO)}", flush=True)


if __name__ == "__main__":
    main()
