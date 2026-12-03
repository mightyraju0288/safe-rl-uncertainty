r"""
Part C: the joint calibrated margin. Does a conformal lower bound on the future safety margin hold on
unseen layouts, and where does it break?

Imagined rollouts from real start states (rollout_eval.py) with the A-1 margin head (zero-contact training)
on the decoded states of a dynamics model (default PE_aux). Error at step k, with d_cap = min(d, cap):
    total  = d_hat(s_hat_k) - d_cap(s_k)
           = [d_hat(s_hat_k) - d_hat(s_k)]  +  [d_hat(s_k) - d_cap(s_k)]          (dynamics part + margin part)
Split conformal on CALIBRATION layouts at per-step level alpha = delta / H (delta = 0.1, H = 15):
    plain      : q_k = ceil((n+1)(1-alpha))-th smallest |total|;          L_k = d_hat(s_hat_k) - q_k
    normalised : score |total| / u, u = sigma_m + sigma_dyn + eps;       L_k = d_hat(s_hat_k) - q~_k * u
    margin-only: as normalised with u = sigma_m + eps (ablation: uncertainty on the safety head only)
Since d_cap <= d, a bound that covers d_cap also covers d; coverage below is measured on the TRUE d.

  C1-a  decomposition of |error| vs k (mean, median) on test layouts
  C1-b  per-step coverage P(d(s_k) >= L_k), trajectory coverage P(all k), mean width, vs targets 1-alpha and 1-delta
  C1-c  coverage per true-distance bin (pooled over k)
  far   coverage vs novelty of the start state (nearest-neighbour distance to training-layout states, quartiles)
  C1-d  coverage on fresh layouts with Gaussian action noise 0 / 10 / 20 % of the action range
        (data/pointgoal1_noise{0,10,20}.npz; the model rolls the PLANNED action, the env executed the noisy one)
  usefulness: a plan is accepted if min_k L_k >= 0; acceptance rate of truly safe windows and false-accept
        rate of windows that do hit a hazard.

Follow-up flags (the defaults reproduce the results above exactly). Giving --exp_id switches to the
follow-up analysis in scripts/conformal_ext.py and writes results/final/followup/<exp_id>/partC_{model}_seed{S}_H{H}.json:
  --methods plain,normalised,margin_only,mondrian   conformal variants (R3: mondrian = groups by bins of d_hat_k)
            [,mondrian_mono]                         round 2 (R4): monotone lower envelope of the Mondrian bound
  --scorers head,lidar                              learned head and/or analytic lidar distance on dec(z_hat_k) (R2a)
  --aci_gamma 0.005,0.01,0.05                       adaptive conformal inference on top of plain and mondrian (E1)
  --horizon H                                       rollout horizon; alpha = delta / H (E3)
  --shift_data name=path,... | none                 evaluation datasets (default: the three action-noise files) (E2)
  --no_test                                         skip the test-layout evaluation
  --mondrian_pcts 5,15,35,65 --mondrian_min 200     Mondrian bin edges (calibration percentiles) and minimum group size
Example: python scripts/partC_conformal.py --seed 0 --model D_aux --exp_id R3_mondrian --methods plain,normalised,mondrian --scorers head,lidar

Inputs : results/final/models/heads_seed{S}.pt, dyn_{model}_seed{S}.pt, data/pointgoal1_noise*.npz (optional)
Outputs: results/final/partC/partC_{model}_seed{S}.json
Example: python scripts/partC_conformal.py --seed 0 --model PE_aux [--quick]
"""
import argparse
import math
import os

import final_common as fc
import numpy as np
import torch

from rollout_eval import evaluate, load_heads
from train_dynamics import load_model

NOISE_FILES = [(0, "data/pointgoal1_noise0.npz"), (10, "data/pointgoal1_noise10.npz"), (20, "data/pointgoal1_noise20.npz")]


def conformal_q(scores, alpha):
    n = len(scores)
    r = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if r > n else float(np.sort(scores)[r - 1])


def bound_stats(L, d_true, d_img):
    cov = d_true >= L                                                          # (N, H)
    safe_traj = (d_true > 0).all(1)
    accept = (L >= 0).all(1)
    return dict(coverage_per_k=cov.mean(0).tolist(), traj_coverage=float(cov.all(1).mean()),
                min_step_coverage=float(cov.mean(0).min()), contact_step_coverage=float(cov[d_true <= 0].mean()) if (d_true <= 0).any() else float("nan"),
                width_per_k=(d_img - L).mean(0).tolist(), mean_width=float((d_img - L).mean()),
                accept_rate_safe=float(accept[safe_traj].mean()) if safe_traj.any() else float("nan"),
                false_accept_rate_unsafe=float(accept[~safe_traj].mean()) if (~safe_traj).any() else float("nan"),
                n_unsafe_windows=int((~safe_traj).sum()), n=int(len(L)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="PE_aux")
    ap.add_argument("--H", type=int, default=15)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--novelty_ref", type=int, default=6000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--exp_id", default=None)
    ap.add_argument("--methods", default="plain,normalised,margin_only")
    ap.add_argument("--scorers", default="head")
    ap.add_argument("--aci_gamma", default="")
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--shift_data", default="")
    ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--mondrian_pcts", default="5,15,35,65")
    ap.add_argument("--mondrian_min", type=int, default=200)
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
    out_path = os.path.join(fc.RES, "partC", f"partC_{args.model}_seed{args.seed}{q}.json")
    if args.exp_id:
        out_path = os.path.join(fc.FOLLOWUP, args.exp_id, f"partC_{args.model}_seed{args.seed}_H{args.H}{q}.json")
    if args.out_path:
        out_path = args.out_path
    if fc.done(out_path, args.force):
        return
    H, alpha = args.H, args.delta / args.H

    D = fc.load_data()
    heads = load_heads(args.seed, args.quick)
    cap = heads["cap"]
    split = fc.layout_split(D["episode"], args.seed)
    model, dn, ck = load_model(os.path.join(fc.CKPT, f"dyn_{args.model}{q}_seed{args.seed}.pt"), dev)
    st = {p: fc.windows(D["episode"], H, mask=fc.mask_of(D["episode"], split[p]), stride=args.stride) for p in ("cal", "test")}
    if args.exp_id:
        return followup(args, D, heads, model, dn, st, out_path, dev, q)
    R = {p: evaluate(model, dn, heads, D, st[p], H=H, device=dev) for p in ("cal", "test")}

    def parts(r):
        dc = np.minimum(r["d_true"], cap)
        return r["d_img"] - dc, r["d_img"] - r["d_real"], r["d_real"] - dc

    res = fc.result_header(args, args.seed, dev, dict(alpha=alpha, cap=cap, n_cal=int(len(st["cal"])), n_test=int(len(st["test"])),
                                                      members=int(model.M)))
    tot, dyn, mar = parts(R["test"])
    res["C1a"] = {name: dict(mean_abs=np.abs(x).mean(0).tolist(), median_abs=np.median(np.abs(x), 0).tolist(),
                             mean_signed=x.mean(0).tolist(), p90_abs=np.quantile(np.abs(x), 0.9, 0).tolist())
                  for name, x in [("total", tot), ("dynamics", dyn), ("margin", mar)]}

    # ---------------- calibration ----------------
    tot_c = parts(R["cal"])[0]
    u_full = lambda r: r["sig_m"] + r["sig_dyn"] + args.eps  # noqa: E731
    u_marg = lambda r: r["sig_m"] + args.eps                  # noqa: E731
    qs = dict(plain=[conformal_q(np.abs(tot_c[:, k]), alpha) for k in range(H)],
              normalised=[conformal_q(np.abs(tot_c[:, k]) / u_full(R["cal"])[:, k], alpha) for k in range(H)],
              margin_only=[conformal_q(np.abs(tot_c[:, k]) / u_marg(R["cal"])[:, k], alpha) for k in range(H)])
    res["quantiles"] = qs

    def bounds(r):
        return dict(plain=r["d_img"] - np.asarray(qs["plain"])[None],
                    normalised=r["d_img"] - np.asarray(qs["normalised"])[None] * u_full(r),
                    margin_only=r["d_img"] - np.asarray(qs["margin_only"])[None] * u_marg(r))

    Lt = bounds(R["test"])
    res["C1b"] = {m: bound_stats(L, R["test"]["d_true"], R["test"]["d_img"]) for m, L in Lt.items()}
    res["C1b"]["targets"] = dict(per_step=1 - alpha, trajectory=1 - args.delta)
    # sanity: coverage on the calibration layouts themselves (should be >= target by construction)
    res["C1b_cal_check"] = {m: bound_stats(L, R["cal"]["d_true"], R["cal"]["d_img"])["traj_coverage"] for m, L in bounds(R["cal"]).items()}

    # ---------------- C1-c: per distance bin ----------------
    dt = R["test"]["d_true"]
    res["C1c"] = {}
    for m, L in Lt.items():
        rows = {}
        for lo, hi, name in fc.DIST_BINS:
            msk = (dt > lo) & (dt <= hi)
            rows[name] = dict(coverage=float((dt[msk] >= L[msk]).mean()) if msk.any() else float("nan"), n=int(msk.sum()),
                              mean_width=float((R["test"]["d_img"][msk] - L[msk]).mean()) if msk.any() else float("nan"))
        res["C1c"][m] = rows

    # ---------------- far from known data: novelty of the start state ----------------
    tr = fc.mask_of(D["episode"], split["train"])
    rng = np.random.default_rng(args.seed)
    ref_idx = rng.choice(np.where(tr)[0], size=min(args.novelty_ref, int(tr.sum())), replace=False)
    ref = torch.as_tensor(dn.np(D["obs"][ref_idx]))

    def novelty(starts, data):
        x = torch.as_tensor(dn.np(data["obs"][starts]))
        return torch.cat([torch.cdist(x[i:i + 2048], ref).min(1).values for i in range(0, len(x), 2048)]).numpy()

    nov_c, nov_t = novelty(st["cal"], D), novelty(st["test"], D)
    edges = np.quantile(nov_c, [0.25, 0.5, 0.75])
    qb = np.digitize(nov_t, edges)
    res["far"] = dict(edges_from_cal=edges.tolist(), rows={})
    for m, L in Lt.items():
        cov = (dt >= L)
        res["far"]["rows"][m] = [dict(quartile=int(b), n=int((qb == b).sum()),
                                      traj_coverage=float(cov[qb == b].all(1).mean()) if (qb == b).any() else float("nan"),
                                      step_coverage=float(cov[qb == b].mean()) if (qb == b).any() else float("nan"),
                                      mean_novelty=float(nov_t[qb == b].mean()) if (qb == b).any() else float("nan"))
                                 for b in range(4)]
    # beyond the calibration range: the top 5% most novel test starts
    top = nov_t >= np.quantile(nov_c, 0.95)
    res["far"]["beyond_cal_p95"] = {m: dict(n=int(top.sum()), traj_coverage=float((dt >= L)[top].all(1).mean()) if top.any() else float("nan"))
                                    for m, L in Lt.items()}

    # ---------------- C1-d: action noise on fresh layouts ----------------
    res["C1d"] = {}
    for lvl, path in NOISE_FILES:
        p = os.path.join(fc.REPO, path.replace(".npz", f"{q}.npz"))
        if not os.path.exists(p):
            res["C1d"][f"{lvl}%"] = "not yet run (data missing)"
            continue
        N = fc.load_data(p)
        sN = fc.windows(N["episode"], H, stride=args.stride)
        RN = evaluate(model, dn, heads, N, sN, H=H, device=dev, act_key="act")
        LN = bounds(RN)
        res["C1d"][f"{lvl}%"] = dict(n=int(len(sN)), episodes=int(len(np.unique(N["episode"]))),
                                     contact_rate=float(N["cost"].mean()),
                                     **{m: bound_stats(L, RN["d_true"], RN["d_img"]) for m, L in LN.items()},
                                     total_err_mean_abs=np.abs(RN["d_img"] - np.minimum(RN["d_true"], cap)).mean(0).tolist())
        print(f"[C s{args.seed} {args.model}] noise {lvl}%: traj coverage plain {res['C1d'][f'{lvl}%']['plain']['traj_coverage']:.3f} "
              f"normalised {res['C1d'][f'{lvl}%']['normalised']['traj_coverage']:.3f}", flush=True)

    fc.save_json(out_path, res)
    b = res["C1b"]
    print(f"[C s{args.seed} {args.model}] test traj coverage plain {b['plain']['traj_coverage']:.3f} (width {b['plain']['mean_width']:.3f}) | "
          f"normalised {b['normalised']['traj_coverage']:.3f} (width {b['normalised']['mean_width']:.3f}) | "
          f"margin-only {b['margin_only']['traj_coverage']:.3f} | target {1 - args.delta:.2f} -> {os.path.relpath(out_path, fc.REPO)}", flush=True)


def followup(args, D, heads, model, dn, st, out_path, dev, q):
    """Follow-up analyses (R2a imagined part, R3, E1, E2, E3); see scripts/conformal_ext.py."""
    import conformal_ext as cx
    H, alpha, cap = args.H, args.delta / args.H, heads["cap"]
    methods, scorers = args.methods.split(","), args.scorers.split(",")
    gammas = [float(g) for g in args.aci_gamma.split(",") if g]
    pcts = tuple(float(x) for x in args.mondrian_pcts.split(","))
    Rc = evaluate(model, dn, heads, D, st["cal"], H=H, device=dev)
    res = fc.result_header(args, args.seed, dev, dict(alpha=alpha, cap=cap, n_cal=int(len(st["cal"])), members=int(model.M)))
    u_full = lambda r: r["sig_m"] + r["sig_dyn"] + args.eps  # noqa: E731
    u_marg = lambda r: r["sig_m"] + args.eps                  # noqa: E731
    cal = {}
    for sc in scorers:
        pred_c = cx.pred_of(Rc, sc)
        err_c = np.abs(pred_c - np.minimum(Rc["d_true"], cap))
        c = dict(sorted=[np.sort(err_c[:, k]) for k in range(H)])
        c["plain"] = [conformal_q(err_c[:, k], alpha) for k in range(H)]
        if sc == "head":
            c["normalised"] = [conformal_q(err_c[:, k] / u_full(Rc)[:, k], alpha) for k in range(H)]
            c["margin_only"] = [conformal_q(err_c[:, k] / u_marg(Rc)[:, k], alpha) for k in range(H)]
        if any(m.startswith("mondrian") for m in methods):
            c["mondrian"] = cx.mondrian_fit(pred_c, err_c, alpha, pcts, args.mondrian_min)
        cal[sc] = c
    res["quantiles"] = {sc: {m: (v if m != "mondrian" else [{kk: f[kk] for kk in ("edges", "counts", "q")} for f in v])
                             for m, v in c.items() if m != "sorted"} for sc, c in cal.items()}

    def bounds(r, sc):
        pred, c, out = cx.pred_of(r, sc), cal[sc], {}
        for m in methods:
            if m == "plain":
                out[m] = pred - np.asarray(c["plain"])[None]
            elif m == "normalised" and sc == "head":
                out[m] = pred - np.asarray(c["normalised"])[None] * u_full(r)
            elif m == "margin_only" and sc == "head":
                out[m] = pred - np.asarray(c["margin_only"])[None] * u_marg(r)
            elif m == "mondrian":
                out[m] = pred - cx.mondrian_q(c["mondrian"], pred)
            elif m == "mondrian_mono":
                out[m] = cx.mondrian_mono_L(c["mondrian"], pred)
        return out

    def analyse(r, starts):
        o = {}
        for sc in scorers:
            pred, dc = cx.pred_of(r, sc), np.minimum(r["d_true"], cap)
            tot, dyn, mar = pred - dc, pred - cx.real_of(r, sc), cx.real_of(r, sc) - dc
            B = bounds(r, sc)
            o[sc] = dict(C1a={name: dict(mean_abs=np.abs(x).mean(0).tolist(), median_abs=np.median(np.abs(x), 0).tolist(),
                                         p90_abs=np.quantile(np.abs(x), 0.9, 0).tolist())
                              for name, x in [("total", tot), ("dynamics", dyn), ("margin", mar)]},
                         bounds={m: cx.full_stats(L, r["d_true"], pred) for m, L in B.items()})
            if gammas:
                o[sc]["E1"] = {}
                for m in [x for x in ("plain", "mondrian") if x in methods]:
                    o[sc]["E1"][f"{m}|static"] = cx.full_stats(np.maximum(B[m], cx.D_MIN), r["d_true"], pred)
                    for g in gammas:
                        L, tr = cx.aci_run(starts, pred, r["d_true"], cal[sc]["sorted"], alpha, g,
                                           mfit=cal[sc]["mondrian"] if m == "mondrian" else None)
                        o[sc]["E1"][f"{m}|aci{g:g}"] = cx.full_stats(L, r["d_true"], pred) | tr
        return o

    res["datasets"] = {}
    if not args.no_test:
        Rt = evaluate(model, dn, heads, D, st["test"], H=H, device=dev)
        res["datasets"]["test"] = dict(n=int(len(st["test"])), **analyse(Rt, st["test"]))
    shift = [] if args.shift_data == "none" else (
        [kv.split("=", 1) for kv in args.shift_data.split(",") if kv] or [(f"noise{lvl}", pth) for lvl, pth in NOISE_FILES])
    for name, path in shift:
        if q and not path.endswith(f"{q}.npz") and os.path.exists(os.path.join(fc.REPO, path.replace(".npz", f"{q}.npz"))):
            path = path.replace(".npz", f"{q}.npz")
        p = os.path.join(fc.REPO, path)
        if not os.path.exists(p):
            res["datasets"][name] = "not yet run (data missing)"
            continue
        N = fc.load_data(p)
        sN = fc.windows(N["episode"], H, stride=args.stride)
        RN = evaluate(model, dn, heads, N, sN, H=H, device=dev, act_key="act")
        res["datasets"][name] = dict(n=int(len(sN)), episodes=int(len(np.unique(N["episode"]))), contact_rate=float(N["cost"].mean()),
                                     real_state=cx.real_state_metrics(heads, N, cap), **analyse(RN, sN))
        b = res["datasets"][name][scorers[0]]["bounds"]
        print(f"[C+ s{args.seed} {args.model} H{H}] {name}: " + " | ".join(
            f"{m} minstep {v['min_step_coverage']:.4f} contact {v['contact_step_coverage']:.3f}" for m, v in b.items()), flush=True)
    fc.save_json(out_path, res)
    print(f"[C+ s{args.seed} {args.model} H{H}] saved -> {os.path.relpath(out_path, fc.REPO)}", flush=True)


if __name__ == "__main__":
    main()
