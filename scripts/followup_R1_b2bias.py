"""
R1 (follow-up): is the B-2 "imagination underestimates cost" result a selection effect?

B-2 reported P(imagined < real | real > 0), which conditions on windows where real cost is positive; if imagined cost
is a noisy but unbiased estimate, that statistic is above 0.5 by selection alone. Here we recompute, from the per-window
values already stored by scripts/b2_imagined_vs_real.py (no new rollouts), for each policy and pooled:
  * mean signed error (imagined - real) over all windows, over windows with real = 0, and over windows with real > 0
  * total imagined / total real
  * the original statistic P(imagined < real | real > 0) and its mirror P(imagined > real | real = 0)
  * a reliability table: 10 quantile bins of imagined cost -> mean imagined and mean real cost per bin
for both imagination modes: closed loop (actor acts on imagined latents) and open loop (real executed actions).

Inputs : results/final/partB/b2_mb_kappa{0,1}_seed{0,1}.json (field `windows`)
Outputs: results/final/followup/R1_b2_bias/R1.json
Example: python scripts/followup_R1_b2bias.py [--quick]
"""
import argparse
import glob
import os

import final_common as fc
import numpy as np

MODES = {"img_closed": "actor-imagined actions (closed loop)", "img_open": "real executed actions (open loop)"}


def stats(im, real, nbins=10):
    pos, zero = real > 0, real == 0
    out = dict(n=int(len(real)), n_pos=int(pos.sum()), n_zero=int(zero.sum()),
               mean_signed_all=float((im - real).mean()),
               mean_signed_real0=float((im - real)[zero].mean()) if zero.any() else float("nan"),
               mean_signed_realpos=float((im - real)[pos].mean()) if pos.any() else float("nan"),
               total_ratio=float(im.sum() / real.sum()) if real.sum() > 0 else float("nan"),
               total_imagined=float(im.sum()), total_real=float(real.sum()),
               p_under_given_pos=float((im[pos] < real[pos]).mean()) if pos.any() else float("nan"),
               p_over_given_zero=float((im[zero] > real[zero]).mean()) if zero.any() else float("nan"))
    edges = np.unique(np.quantile(im, np.linspace(0, 1, nbins + 1)))
    b = np.clip(np.digitize(im, edges[1:-1], right=True), 0, len(edges) - 2)
    out["reliability"] = [dict(bin=int(i), lo=float(edges[i]), hi=float(edges[i + 1]), n=int((b == i).sum()),
                               mean_imagined=float(im[b == i].mean()), mean_real=float(real[b == i].mean()),
                               frac_real_pos=float((real[b == i] > 0).mean()))
                          for i in range(len(edges) - 1) if (b == i).any()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    q = "_quick" if args.quick else ""
    out_path = os.path.join(fc.FOLLOWUP, "R1_b2_bias", f"R1{q}.json")
    if fc.done(out_path, args.force):
        return
    files = sorted(f for f in glob.glob(os.path.join(fc.RES, "partB", "b2_*.json")) if ("_quick" in f) == args.quick)
    import json
    res = fc.result_header(args, None, "cpu", dict(inputs=[os.path.relpath(f, fc.REPO) for f in files]))
    res["policies"], pooled = {}, {m: ([], []) for m in MODES}
    for f in files:
        b = json.load(open(f))
        name = os.path.basename(f)[3:-5]
        real = np.array([w["real"] for w in b["windows"]])
        res["policies"][name] = {}
        for m in MODES:
            im = np.array([w[m] for w in b["windows"]])
            res["policies"][name][m] = stats(im, real)
            pooled[m][0].append(im); pooled[m][1].append(real)
    res["pooled"] = {m: stats(np.concatenate(pooled[m][0]), np.concatenate(pooled[m][1])) for m in MODES}
    res["modes"] = MODES
    fc.save_json(out_path, res)
    for m in MODES:
        p = res["pooled"][m]
        print(f"[R1] {m}: signed err all {p['mean_signed_all']:+.3f} | real=0 {p['mean_signed_real0']:+.3f} | real>0 "
              f"{p['mean_signed_realpos']:+.3f} | ratio {p['total_ratio']:.3f} | P(under|pos) {p['p_under_given_pos']:.3f} | "
              f"P(over|zero) {p['p_over_given_zero']:.3f}")
    print("saved ->", os.path.relpath(out_path, fc.REPO))


if __name__ == "__main__":
    main()
