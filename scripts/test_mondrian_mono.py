r"""
Round 2 (R4) unit test: the monotone Mondrian bound L_mono satisfies, for every stored Mondrian fit,
  (1) L_mono(d) <= L(d) = d - q_{g(d)}  (so coverage cannot drop), and
  (2) L_mono is non-decreasing in d,
on a dense grid of d in [-0.5, 2.5] that also contains every group edge and its float neighbours.
Fits tested: R3 (results/final/followup/R3_mondrian/partC_{D_aux,PE_aux}_seed{0..4}_H15.json, head and lidar) and the
shield's cached quantiles (results/final/followup/S1_shield/quantiles_D_aux_seed{0,1,2}.json, head and lidar), every k.
Also checks the torch implementation used by the shield (shield_eval.Shield) against the numpy one.
Outputs: results/final/followup2/R4_mondrian_mono/unit_test.json; exits non-zero on any failure.
Example: python scripts/test_mondrian_mono.py
"""
import glob
import json
import os
import sys

import final_common as fc
import numpy as np
import torch

import conformal_ext as cx


def fits():
    for p in sorted(glob.glob(os.path.join(fc.FOLLOWUP, "R3_mondrian", "partC_*_seed?_H15.json"))):
        Q = json.load(open(p))["quantiles"]
        for sc in Q:
            if "mondrian" in Q[sc]:
                yield f"{os.path.basename(p)}|{sc}", Q[sc]["mondrian"]
    for p in sorted(glob.glob(os.path.join(fc.FOLLOWUP, "S1_shield", "quantiles_D_aux_seed?.json"))):
        Q = json.load(open(p))
        for sc in ("head", "lidar"):
            yield f"{os.path.basename(p)}|{sc}", Q[sc]["mondrian"]


def torch_mono(edges, q, d):
    """Same formula as shield_eval.Shield.qk for method mondrian_mono (returns L), in d's dtype."""
    e, qq = torch.as_tensor(edges, dtype=d.dtype), torch.as_tensor(q, dtype=d.dtype)
    m = torch.as_tensor(cx.mono_floor(edges, q), dtype=d.dtype)
    g = torch.bucketize(d, e, right=True)
    return torch.minimum(d - qq[g], m[g])


def main():
    n_fit = n_k = 0
    fails = []
    for name, fit in fits():
        n_fit += 1
        for k, f in enumerate(fit):
            n_k += 1
            e = np.asarray(f["edges"], float)
            extra = np.concatenate([e, np.nextafter(e, -np.inf), np.nextafter(e, np.inf)]) if len(e) else np.zeros(0)
            d = np.unique(np.concatenate([np.linspace(-0.5, 2.5, 30001), extra]))
            P = d[:, None].repeat(len(fit), 1)
            Lm = cx.mondrian_mono_L(fit, P)[:, k]
            L = d - np.asarray(f["q"])[np.digitize(d, e)]
            if not np.all(Lm <= L + 1e-12):
                fails.append(f"{name} k={k}: L_mono > L")
            if not np.all(np.diff(Lm) >= -1e-12):
                fails.append(f"{name} k={k}: not monotone (min diff {np.diff(Lm).min():.3g})")
            Lt = torch_mono(f["edges"], f["q"], torch.as_tensor(d, dtype=torch.float64)).numpy()
            if not np.allclose(Lt, Lm, atol=1e-12):
                fails.append(f"{name} k={k}: torch (float64) vs numpy mismatch {np.abs(Lt - Lm).max():.3g}")
            # float32 (as in the shield): identical except within float32 rounding of a group edge
            far = np.min(np.abs(d[:, None] - e[None]), 1) > 1e-6 if len(e) else np.ones(len(d), bool)
            L32 = torch_mono(f["edges"], f["q"], torch.as_tensor(d, dtype=torch.float32)).double().numpy()
            if not np.allclose(L32[far], Lm[far], atol=1e-5):
                fails.append(f"{name} k={k}: torch float32 mismatch away from edges {np.abs(L32[far] - Lm[far]).max():.3g}")
    res = dict(n_fits=n_fit, n_fit_k=n_k, n_failures=len(fails), failures=fails[:50], passed=not fails and n_fit > 0)
    fc.save_json(os.path.join(fc.FOLLOWUP2, "R4_mondrian_mono", "unit_test.json"), res)
    print(f"mondrian_mono unit test: {n_fit} fits, {n_k} (fit, k) pairs, {len(fails)} failures -> "
          f"{'PASS' if res['passed'] else 'FAIL'}")
    for f in fails[:10]:
        print("  ", f)
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
