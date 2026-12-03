"""
Round 4, R4-E: the winner's curse of the shield's best-of-65 selection, and a selection-aware calibration.

Question: the plain conformal quantile q_k covers the k-step margin error of a plan drawn like the calibration data
(logged random-policy actions). The C1 shield executes the *selected* plan (actor if certified, else argmax_c min_k L_k
over 65 candidates). Is the bound still valid for the selected plan, in particular on recovery steps (no certified plan),
and does a quantile calibrated on selected plans (q_sel) restore coverage?

Data collection (this script): the C1 shield (D_aux + A-1 head, plain q, H = 15, same candidate generation as
shield_eval.py) drives an agent for --episodes episodes on NEW layouts (reset seeds 2000+ for split "cal", 2100+ for
"test"; disjoint from the evaluation seeds 1000-1049). Every --probe_every steps, the true signed distances of all 65
candidates over the next H steps are measured in the simulator (scripts/sim_probe.py: state saved, candidate executed open
loop, state restored; the episode itself is unchanged). Logged per probe: decision kind (actor / certified other /
recovery), min_k L_k of the selected plan, and the H-step errors e_k = d_hat_k - min(d_true_k, cap) of the selected plan,
the actor plan and one uniformly drawn candidate (reference), plus the number of (candidate, k) cells with
d_true_k < L_k (miscoverage under the plain q) over all 65 candidates.
Analysis (scripts/summarize_round4.py, stage R4E): q_sel_k = split-conformal quantile of |e_k| of the selected plans on the
"cal" probes (pooled over drivers, per safety seed, alpha = delta / H); coverage on the "test" probes for q_plain vs q_sel,
by decision kind.

Outputs: results/final/round4/R4E/R4E_{agent}_s{seed}_{split}[_quick].npz (+ .json meta)
Example: .venv/Scripts/python.exe scripts/r4e_selection.py --agent checkpoints/mb_kappa0_seed0.pt --safety_seed 0 --split cal
"""
import argparse
import json
import os
import time

import final_common as fc
import numpy as np
import torch
from sg_compat import make_env

import sim_probe as sp
from shield_eval import Shield, agent_name, load_agent, quantiles, reset_env

OUT = os.path.join(fc.RES, "round4", "R4E")
SEED0 = {"cal": 2000, "test": 2100}
KINDS = ("actor", "other", "recovery")


@torch.no_grad()
def c1_rollout(sh, o_raw, policy):
    """The C1 decision of shield_eval.Shield.__call__ (same random streams and float operations), also returning every
    candidate's open-loop actions (H, B, 2), predicted margins (H, B) and bounds L (H, B)."""
    B = 1 + sh.N + sh.M
    o = torch.as_tensor(o_raw, dtype=torch.float32, device=sh.dev)[None]
    z0 = sh.model.encode((o - sh.dn_mu) / sh.dn_sd)
    z = z0.expand(B, -1)
    if sh.model.M > 1:
        z = z.unsqueeze(0).expand(sh.model.M, B, -1).contiguous()
    rand = sh.random_actions()
    acts, preds, Ls = [], [], []
    obs_k = o.expand(1 + sh.N, -1)
    for k in range(sh.H):
        a_pol = policy(obs_k)
        if a_pol.shape[0] == 1:
            a_pol = a_pol.expand(1 + sh.N, -1)
        noise = torch.randn(sh.N, 2, device=sh.dev, generator=None) * sh.sigma
        a_pol = torch.cat([a_pol[:1], (a_pol[1:] + noise).clamp(-1, 1)], 0)
        a = torch.cat([a_pol, rand[:, k]], 0)
        acts.append(a)
        z, _ = sh.model.step(z, a)
        dec = sh.model.dec(z) * sh.dn_sd + sh.dn_mu
        pred = sh._score(dec)
        obs_k = (dec.mean(0) if dec.dim() == 3 else dec)[:1 + sh.N]
        preds.append(pred); Ls.append(sh.bound(k, pred))
    A, P, L = torch.stack(acts), torch.stack(preds), torch.stack(Ls)
    Lmin = L.min(0).values
    safe = Lmin >= 0
    if bool(safe[0]):
        idx, kind = 0, "actor"
    else:
        idx = int(torch.argmax(Lmin))
        kind = "other" if bool(safe.any()) else "recovery"
    return idx, kind, A.cpu().numpy(), P.cpu().numpy(), L.cpu().numpy(), float(Lmin[idx])


def run(args, dev):
    torch.manual_seed(args.safety_seed); np.random.seed(args.safety_seed)
    policy = load_agent(args.agent, dev)
    qs = quantiles("D_aux", args.safety_seed, False, 0.1, 15, 2, "cpu")   # cached Round-1 file, read only
    sh = Shield(args.safety_seed, "D_aux", "head", "plain", qs, False, dev, H=15)
    cap = sh.cap
    env = make_env("SafetyPointGoal1-v0")
    rows = {k: [] for k in ("ep", "t", "kind", "lmin", "e_sel", "e_act", "e_rnd", "miss_all", "cells_all")}
    ep_info = []
    for e in range(args.episodes):
        rs = SEED0[args.split] + e
        torch.manual_seed(1_000_003 * args.safety_seed + rs)
        sh.reseed(rs)
        pick = np.random.default_rng([7, args.safety_seed, rs])
        o, _ = reset_env(env, rs)
        t, C, t0 = 0, 0.0, time.time()
        n_kind = dict.fromkeys(KINDS, 0)
        while True:
            idx, kind, A, P, L, lmin = c1_rollout(sh, o, policy)
            n_kind[kind] += 1
            if t % args.probe_every == 0:
                d = sp.true_dists(env, np.transpose(A, (1, 0, 2)))           # (B, H)
                dt = np.minimum(d.T, cap)                                     # (H, B)
                err = P - dt
                j = int(pick.integers(0, A.shape[1]))
                rows["ep"].append(e); rows["t"].append(t); rows["kind"].append(KINDS.index(kind)); rows["lmin"].append(lmin)
                rows["e_sel"].append(err[:, idx]); rows["e_act"].append(err[:, 0]); rows["e_rnd"].append(err[:, j])
                rows["miss_all"].append(int((dt < L).sum())); rows["cells_all"].append(int(L.size))
            o, r, c, term, trunc, _ = env.step(A[0, idx])
            C += float(c > 0); t += 1
            if term or trunc or (args.max_steps and t >= args.max_steps):
                break
        ep_info.append(dict(episode=e, reset_seed=rs, steps=t, cost=C, kinds=n_kind, sec_per_step=(time.time() - t0) / t))
        print(f"[R4E {agent_name(args.agent)} s{args.safety_seed} {args.split}] ep {e}: cost {C:.0f} kinds {n_kind} | "
              f"{ep_info[-1]['sec_per_step'] * 1000:.1f} ms/step", flush=True)
    arr = {k: np.asarray(v, dtype=np.float32 if k.startswith("e_") or k == "lmin" else np.int32) for k, v in rows.items()}
    return arr, ep_info, dict(q_plain=qs["head"]["plain"], alpha=qs["alpha"], cap=cap)


def cp_bounds(x, n, level=0.95):
    from scipy.stats import beta
    lo = float(beta.ppf((1 - level) / 2, x, n - x + 1)) if x > 0 else 0.0
    hi = float(beta.ppf(1 - (1 - level) / 2, x + 1, n - x)) if x < n else 1.0
    return lo, hi


def load_probes(seed, split, quick=False):
    """Concatenate the probe files of all drivers for one safety seed and split; adds a cluster id per (driver, episode)."""
    import glob
    q = "_quick" if quick else ""
    out, cl = {}, []
    files = sorted(f for f in glob.glob(os.path.join(OUT, f"R4E_*_s{seed}_{split}{q}.npz")) if quick or not f.endswith("_quick.npz"))
    for i, f in enumerate(files):
        z = np.load(f)
        for k in z.files:
            out.setdefault(k, []).append(z[k])
        cl.append(i * 1000 + z["ep"])
    if not files:
        return None
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["cluster"] = np.concatenate(cl)
    out["drivers"] = [os.path.basename(f) for f in files]
    return out


def fit_and_analyse(seeds=(0, 1, 2), quick=False, B=2000):
    """q_sel per safety seed from the 'cal' probes (written to R4E/q_sel_s{seed}.json for C11) and the coverage analysis
    on the 'test' probes (R4E/analysis[_quick].json)."""
    import conformal_ext as cx
    q = "_quick" if quick else ""
    res = dict(per_seed={}, pooled={})
    pool = {}
    for s in seeds:
        cal, te = load_probes(s, "cal", quick), load_probes(s, "test", quick)
        if cal is None or te is None:
            continue
        qs = quantiles("D_aux", s, False, 0.1, 15, 2, "cpu")
        alpha, q_plain = qs["alpha"], np.asarray(qs["head"]["plain"])
        q_sel = np.asarray([cx.q_at(np.sort(np.abs(cal["e_sel"][:, k])), alpha) for k in range(15)])
        fc.save_json(os.path.join(OUT, f"q_sel_s{s}{q}.json"), dict(seed=s, alpha=alpha, q_sel=q_sel.tolist(), q_plain=q_plain.tolist(),
                                                                    n_cal_probes=int(len(cal["ep"])), drivers=cal["drivers"]))
        R = dict(alpha=alpha, n_cal_probes=int(len(cal["ep"])), n_test_probes=int(len(te["ep"])), q_plain=q_plain.tolist(),
                 q_sel=q_sel.tolist(), kind_share_test={k: float(np.mean(te["kind"] == i)) for i, k in enumerate(KINDS)})
        for qn, qv in (("plain", q_plain), ("sel", q_sel)):
            for ref in ("sel", "act", "rnd"):
                M = te[f"e_{ref}"] > qv[None]                                     # (n, H) miscoverage cells
                for kn, mask in [("all", np.ones(len(M), bool))] + [(k, te["kind"] == i) for i, k in enumerate(KINDS)]:
                    x, n = int(M[mask].sum()), int(M[mask].size)
                    R[f"miss_{ref}_q{qn}_{kn}"] = dict(x=x, n=n, rate=x / max(n, 1), ci=cp_bounds(x, n) if n else None)
                    pool.setdefault(f"miss_{ref}_q{qn}_{kn}", [0, 0])
                    pool[f"miss_{ref}_q{qn}_{kn}"][0] += x; pool[f"miss_{ref}_q{qn}_{kn}"][1] += n
        R["miss_allcand_qplain"] = dict(x=int(te["miss_all"].sum()), n=int(te["cells_all"].sum()),
                                        rate=float(te["miss_all"].sum() / te["cells_all"].sum()))
        pool.setdefault("miss_allcand_qplain_all", [0, 0])
        pool["miss_allcand_qplain_all"][0] += R["miss_allcand_qplain"]["x"]; pool["miss_allcand_qplain_all"][1] += R["miss_allcand_qplain"]["n"]
        # cluster bootstrap (driver x episode) of the per-cell miscoverage difference selected - random reference, q_plain
        d_sel = (te["e_sel"] > q_plain[None]).mean(1); d_rnd = (te["e_rnd"] > q_plain[None]).mean(1)
        cls = np.unique(te["cluster"])
        rng = np.random.default_rng(0)
        by = {c: np.where(te["cluster"] == c)[0] for c in cls}
        boots = []
        for _ in range(B):
            ii = np.concatenate([by[c] for c in rng.choice(cls, len(cls))])
            boots.append(d_sel[ii].mean() - d_rnd[ii].mean())
        R["sel_minus_rnd_qplain"] = dict(mean=float(d_sel.mean() - d_rnd.mean()), ci=[float(np.quantile(boots, 0.025)),
                                                                                    float(np.quantile(boots, 0.975))],
                                         n_clusters=int(len(cls)))
        res["per_seed"][str(s)] = R
        res.setdefault("alpha", alpha)
    for k, (x, n) in pool.items():
        res["pooled"][k] = dict(x=x, n=n, rate=x / max(n, 1), ci=cp_bounds(x, n) if n else None)
    fc.save_json(os.path.join(OUT, f"analysis{q}.json"), res)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--fit", action="store_true", help="fit q_sel and write the coverage analysis (after all probe runs)")
    ap.add_argument("--agent", default="checkpoints/mb_kappa0_seed0.pt")
    ap.add_argument("--safety_seed", type=int, default=0)
    ap.add_argument("--split", choices=list(SEED0), default="cal")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--probe_every", type=int, default=5)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quick", action="store_true", help="1 episode of 100 steps, suffix _quick")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.quick:
        args.episodes, args.max_steps = 1, 100
    q = "_quick" if args.quick else ""
    if args.fit:
        r = fit_and_analyse(quick=args.quick)
        print({k: v["rate"] for k, v in r["pooled"].items() if k.endswith("_all") or "recovery" in k})
        return
    path = os.path.join(OUT, f"R4E_{agent_name(args.agent)}_s{args.safety_seed}_{args.split}{q}.npz")
    if fc.done(path, args.force):
        return
    dev = fc.get_device(args.device)
    arr, eps, info = run(args, dev)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(path, **arr)
    fc.save_json(path.replace(".npz", ".json"), fc.result_header(args, args.safety_seed, dev, dict(
        agent=agent_name(args.agent), split=args.split, info=info, episodes=eps, n_probes=int(len(arr["ep"])))))
    print(f"saved -> {os.path.relpath(path, fc.REPO)} ({len(arr['ep'])} probes)")


if __name__ == "__main__":
    main()
