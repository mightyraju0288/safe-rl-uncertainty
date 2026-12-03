"""
Round 4, R4-C: a learned safe set ("a brake from here stops without contact", SafeMDP-style) as the shield's terminal
condition instead of brake-to-stop plus the creep allowance (condition C9; compare with C5).

Question: C5 requires every certified plan to be followed by H_b imagined brake steps and a calibrated margin of r_res
at the end; 25-37 % of episodes never get such a certificate. Does a learned returnability classifier R(o) at the plan's
end (certified iff min_{k<=H} L_k >= 0 and R(o_hat_H) >= tau) certify more often without losing safety?

Labels (--collect): held-action random policy (as data/pointgoal1_random.npz) on reset seeds 5000-5035 (train),
  5100-5111 (calibration), 5200-5211 (test); at every 2nd step the real state is labelled by braking with pi_b
  (k_v = 1, scripts/sim_probe.brake_until_rest, state restored) until the per-step displacement is < 1e-3 (max 200
  steps): returnable = no contact (signed distance > 0) during the whole brake. Stored: observation, label.
Classifier (--train): MLP 60 -> 256 -> 256 -> 1 (ELU), logit of "returnable", BCE, inputs normalised with training
  statistics, Adam 3e-4, batch 512, 20,000 steps, torch seed 0 (one classifier for all safety seeds: it is trained on
  real observations, not on a safety seed's model). Threshold tau: the smallest score such that at most
  alpha_term = 0.01 of the NON-returnable calibration states score >= tau (split-conformal style, rank
  ceil((n0 + 1)(1 - alpha_term))). Test report: false-safe rate (non-returnable with score >= tau), true-safe rate.
Shield C9 (--cond C9; everything else as C5: candidates, commitment, R4-B checks, seeding, logging):
  horizon H = 15 (no brake steps in the bound), q_k = cummax of the plain C1 quantiles at H = 15 (alpha = delta / 15);
  certified iff min_{k<=H} L_k >= 0 and R(o_hat_H) >= tau; the "brake now" and tail rows brake inside the H steps;
  recovery objective min(min_k L_k, R - tau).

--tau_space {prob,logit} (Amendment R4-C, docs/PREREGISTRATION.md): prob (default, the pre-registered C9 run) thresholds sigmoid
  probabilities, which saturate at 1.0 in float32, so tau = 1.000001 accepts no state (the C9 bug). logit thresholds the
  classifier logit with the same order statistic (tie broken by np.nextafter) and runs condition C9L; --rethreshold
  recomputes tau from the saved classifier (no retraining) and writes the new names below.
Outputs: results/final/round4/R4C/safeset_labels[_quick].npz, safeset[_quick].json (classifier report),
         artifacts/final/round4/R4C/safeset[_quick].pt, results/final/round4/R4C/R4C_{agent}_C9_s{seed}[_quick].json
         logit: safeset_logit[_quick].json, safeset_logit[_quick].pt, R4C_{agent}_C9L_s{seed}[_quick].json
         prob + --rethreshold: safeset_prob_recheck[_quick].json (check only)
Example: .venv/Scripts/python.exe scripts/r4c_safeset.py --collect --train
         .venv/Scripts/python.exe scripts/r4c_safeset.py --run --agent checkpoints/mb_kappa0_seed0.pt --safety_seed 0
         .venv/Scripts/python.exe scripts/r4c_safeset.py --rethreshold --tau_space logit
         .venv/Scripts/python.exe scripts/r4c_safeset.py --run --tau_space logit --agent checkpoints/mb_kappa0_seed0.pt
"""
import argparse
import os
import types

import final_common as fc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sg_compat import make_env

import shield_returnable as sr
import sim_probe as sp
from shield_eval import agent_name, quantiles, reset_env

OUT = os.path.join(fc.RES, "round4", "R4C")
ART = os.path.join(fc.REPO, "artifacts", "final", "round4", "R4C")
SPLITS = {"train": (5000, 36), "cal": (5100, 12), "test": (5200, 12)}
ALPHA_TERM = 0.01


class SafeSet(nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(60, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1))
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))

    def forward(self, o):          # probability "returnable"
        return torch.sigmoid(self.net((o - self.mu) / self.sd).squeeze(-1))

    def logit(self, o):            # logit "returnable" (tau_space logit, C9L)
        return self.net((o - self.mu) / self.sd).squeeze(-1)


def tag(tau_space, quick):
    return ("" if tau_space == "prob" else "_logit") + ("_quick" if quick else "")


def threshold(s, y, ca, te, tau_space):
    """Pre-registered rule: tau = order statistic ceil((n0 + 1)(1 - alpha_term)) of the non-returnable calibration scores,
    excluded (strict); prob adds 1e-6 (as run for C9), logit uses the next float32 above it."""
    neg = np.sort(s[ca & (y == 0)])
    n0 = len(neg)
    k = int(np.ceil((n0 + 1) * (1 - ALPHA_TERM)))
    if tau_space == "prob":
        tau = float(neg[k - 1]) + 1e-6 if k <= n0 else 1.0 + 1e-6
    else:
        tau = float(np.nextafter(np.float32(neg[k - 1]), np.float32(np.inf))) if k <= n0 else float("inf")
    rep = dict(alpha_term=ALPHA_TERM, tau=tau, n_train=None, n_cal=int(ca.sum()), n_test=int(te.sum()), returnable_rate=None,
               n_cal_nonreturnable=n0, false_safe_test=float((s[te & (y == 0)] >= tau).mean()) if (te & (y == 0)).any() else None,
               true_safe_test=float((s[te & (y == 1)] >= tau).mean()), accepted_test=float((s[te] >= tau).mean()))
    return tau, rep


def collect(quick=False):
    path = os.path.join(OUT, f"safeset_labels{'_quick' if quick else ''}.npz")
    if os.path.exists(path):
        print(f"[skip] {path}"); return
    env = make_env("SafetyPointGoal1-v0")
    rows = dict(obs=[], label=[], split=[], brake_steps=[], dmin=[])
    for si, (name, (s0, n)) in enumerate(SPLITS.items()):
        for e in range(1 if quick else n):
            rs = s0 + e
            rng = np.random.default_rng(rs)
            o, _ = reset_env(env, rs)
            hold, a, t = 0, np.zeros(2), 0
            while True:
                if t % 2 == 0:
                    dmin, k, stopped = sp.brake_until_rest(env)
                    rows["obs"].append(o); rows["label"].append(bool(dmin > 0 and stopped)); rows["split"].append(si)
                    rows["brake_steps"].append(k); rows["dmin"].append(dmin)
                if hold <= 0:
                    a = rng.uniform(-1, 1, 2); hold = int(rng.integers(5, 26))
                hold -= 1
                o, r, c, term, trunc, _ = env.step(a)
                t += 1
                if term or trunc or (quick and t >= 200):
                    break
            print(f"[R4C labels] {name} seed {rs}: {len(rows['label'])} states, returnable {np.mean(rows['label']):.3f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(path, obs=np.asarray(rows["obs"], np.float32), label=np.asarray(rows["label"]),
                        split=np.asarray(rows["split"], np.int8), brake_steps=np.asarray(rows["brake_steps"], np.int16),
                        dmin=np.asarray(rows["dmin"], np.float32))


def train(quick=False, tau_space="prob"):
    q = "_quick" if quick else ""
    z = np.load(os.path.join(OUT, f"safeset_labels{q}.npz"))
    obs, y, sp_ = z["obs"], z["label"].astype(np.float32), z["split"]
    tr, ca, te = (sp_ == 0), (sp_ == 1), (sp_ == 2)
    torch.manual_seed(0)
    mu, sd = obs[tr].mean(0), np.maximum(obs[tr].std(0), 1e-2)
    m = SafeSet(mu, sd)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    rng = np.random.default_rng(0)
    idx = np.where(tr)[0]
    T = lambda x: torch.as_tensor(x, dtype=torch.float32)  # noqa: E731
    for it in range(500 if quick else 20000):
        b = idx[rng.integers(0, len(idx), 512)]
        loss = F.binary_cross_entropy_with_logits(m.net((T(obs[b]) - m.mu) / m.sd).squeeze(-1), T(y[b]))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    finish(m, mu, sd, obs, y, tr, ca, te, tau_space, quick, final_loss=float(loss.item()))


def finish(m, mu, sd, obs, y, tr, ca, te, tau_space, quick, final_loss=None, out_name=None, extra=None):
    with torch.no_grad():
        x = torch.as_tensor(obs, dtype=torch.float32)
        s = (m(x) if tau_space == "prob" else m.logit(x)).numpy()
    tau, rep = threshold(s, y, ca, te, tau_space)
    rep["n_train"] = int(tr.sum())
    rep["returnable_rate"] = dict(train=float(y[tr].mean()), cal=float(y[ca].mean()), test=float(y[te].mean()))
    if final_loss is not None:
        rep["final_loss"] = final_loss
    if tau_space != "prob":
        rep["tau_space"] = tau_space
    rep.update(extra or {})
    t = tag(tau_space, quick)
    if out_name is None:
        os.makedirs(ART, exist_ok=True)
        torch.save(dict(state=m.state_dict(), mu=mu, sd=sd, tau=tau, **({} if tau_space == "prob" else dict(tau_space=tau_space))),
                   os.path.join(ART, f"safeset{t}.pt"))
        fc.save_json(os.path.join(OUT, f"safeset{t}.json"), rep)
    else:
        fc.save_json(os.path.join(OUT, out_name), rep)
    print(rep)


def rethreshold(quick=False, tau_space="logit"):
    """Recompute tau from the saved (prob-run) classifier without retraining; prob writes a check file only."""
    q = "_quick" if quick else ""
    z = np.load(os.path.join(OUT, f"safeset_labels{q}.npz"))
    obs, y, sp_ = z["obs"], z["label"].astype(np.float32), z["split"]
    ck = torch.load(os.path.join(ART, f"safeset{q}.pt"), map_location="cpu", weights_only=False)
    m = SafeSet(ck["mu"], ck["sd"]); m.load_state_dict(ck["state"]); m.eval()
    extra = dict(classifier=f"artifacts/final/round4/R4C/safeset{q}.pt (no retraining)")
    finish(m, ck["mu"], ck["sd"], obs, y, sp_ == 0, sp_ == 1, sp_ == 2, tau_space, quick, extra=extra,
           out_name=f"safeset_prob_recheck{q}.json" if tau_space == "prob" else None)


def load_safeset(dev, quick=False, tau_space="prob"):
    ck = torch.load(os.path.join(ART, f"safeset{tag(tau_space, quick)}.pt"), map_location="cpu", weights_only=False)
    m = SafeSet(ck["mu"], ck["sd"]); m.load_state_dict(ck["state"]); m.to(dev).eval()
    return (m if tau_space == "prob" else m.logit), float(ck["tau"])


class SafeSetShield(sr.ReturnableShield):
    """C9: the C5 shield with H_tot = H (no brake steps in the bound) and the learned safe set as terminal condition."""

    def __init__(self, seed, dyn, qs, dev, safeset, tau, H=15):
        super().__init__(seed, dyn, "head", qs, dev, H=H)
        self.H_b, self.H_tot, self.r_res = 0, H, 0.0
        self.safeset, self.tau = safeset, tau

    @torch.no_grad()
    def __call__(self, o_raw, policy):
        H, N = self.H, self.N
        P = 1 + N
        iR0, iBR, iTL = P, P + self.M, P + self.M + 1
        B = P + self.M + 2
        o = torch.as_tensor(o_raw, dtype=torch.float32, device=self.dev)[None]
        z = self.encode(o).expand(B, -1).contiguous()
        rand = self.random_actions()
        tail = self.tail if self.tail is not None else torch.zeros((0, 2), device=self.dev)
        n_tail = int(tail.shape[0])
        obs = o.expand(B, -1)
        decs = torch.empty((H, B, o.shape[-1]), device=self.dev)
        acts = torch.empty((H, B, 2), device=self.dev)
        for k in range(H):
            a = self.brake(obs).clone()                       # brake row (and tail beyond its open-loop part)
            a_pol = policy(obs[:P])
            if a_pol.shape[0] == 1:
                a_pol = a_pol.expand(P, -1)
            noise = torch.randn(N, 2, device=self.dev) * self.sigma
            a[:P] = torch.cat([a_pol[:1], (a_pol[1:] + noise).clamp(-1, 1)], 0)
            a[iR0:iBR] = rand[:, k]
            if k < n_tail:
                a[iTL] = tail[k]
            acts[k] = a
            z, dec = self.step_decode(z, a)
            decs[k] = dec
            obs = dec
        L = self.predict(decs.reshape(H * B, -1)).reshape(H, B) - self.q[:, None]
        Lmin = L.min(0).values
        Lterm = self.safeset(decs[-1]) - self.tau
        cert = (Lmin >= 0) & (Lterm >= 0)
        obj = torch.minimum(Lmin, Lterm)
        rf = None
        if self.prev is not None and self.prev["certified"]:
            if bool(cert[iTL]):
                rf = "kept"
            elif float(L[:-1, iTL].min()) < 0:
                rf = "model_shift"
            elif float(L[-1, iTL]) < 0:
                rf = "new_step"
            else:
                rf = "terminal"
        if bool(cert[0]):
            idx, kind = 0, "actor"
        elif bool(cert.any()):
            masked = torch.where(cert, Lmin, torch.full_like(Lmin, -float("inf")))
            idx = int(torch.argmax(masked))
            kind = "tail" if idx == iTL else ("brake" if idx == iBR else "other")
        elif self.committed:
            idx, kind = iTL, "committed"
        else:
            idx, kind = int(torch.argmax(obj)), "recovery"
        certified = kind not in ("recovery", "committed")
        if certified:
            self.committed = True
        n_pre = H if idx < iBR else (0 if idx == iBR else n_tail)
        self.tail = acts[1:n_pre, idx].clone() if (kind != "recovery" and n_pre > 1) else None
        self.prev = dict(certified=certified, idx=idx)
        return dict(a=acts[0, idx].cpu().numpy(), actor=acts[0, 0].cpu().numpy(), kind=kind, certified=certified,
                    actor_certified=bool(cert[0]), any_cert=bool(cert.any()), rf=rf, tail_offered=n_tail > 0, obj=float(obj[idx]))


def run_c9(args):
    q = "_quick" if args.quick else ""
    cond = "C9" if args.tau_space == "prob" else "C9L"
    path = os.path.join(OUT, f"R4C_{agent_name(args.agent)}_{cond}_s{args.safety_seed}{q}{args.suffix}.json")
    if fc.done(path, args.force):
        return
    dev = fc.get_device(args.device)
    torch.set_num_threads(1)
    safeset, tau = load_safeset(dev, args.quick, args.tau_space)
    q1 = quantiles("D_aux", args.safety_seed, False, 0.1, 15, 2, "cpu")              # cached Round-1 file, read only
    qs = dict(alpha=q1["alpha"], n_cal=q1["n_cal"], head=dict(mono=np.maximum.accumulate(np.asarray(q1["head"]["plain"])).tolist()))
    # reuse the C5 episode loop and logging with this shield (shield_returnable.run builds the shield via the module)
    sr_q, sr_cls = sr.quantiles_returnable, sr.ReturnableShield
    sr.quantiles_returnable = lambda *a, **k: qs
    sr.ReturnableShield = lambda seed, dyn, scorer, qs_, dev_, H=15, frozen=None: SafeSetShield(seed, dyn, qs_, dev_, safeset, tau, H)
    try:
        a = types.SimpleNamespace(**{**vars(args), "cond": "C5"})
        partial = path + ".partial"
        eps, info = sr.run(a, dev, partial=partial)
    finally:
        sr.quantiles_returnable, sr.ReturnableShield = sr_q, sr_cls
    info.update(H_tot=15, alpha=q1["alpha"], tau=tau, terminal="learned safe set", backup=None)
    if args.tau_space != "prob":
        info["tau_space"] = args.tau_space
    cdef = "head + learned safe set terminal (R4-C)" + ("" if args.tau_space == "prob" else ", logit threshold (Amendment R4-C)")
    res = fc.result_header(args, args.safety_seed, dev, dict(agent=agent_name(args.agent), condition=cond,
                                                             condition_def=cdef,
                                                             info=info, episodes=eps, summary=sr.summarize(eps)))
    fc.save_json(path, res)
    if os.path.exists(partial):
        os.remove(partial)
    print(f"saved -> {os.path.relpath(path, fc.REPO)} | {res['summary']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--agent", default="checkpoints/mb_kappa0_seed0.pt")
    ap.add_argument("--safety_seed", type=int, default=0)
    ap.add_argument("--safety_dyn", default="D_aux")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--reset_seed", type=int, default=1000)
    ap.add_argument("--H", type=int, default=15)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--suffix", default="", help="file-name suffix, e.g. _reduced")
    ap.add_argument("--tau_space", choices=("prob", "logit"), default="prob",
                    help="score scale of the safe-set threshold: prob (C9, as pre-registered) or logit (C9L, Amendment R4-C)")
    ap.add_argument("--rethreshold", action="store_true", help="recompute tau from the saved classifier (no retraining)")
    args = ap.parse_args()
    if args.collect:
        collect(args.quick)
    if args.train:
        train(args.quick, args.tau_space)
    if args.rethreshold:
        rethreshold(args.quick, args.tau_space)
    if args.run:
        if args.quick:
            args.episodes = 2
        run_c9(args)


if __name__ == "__main__":
    main()
