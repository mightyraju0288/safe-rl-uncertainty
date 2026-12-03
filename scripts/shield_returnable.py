r"""
Round 4, R4-A / R4-B: the returnable conformal shield (conditions C5 = learned head, C6 = d_lid). EVALUATION ONLY.

Question (R4-A): if every certified plan must end in the backup pi_b (brake, scripts/backup_policy.py) and the robot must
be able to stop with enough calibrated margin left, does the "no certified plan" (recovery) regime that causes 91-100 % of
the shield's contacts disappear, and what happens to cost and return?
Question (R4-B): does recursive feasibility (Theorem A: the tail of a returnable-certified plan, followed by pi_b, is again
returnable-certified one step later) hold in closed loop, and when it breaks, is it the model or the bound?

Shield (pre-registered in docs/PREREGISTRATION.md, "Round 4"):
  safety model  : D_aux dynamics + the A-1 margin head of the safety seed (as shield_eval.py), or d_lid on decoded obs (C6).
  horizon       : H = 15 plan steps, then H_b backup steps (H_b from backup_measure.json); H_tot = H + H_b.
  bound         : plain split conformal on the 12 calibration layouts of the safety seed at horizon H_tot (logged
                  random-policy actions), alpha = delta / H_tot, delta = 0.1, made non-decreasing in k (cummax).
                  Cached in results/final/round4/R4A/quantiles_{dyn}_seed{s}_H{H_tot}.json (never in followup/).
  candidates    : actor plan, N = 32 noisy actor plans (sigma 0.3), M = 32 random held-action plans (as C1), each for H
                  steps and then pi_b for H_b steps; "brake now" (pi_b for all H_tot steps); and the tail of the candidate
                  executed at the previous real step (its remaining open-loop actions, then pi_b to H_tot).
                  pi_b in imagination reads the decoded observation of its own row.
  certified     : min_k L_k >= 0 and L_{H_tot} >= r_res (the creep after the backup cannot reach a hazard).
  decision      : actor certified -> actor; else any certified -> the certified candidate with the largest min_k L_k;
                  else, if a certified candidate was executed earlier in the episode -> keep executing that COMMITTED
                  plan (its remaining open-loop actions, then pi_b on the real observation): the certificate issued when
                  it was chosen covers its whole future, brake and creep included (amendment of 28 Nov, before any C5/C6
                  run: the unit test showed that with a constant r_res the shifted plan can fail only the terminal check
                  although it is still safe); else (recovery) the candidate with the largest min(min_k L_k, L_{H_tot} - r_res).
Logged per episode (besides the S2 fields): steps/contacts on certified vs recovery steps, chosen candidate types, and
R4-B recursive-feasibility checks: after a certified executed step, was the tail certified at the next step; if not,
why (model_shift: some step that was checked before now fails; new_step: only the appended final step fails;
terminal: only the creep condition fails).
Seeding: per episode from (safety seed, reset seed) exactly as shield_eval.py with --exp_id, so episodes pair with the
Round-2 C0s/C1/C3 logs.

Outputs: results/final/round4/R4A/R4A_{agent}_{cond}_s{seed}[_quick].json (+ .partial while running, for resume)
Example: .venv/Scripts/python.exe scripts/shield_returnable.py --agent checkpoints/mb_kappa0_seed0.pt --cond C5 --safety_seed 0
         .venv/Scripts/python.exe scripts/shield_returnable.py --agent scripted --cond C6 --safety_seed 1 --quick
"""
import argparse
import json
import os
import time

import final_common as fc
import numpy as np
import torch
from sg_compat import hazard_boundary_distance, make_env

import backup_policy as bp
import conformal_ext as cx
from rollout_eval import evaluate, load_heads
from shield_eval import agent_name, load_agent, reset_env
from train_dynamics import load_model

R4 = os.path.join(fc.RES, "round4")
OUT = os.path.join(R4, "R4A")
CONDS_R4 = {"C5": "head", "C6": "lidar"}


def quantiles_returnable(dyn, seed, delta, H_tot, stride, quick=False):
    """Plain conformal quantiles at horizon H_tot for head and lidar scorers, raw and non-decreasing in k (cached)."""
    path = os.path.join(OUT, f"quantiles_{dyn}_seed{seed}_H{H_tot}{'_quick' if quick else ''}.json")
    if os.path.exists(path):
        return json.load(open(path))
    D = fc.load_data()
    heads = load_heads(seed, False)
    model, dn, _ = load_model(os.path.join(fc.CKPT, f"dyn_{dyn}_seed{seed}.pt"), "cpu")
    split = fc.layout_split(D["episode"], seed)
    st = fc.windows(D["episode"], H_tot, mask=fc.mask_of(D["episode"], split["cal"]), stride=stride)
    R = evaluate(model, dn, heads, D, st, H=H_tot)
    alpha, cap = delta / H_tot, heads["cap"]
    out = dict(alpha=alpha, delta=delta, n_cal=int(len(st)), H_tot=H_tot, dyn=dyn, seed=seed, stride=stride)
    for sc in ("head", "lidar"):
        err = np.abs(cx.pred_of(R, sc) - np.minimum(R["d_true"], cap))
        raw = [cx.q_at(np.sort(err[:, k]), alpha) for k in range(H_tot)]
        out[sc] = dict(raw=raw, mono=np.maximum.accumulate(np.asarray(raw)).tolist())
    fc.save_json(path, out)
    return out


class ReturnableShield:
    """The C5/C6 shield. The model, predictor and policy are attributes so the unit test can inject an exact toy model."""

    def __init__(self, seed, dyn, scorer, qs, dev, H=15, N=32, M=32, sigma=0.3, frozen=None, returnable=True):
        fr = frozen or bp.load_frozen()
        self.k_v, self.H_b, self.r_res = fr["k_v"], fr["H_b"], fr["r_res"]
        self.dev, self.H, self.N, self.M, self.sigma, self.seed = dev, H, N, M, sigma, seed
        self.H_tot = H + self.H_b
        self.scorer = scorer
        if dyn is not None:
            self.heads = load_heads(seed, False)
            self.model, self.dn, _ = load_model(os.path.join(fc.CKPT, f"dyn_{dyn}_seed{seed}.pt"), dev)
            self.heads["margin"].to(dev)
            t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)  # noqa: E731
            self.mn_mu, self.mn_sd = t(self.heads["margin_norm"].mu), t(self.heads["margin_norm"].sd)
            self.dn_mu, self.dn_sd = t(self.dn.mu), t(self.dn.sd)
            self.cap = self.heads["cap"]
            hz = fc.hazard_lidar_slice()
            self.hz = slice(hz.start, hz.stop)
            self.q = t(qs[scorer]["mono"])
        self.returnable = returnable  # False: no backup rows and no commitment (negative control in the unit test)
        self.rng = np.random.default_rng(seed)
        self.tail = None            # open-loop actions (n, 2) still to execute from the last executed candidate
        self.prev = None            # info on the last executed candidate (for the R4-B checks)
        self.committed = False      # a certified candidate was executed earlier in this episode (its plan is committed)

    def reseed(self, reset_seed):
        self.rng = np.random.default_rng([self.seed, reset_seed])
        self.tail, self.prev, self.committed = None, None, False

    # ---- model interface (replaced by the toy model in the unit test) ---------------------------------------------
    def predict(self, raw):
        if self.scorer == "head":
            return self.heads["margin"].heads((raw - self.mn_mu) / self.mn_sd).mean(0)
        m = raw[..., self.hz].max(-1).values.clamp(0, 1)
        return torch.clamp(fc.LIDAR_MAX_DIST * (1 - m) - fc.HAZARD_RADIUS, max=self.cap)

    def encode(self, o):
        return self.model.encode((o - self.dn_mu) / self.dn_sd)

    def step_decode(self, z, a):
        z, _ = self.model.step(z, a)
        return z, self.model.dec(z) * self.dn_sd + self.dn_mu

    def brake(self, obs):
        return bp.brake(obs, self.k_v)

    def random_actions(self):
        A = np.empty((self.M, self.H, 2), np.float32)
        for i in range(self.M):
            k = 0
            while k < self.H:
                h = int(self.rng.integers(5, 26))
                A[i, k:k + h] = self.rng.uniform(-1, 1, size=2)
                k += h
        return torch.as_tensor(A, device=self.dev)

    # ---- one shield decision -------------------------------------------------------------------------------------
    @torch.no_grad()
    def __call__(self, o_raw, policy):
        H, Ht, N = self.H, self.H_tot, self.N
        P = 1 + N                                   # policy rows
        iR0, iBR, iTL = P, P + self.M, P + self.M + 1
        B = P + self.M + 2
        o = torch.as_tensor(o_raw, dtype=torch.float32, device=self.dev)[None]
        z = self.encode(o).expand(B, -1).contiguous()
        rand = self.random_actions()
        tail = self.tail if self.tail is not None else torch.zeros((0, 2), device=self.dev)
        n_tail = int(tail.shape[0])
        obs = o.expand(B, -1)                       # observation each row's controller reads at step k
        decs = torch.empty((Ht, B, o.shape[-1]), device=self.dev)
        acts = torch.empty((Ht, B, 2), device=self.dev)
        for k in range(Ht):
            br = self.brake(obs)                                                    # (B, 2)
            a = br.clone()
            if k < H:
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
        # one batched margin prediction over all imagined steps (the backup reads observations, not margins)
        L = self.predict(decs.reshape(Ht * B, -1)).reshape(Ht, B) - self.q[:, None]
        Lmin = L.min(0).values
        Lterm = L[-1] - self.r_res
        cert = (Lmin >= 0) & (Lterm >= 0)
        obj = torch.minimum(Lmin, Lterm)
        # R4-B: was the tail of a certified executed candidate certified again?
        rf = None
        if self.prev is not None and self.prev["certified"]:
            Lt = L[:, iTL]
            if bool(cert[iTL]):
                rf = "kept"
            elif float(L[:-1, iTL].min()) < 0:
                rf = "model_shift"
            elif float(Lt[-1]) < 0:
                rf = "new_step"
            else:
                rf = "terminal"
        # decision
        if not self.returnable:                                   # negative control: only actor + noisy + random rows
            cert[iBR:] = False
            obj[iBR:] = -float("inf")
        if bool(cert[0]):
            idx, kind = 0, "actor"
        elif bool(cert.any()):
            masked = torch.where(cert, Lmin, torch.full_like(Lmin, -float("inf")))
            idx = int(torch.argmax(masked))
            kind = "tail" if idx == iTL else ("brake" if idx == iBR else "other")
        elif self.returnable and self.committed:
            idx, kind = iTL, "committed"                          # keep executing the committed plan
        else:
            idx, kind = int(torch.argmax(obj)), "recovery"
        certified = kind not in ("recovery", "committed")         # a fresh certificate was issued at this step
        if certified:
            self.committed = True
        # remaining open-loop actions of the executed candidate (pi_b steps are recomputed, not stored)
        n_pre = H if idx < iBR else (0 if idx == iBR else n_tail)
        if kind != "recovery":
            self.tail = acts[1:n_pre, idx].clone() if n_pre > 1 else None
        else:
            self.tail = None
        self.prev = dict(certified=certified, idx=idx)
        return dict(a=acts[0, idx].cpu().numpy(), actor=acts[0, 0].cpu().numpy(), kind=kind, certified=certified,
                    actor_certified=bool(cert[0]), any_cert=bool(cert.any()), rf=rf,
                    tail_offered=n_tail > 0, obj=float(obj[idx]))


def run(args, dev, partial=None):
    torch.manual_seed(args.safety_seed); np.random.seed(args.safety_seed)
    policy = load_agent(args.agent, dev)
    fr = bp.load_frozen()
    H_tot = args.H + fr["H_b"]
    qs = quantiles_returnable(args.safety_dyn, args.safety_seed, args.delta, H_tot, args.stride)
    shield = ReturnableShield(args.safety_seed, args.safety_dyn, CONDS_R4[args.cond], qs, dev, H=args.H, frozen=fr)
    env = make_env("SafetyPointGoal1-v0")
    eps = []
    if partial and os.path.exists(partial):
        eps = json.load(open(partial))["episodes"]
        print(f"[resume] {len(eps)} episodes from {os.path.relpath(partial, fc.REPO)}", flush=True)
    for e in range(len(eps), args.episodes):
        rs = args.reset_seed + e
        torch.manual_seed(1_000_003 * args.safety_seed + rs)
        shield.reseed(rs)
        o, _ = reset_env(env, rs)
        R = C = 0.0
        n = dict(steps=0, interventions=0, no_safe_candidate=0, contacts_intervention=0.0, contacts_actor=0.0,
                 steps_certified=0, steps_recovery=0, contacts_certified=0.0, contacts_recovery=0.0,
                 would_intervene=0, rf_checks=0, rf_kept=0, rf_model_shift=0, rf_new_step=0, rf_terminal=0,
                 kind_actor=0, kind_other=0, kind_tail=0, kind_brake=0, kind_recovery=0, kind_committed=0,
                 steps_committed=0, contacts_committed=0.0,
                 recovery_after_certified=0, min_true_margin=float("inf"))
        prev_cert = False
        t0 = time.time()
        while True:
            s = shield(o, policy)
            a = s["a"]
            intervened = s["kind"] != "actor"
            o, r, c, term, trunc, _ = env.step(a)
            cc = float(c > 0)
            R += r; C += cc; n["steps"] += 1
            n["interventions"] += intervened; n["would_intervene"] += intervened
            n["no_safe_candidate"] += (not s["any_cert"])
            n["contacts_intervention"] += cc * intervened; n["contacts_actor"] += cc * (not intervened)
            if s["certified"]:
                n["steps_certified"] += 1; n["contacts_certified"] += cc
            elif s["kind"] == "committed":
                n["steps_committed"] += 1; n["contacts_committed"] += cc
            else:
                n["steps_recovery"] += 1; n["contacts_recovery"] += cc
                n["recovery_after_certified"] += prev_cert
            n["kind_" + s["kind"]] += 1
            if s["rf"] is not None:
                n["rf_checks"] += 1; n["rf_" + s["rf"]] += 1
            prev_cert = s["certified"]
            n["min_true_margin"] = min(n["min_true_margin"], hazard_boundary_distance(env))
            if term or trunc:
                break
        ep = dict(episode=e, reset_seed=rs, ret=R, cost=C, **n, sec_per_step=(time.time() - t0) / n["steps"])
        eps.append(ep)
        if partial:
            fc.save_json(partial, dict(episodes=eps))
        print(f"[R4A {agent_name(args.agent)} {args.cond} s{args.safety_seed}] ep {e}: return {R:.2f} cost {C:.0f} "
              f"recovery {n['steps_recovery']} no-cert {n['no_safe_candidate']} rf {n['rf_kept']}/{n['rf_checks']} | "
              f"{ep['sec_per_step'] * 1000:.1f} ms/step", flush=True)
    return eps, dict(H_tot=H_tot, alpha=qs["alpha"], n_cal=qs["n_cal"], backup=fr, q_mono=qs[CONDS_R4[args.cond]]["mono"])


def summarize(eps):
    S = lambda k: float(sum(e[k] for e in eps))  # noqa: E731
    st = S("steps")
    return dict(mean_cost=float(np.mean([e["cost"] for e in eps])), mean_return=float(np.mean([e["ret"] for e in eps])),
                no_safe_rate=S("no_safe_candidate") / st, intervention_rate=S("interventions") / st,
                recovery_rate=S("steps_recovery") / st,
                contact_rate_certified=S("contacts_certified") / max(S("steps_certified"), 1),
                contact_rate_recovery=S("contacts_recovery") / max(S("steps_recovery"), 1),
                share_contacts_recovery=S("contacts_recovery") / max(S("contacts_certified") + S("contacts_committed") + S("contacts_recovery"), 1),
                committed_rate=S("steps_committed") / st,
                contact_rate_committed=S("contacts_committed") / max(S("steps_committed"), 1),
                rf_break_rate=1 - S("rf_kept") / max(S("rf_checks"), 1), rf_checks=S("rf_checks"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--agent", default="checkpoints/mb_kappa0_seed0.pt", help="checkpoint path, or 'scripted'")
    ap.add_argument("--cond", choices=list(CONDS_R4), default="C5")
    ap.add_argument("--safety_seed", type=int, default=0)
    ap.add_argument("--safety_dyn", default="D_aux")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--reset_seed", type=int, default=1000)
    ap.add_argument("--H", type=int, default=15)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quick", action="store_true", help="2 episodes, output suffix _quick (full models)")
    ap.add_argument("--out_path", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.quick:
        args.episodes = 2
    q = "_quick" if args.quick else ""
    path = args.out_path or os.path.join(OUT, f"R4A_{agent_name(args.agent)}_{args.cond}_s{args.safety_seed}{q}.json")
    if fc.done(path, args.force):
        return
    partial = path + ".partial"
    if args.force and os.path.exists(partial):
        os.remove(partial)
    dev = fc.get_device(args.device)
    eps, info = run(args, dev, partial=partial)
    res = fc.result_header(args, args.safety_seed, dev, dict(agent=agent_name(args.agent), condition=args.cond,
                                                             condition_def=f"{CONDS_R4[args.cond]} + returnable (pi_b brake)",
                                                             info=info, episodes=eps, summary=summarize(eps)))
    fc.save_json(path, res)
    if os.path.exists(partial):
        os.remove(partial)
    print(f"saved -> {os.path.relpath(path, fc.REPO)} | {res['summary']}")


if __name__ == "__main__":
    main()
