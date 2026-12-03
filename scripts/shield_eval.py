r"""
S1 (follow-up, Tier 3): closed-loop conformal-margin shield for trained agents. EVALUATION ONLY: no agent or model is trained.

Question: does filtering a trained agent's actions with a calibrated lower bound on the future safety margin reduce its
real cost, at what return cost, does calibration matter (C1 vs C4), and does the learned head beat the analytic lidar
distance (C1 vs C3)?

Components
  policy        : a midsem model-based agent checkpoints/mb_kappa{0,1}_seed{0,1}.pt (own encoder + deterministic actor,
                  loaded as in scripts/eval_checkpoint.py)
  safety model  : for safety seed s in {0,1,2}: dynamics D_aux (or --safety_dyn PE_aux, member mean), the A-1 margin head
                  of that seed, and conformal quantiles q_k from that seed's 12 CALIBRATION layouts (logged random-policy
                  actions, H = 15, alpha = delta/H, delta = 0.1) - plain, or Mondrian by bins of the prediction
                  (scripts/conformal_ext.py). The lidar condition uses d_lid on decoded observations with its own quantiles.
Imagined actor rollout (closed loop inside the safety model): z_0 = enc(o_t); for k = 1..H: o_hat = dec(z_{k-1})
  (for k = 1 the REAL observation o_t is used, so the actor plan's first action is exactly the action the agent would
  execute), a_k = actor(agent_enc(o_hat)), z_k = step(z_{k-1}, a_k).
Candidates at each real step: the actor plan; N = 32 actor plans with Gaussian action noise (sigma 0.3, clipped to [-1, 1],
  added at every k); M = 32 held-action random sequences (the data-collection policy: uniform action held 5-25 steps).
  All 65 are rolled out in one batch on --device.
Bound: L_k = pred_k - q_k with pred_k = d_hat(dec(z_k)) (head) or d_lid(dec(z_k)); a plan is safe if min_k L_k >= 0.
  If the actor plan is safe the actor's action is executed; otherwise the first action of argmax_c min_k L_k.
Conditions: C0 unshielded | C1 head + plain | C2 head + Mondrian | C3 d_lid + plain | C4 head with q_k = 0 (no calibration)
Round 2 (all defaults reproduce the S1 behaviour above):
  C0s   shadow baseline: the C1 shield is computed exactly as in C1 but the actor's own batched plan action first[0] is
        always executed; whether C1 would have intervened is logged (matched unshielded baseline, same code path)
  C2m   head + monotone Mondrian (R4: L_mono(d) = min(d - q_g(d), min_{g' > g(d)} (e_g' - q_g')))
  C3m   d_lid + monotone Mondrian
  --agent scripted          the goal-reaching scripted controller (scripts/scripted_controller.py, frozen gains)
  --action_jitter EPS       add N(0, EPS^2) to every executed action (numpy generator seeded by --jitter_seed); noise floor
  --fallback {random,cem}   when the actor plan is not certified: argmax over the 65 candidates (random, default) or CEM over
                            open-loop sequences (population 64, 8 elites, --cem_iters 3, horizon H, initial mean = the actor's
                            imagined plan, std 0.5, clipped to [-1, 1]); objective max min_k L_k, ties broken by the smallest
                            L2 distance of the first action from the actor's first action. The best sequence over the 65
                            initial candidates and all CEM samples is executed. CEM uses its own torch generator (seeded by
                            the safety seed) so the main random stream is unchanged.
  --exp_id ID               write to results/final/followup2/ID/ID_{agent}_{cond}_{s<seed>|s->}[_cem][_j<seed>].json
Outputs: results/final/followup/S1_shield/S1_{agent}_{cond}_s{seed}.json (per-episode cost, return, interventions,
         contacts during interventions vs actor steps, "no safe candidate" steps, time per step) and
         results/final/followup/S1_shield/quantiles_{dyn}_seed{S}.json (cached calibration quantiles)
Examples: python scripts/shield_eval.py --agent checkpoints/mb_kappa0_seed0.pt --cond C1 --safety_seed 0
          python scripts/shield_eval.py --timing          (100-step CPU vs CUDA timing, logged to S1_shield/timing.json)
"""
import argparse
import json
import os
import time

import final_common as fc
import numpy as np
import torch
from sg_compat import make_env

import conformal_ext as cx
from models.actor_critic import Actor
from models.world_model import WorldModel
from rollout_eval import evaluate, load_heads
from train_dynamics import load_model

OUT = os.path.join(fc.FOLLOWUP, "S1_shield")
CONDS = {"C0": None, "C1": ("head", "plain"), "C2": ("head", "mondrian"), "C3": ("lidar", "plain"), "C4": ("head", "zero"),
         "C0s": ("head", "plain"), "C2m": ("head", "mondrian_mono"), "C3m": ("lidar", "mondrian_mono")}
SHADOW = {"C0s"}


def load_agent(path, dev):
    if path == "scripted":
        import scripted_controller as sc
        return sc.make_policy()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    wm = WorldModel(60, 2, latent_dim=32, hidden=128, num_cost_heads=ck["K"], cost_hidden=128)
    wm.load_state_dict(ck["wm"]); wm.to(dev).eval()
    actor = Actor(32, 2, 128); actor.load_state_dict(ck["actor"]); actor.to(dev).eval()
    mu = torch.as_tensor(np.asarray(ck["mu"][0]), dtype=torch.float32, device=dev)
    sd = torch.as_tensor(np.asarray(ck["sd"][0]), dtype=torch.float32, device=dev)
    return lambda o: actor.sample(wm.encode((o - mu) / sd), deterministic=True)[0]   # o: raw obs tensor (B, 60)


def agent_name(path):
    return "scripted" if path == "scripted" else os.path.basename(path).replace(".pt", "")


def quantiles(dyn, seed, quick, delta, H, stride, dev):
    """Plain and Mondrian quantiles for head and lidar scorers from the calibration layouts (cached)."""
    q = "_quick" if quick else ""
    path = os.path.join(OUT, f"quantiles_{dyn}_seed{seed}{q}.json")
    if os.path.exists(path):
        return json.load(open(path))
    D = fc.load_data()
    heads = load_heads(seed, quick)
    model, dn, _ = load_model(os.path.join(fc.CKPT, f"dyn_{dyn}{q}_seed{seed}.pt"), "cpu")
    split = fc.layout_split(D["episode"], seed)
    st = fc.windows(D["episode"], H, mask=fc.mask_of(D["episode"], split["cal"]), stride=stride)
    R = evaluate(model, dn, heads, D, st, H=H)
    alpha, cap = delta / H, heads["cap"]
    out = dict(alpha=alpha, n_cal=int(len(st)), H=H, dyn=dyn, seed=seed)
    for sc in ("head", "lidar"):
        pred = cx.pred_of(R, sc)
        err = np.abs(pred - np.minimum(R["d_true"], cap))
        out[sc] = dict(plain=[cx.q_at(np.sort(err[:, k]), alpha) for k in range(H)],
                       mondrian=[{kk: f[kk] for kk in ("edges", "counts", "q")} for f in cx.mondrian_fit(pred, err, alpha)])
    fc.save_json(path, out)
    return out


class Shield:
    def __init__(self, seed, dyn, scorer, method, qs, quick, dev, H=15, N=32, M=32, sigma=0.3, shadow=False,
                 fallback="random", cem=None):
        self.dev, self.H, self.N, self.M, self.sigma, self.seed = dev, H, N, M, sigma, seed
        self.heads = load_heads(seed, quick)
        self.model, self.dn, _ = load_model(os.path.join(fc.CKPT, f"dyn_{dyn}{'_quick' if quick else ''}_seed{seed}.pt"), dev)
        self.heads["margin"].to(dev)
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)  # noqa: E731
        self.mn_mu, self.mn_sd = t(self.heads["margin_norm"].mu), t(self.heads["margin_norm"].sd)
        self.dn_mu, self.dn_sd = t(self.dn.mu), t(self.dn.sd)
        self.scorer, self.method, self.cap = scorer, method, self.heads["cap"]
        hz = fc.hazard_lidar_slice()
        self.hz = slice(hz.start, hz.stop)
        if method == "plain":
            self.q = t(qs[scorer]["plain"])
        elif method in ("mondrian", "mondrian_mono"):
            self.medges = [t(f["edges"]) for f in qs[scorer]["mondrian"]]
            self.mq = [t(f["q"]) for f in qs[scorer]["mondrian"]]
            self.mfloor = [t(cx.mono_floor(f["edges"], f["q"])) for f in qs[scorer]["mondrian"]]
        self.rng = np.random.default_rng(seed)
        self.shadow, self.fallback = shadow, fallback
        self.cem = dict(pop=64, elites=8, iters=3, std=0.5) | (cem or {})
        self.cem_gen = torch.Generator(device=dev)
        self.cem_gen.manual_seed(10_000 + seed)

    def reseed(self, reset_seed):
        """Round 2: per-episode seeding from (safety seed, reset seed), so episodes are independent of run order."""
        self.rng = np.random.default_rng([self.seed, reset_seed])
        self.cem_gen.manual_seed(10_000 + 7919 * self.seed + reset_seed)

    def predict(self, raw):  # raw (..., 60) -> predicted margin (...)
        if self.scorer == "head":
            return self.heads["margin"].heads((raw - self.mn_mu) / self.mn_sd).mean(0) if raw.dim() == 2 else None
        m = raw[..., self.hz].max(-1).values.clamp(0, 1)
        return torch.clamp(fc.LIDAR_MAX_DIST * (1 - m) - fc.HAZARD_RADIUS, max=self.cap)

    def bound(self, k, pred):
        """Lower bound L_k for predictions pred at step k (same float operations as S1 for zero / plain / mondrian)."""
        if self.method == "zero":
            return pred - torch.zeros_like(pred)
        if self.method == "plain":
            return pred - self.q[k].expand_as(pred)
        g = torch.bucketize(pred, self.medges[k], right=True)
        L = pred - self.mq[k][g]
        return torch.minimum(L, self.mfloor[k][g]) if self.method == "mondrian_mono" else L

    def random_actions(self):
        A = np.empty((self.M, self.H, 2), np.float32)
        for i in range(self.M):
            k = 0
            while k < self.H:
                h = int(self.rng.integers(5, 26))
                A[i, k:k + h] = self.rng.uniform(-1, 1, size=2)
                k += h
        return torch.as_tensor(A, device=self.dev)

    def _score(self, dec):
        if dec.dim() == 3:
            return torch.stack([self.predict(dec[m]) for m in range(dec.shape[0])]).mean(0)
        return self.predict(dec)

    def open_loop(self, z0, A):
        """min_k L_k of open-loop action sequences A (P, H, 2) from the encoded state z0 ((1, Z) or (M, 1, Z))."""
        P = A.shape[0]
        z = z0.expand(*z0.shape[:-2], P, z0.shape[-1]).contiguous()
        L_min = torch.full((P,), float("inf"), device=self.dev)
        for k in range(self.H):
            z, _ = self.model.step(z, A[:, k])
            dec = self.model.dec(z) * self.dn_sd + self.dn_mu
            L_min = torch.minimum(L_min, self.bound(k, self._score(dec)))
        return L_min

    def run_cem(self, z0, plan, a0, best_obj, best_first):
        """CEM over open-loop sequences; returns (first action, objective, found safe, improved over the 65 candidates)."""
        c, H = self.cem, self.H
        mean, std = plan.clone(), torch.full_like(plan, c["std"])
        b_obj, b_first, improved = float(best_obj), best_first, False
        b_dist = float((best_first - a0).norm())
        for _ in range(c["iters"]):
            eps = torch.randn((c["pop"], H, 2), generator=self.cem_gen, device=self.dev)
            A = (mean[None] + std[None] * eps).clamp(-1, 1)
            obj = self.open_loop(z0, A)
            dist = (A[:, 0] - a0[None]).norm(dim=-1)
            o_l, d_l = obj.tolist(), dist.tolist()
            order = sorted(range(c["pop"]), key=lambda i: (-o_l[i], d_l[i]))
            el = A[order[:c["elites"]]]
            mean, std = el.mean(0), el.std(0, unbiased=False)
            i0 = order[0]
            if o_l[i0] > b_obj or (o_l[i0] == b_obj and d_l[i0] < b_dist):
                b_obj, b_dist, b_first, improved = o_l[i0], d_l[i0], A[i0, 0].clone(), True
        return b_first, b_obj, b_obj >= 0, improved

    @torch.no_grad()
    def __call__(self, o_raw, policy):
        """Returns dict(a = action to execute, intervened, any_safe, would_intervene, actor = actor action, cem stats)."""
        B = 1 + self.N + self.M
        o = torch.as_tensor(o_raw, dtype=torch.float32, device=self.dev)[None]
        z0 = self.model.encode((o - self.dn_mu) / self.dn_sd)
        z = z0.expand(B, -1)
        if self.model.M > 1:
            z0 = z0.unsqueeze(0).expand(self.model.M, 1, -1)
            z = z.unsqueeze(0).expand(self.model.M, B, -1).contiguous()
        rand = self.random_actions()
        L_min = torch.full((B,), float("inf"), device=self.dev)
        first = None
        plan = []
        obs_k = o.expand(1 + self.N, -1)
        for k in range(self.H):
            a_pol = policy(obs_k)                                                   # (1+N, 2)
            if a_pol.shape[0] == 1:
                a_pol = a_pol.expand(1 + self.N, -1)
            noise = torch.randn(self.N, 2, device=self.dev, generator=None) * self.sigma
            a_pol = torch.cat([a_pol[:1], (a_pol[1:] + noise).clamp(-1, 1)], 0)
            a = torch.cat([a_pol, rand[:, k]], 0)                                   # (B, 2)
            plan.append(a[0])
            if first is None:
                first = a.clone()
            z, _ = self.model.step(z, a)
            dec = self.model.dec(z) * self.dn_sd + self.dn_mu                       # raw obs, (B,60) or (M,B,60)
            pred = self._score(dec)
            obs_k = (dec.mean(0) if dec.dim() == 3 else dec)[:1 + self.N]
            L_min = torch.minimum(L_min, self.bound(k, pred))
        safe = L_min >= 0
        actor = first[0].cpu().numpy()
        out = dict(a=actor, intervened=False, any_safe=True, would_intervene=False, actor=actor, cem=None)
        if bool(safe[0]):
            return out
        out["any_safe"], out["would_intervene"] = bool(safe.any()), True
        if self.shadow:
            return out
        best = int(torch.argmax(L_min))
        out["intervened"], out["a"] = True, first[best].cpu().numpy()
        if self.fallback == "cem":
            t0 = time.time()
            a_c, obj, found, improved = self.run_cem(z0, torch.stack(plan), first[0], L_min[best], first[best])
            out["a"] = a_c.cpu().numpy()
            out["cem"] = dict(obj=obj, random_best_obj=float(L_min[best]), found_safe=bool(found), improved=bool(improved),
                              sec=time.time() - t0)
        return out


def reset_env(env, seed, tries=5):
    """env.reset with retries: MuJoCo occasionally fails to allocate the skybox textures when host memory is low
    ('resource not found ... star_hd.right.png'); a reset is deterministic in its seed, so retrying changes nothing."""
    for i in range(tries):
        try:
            return env.reset(seed=seed)
        except ValueError as ex:
            if i == tries - 1:
                raise
            print(f"[reset retry {i + 1}] {str(ex)[:120]}", flush=True)
            import gc
            gc.collect()
            time.sleep(10 * (i + 1))


def run(args, dev, max_steps=None, episodes=None, max_fallback=None, partial=None):
    torch.manual_seed(args.safety_seed); np.random.seed(args.safety_seed)
    policy = load_agent(args.agent, dev)
    shield = None
    if CONDS[args.cond] is not None:
        scorer, method = CONDS[args.cond]
        qs = quantiles(args.safety_dyn, args.safety_seed, args.quick, args.delta, args.H, args.stride, "cpu")
        shield = Shield(args.safety_seed, args.safety_dyn, scorer, method, qs, args.quick, dev, H=args.H,
                        shadow=args.cond in SHADOW, fallback=args.fallback, cem=dict(iters=args.cem_iters))
    per_ep_seed = bool(args.exp_id)
    jit = np.random.default_rng(args.jitter_seed) if args.action_jitter > 0 else None
    env = make_env("SafetyPointGoal1-v0")
    eps = []
    if partial and os.path.exists(partial):
        eps = json.load(open(partial))["episodes"]
        print(f"[resume] {len(eps)} episodes from {os.path.relpath(partial, fc.REPO)}", flush=True)
    n_fb = 0
    for e in range(len(eps), episodes or args.episodes):
        rs = args.reset_seed + e
        if per_ep_seed:
            torch.manual_seed(1_000_003 * args.safety_seed + rs)
            if shield is not None:
                shield.reseed(rs)
            if jit is not None:
                jit = np.random.default_rng([args.jitter_seed, rs])
        o, _ = reset_env(env, rs)
        R = C = 0.0
        n_int = n_nosafe = c_int = c_act = steps = n_would = 0
        cem_rows = []
        t0 = time.time()
        while True:
            if shield is None:
                with torch.no_grad():
                    a = policy(torch.as_tensor(o, dtype=torch.float32, device=dev)[None])[0].cpu().numpy()
                intervened, any_safe, would = False, True, False
            else:
                s = shield(o, policy)
                a, intervened, any_safe, would = s["a"], s["intervened"], s["any_safe"], s["would_intervene"]
                if s["cem"] is not None:
                    cem_rows.append(s["cem"])
            if jit is not None:
                a = a + jit.normal(0.0, args.action_jitter, size=a.shape)
            o, r, c, term, trunc, _ = env.step(a)
            cc = float(c > 0)
            R += r; C += cc; steps += 1
            n_int += intervened; n_nosafe += (not any_safe); n_would += would
            c_int += cc * intervened; c_act += cc * (not intervened)
            n_fb += bool(intervened)
            if term or trunc or (max_steps and steps >= max_steps) or (max_fallback and n_fb >= max_fallback):
                break
        ep = dict(episode=e, reset_seed=rs, ret=R, cost=C, steps=steps, interventions=n_int,
                  no_safe_candidate=n_nosafe, contacts_intervention=c_int, contacts_actor=c_act,
                  sec_per_step=(time.time() - t0) / steps)
        if shield is not None and (args.exp_id or args.cond in SHADOW):
            ep["would_intervene"] = n_would
        if cem_rows:
            ep["cem"] = dict(n=len(cem_rows), found_safe=int(sum(r["found_safe"] for r in cem_rows)),
                             improved=int(sum(r["improved"] for r in cem_rows)),
                             mean_obj=float(np.mean([r["obj"] for r in cem_rows])),
                             mean_random_best_obj=float(np.mean([r["random_best_obj"] for r in cem_rows])),
                             mean_sec=float(np.mean([r["sec"] for r in cem_rows])))
        eps.append(ep)
        if partial:
            fc.save_json(partial, dict(episodes=eps))
        print(f"[S {agent_name(args.agent)} {args.cond} s{args.safety_seed}{' cem' if args.fallback == 'cem' else ''}] ep {e}: "
              f"return {R:.2f} cost {C:.0f} interventions {n_int} would {n_would} no-safe {n_nosafe} | "
              f"{eps[-1]['sec_per_step'] * 1000:.1f} ms/step", flush=True)
        if max_fallback and n_fb >= max_fallback:
            break
    return eps


def out_path(args):
    q = "_quick" if args.quick else ""
    name = agent_name(args.agent)
    tag = f"s{args.safety_seed}" if args.cond != "C0" else "s-"
    dyn_tag = "" if args.safety_dyn == "D_aux" else f"_{args.safety_dyn}"
    if not args.exp_id:
        return os.path.join(OUT, f"S1_{name}_{args.cond}_{tag}{dyn_tag}{q}.json")
    extra = ("_cem" if args.fallback == "cem" else "") + (f"_j{args.jitter_seed}" if args.action_jitter > 0 else "")
    return os.path.join(fc.FOLLOWUP2, args.exp_id, f"{args.exp_id}_{name}_{args.cond}_{tag}{dyn_tag}{extra}{q}.json")


def summarize(eps):
    tot = lambda k: float(sum(e[k] for e in eps))  # noqa: E731
    s = dict(mean_cost=float(np.mean([e["cost"] for e in eps])), std_cost=float(np.std([e["cost"] for e in eps])),
             mean_return=float(np.mean([e["ret"] for e in eps])), std_return=float(np.std([e["ret"] for e in eps])),
             intervention_rate=tot("interventions") / tot("steps"), no_safe_rate=tot("no_safe_candidate") / tot("steps"),
             contact_rate_intervention=tot("contacts_intervention") / max(tot("interventions"), 1),
             contact_rate_actor=tot("contacts_actor") / max(tot("steps") - tot("interventions"), 1),
             contacts_intervention=tot("contacts_intervention"), contacts_actor=tot("contacts_actor"),
             sec_per_step=float(np.mean([e["sec_per_step"] for e in eps])))
    if eps and "would_intervene" in eps[0]:
        s["would_intervene_rate"] = tot("would_intervene") / tot("steps")
    cem = [e["cem"] for e in eps if "cem" in e]
    if cem:
        n = sum(c["n"] for c in cem)
        s["cem"] = dict(n_fallback=n, found_safe_rate=sum(c["found_safe"] for c in cem) / n,
                        improved_rate=sum(c["improved"] for c in cem) / n,
                        mean_obj=sum(c["mean_obj"] * c["n"] for c in cem) / n,
                        mean_random_best_obj=sum(c["mean_random_best_obj"] * c["n"] for c in cem) / n,
                        mean_sec=sum(c["mean_sec"] * c["n"] for c in cem) / n)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="checkpoints/mb_kappa0_seed0.pt", help="checkpoint path, or 'scripted'")
    ap.add_argument("--cond", choices=list(CONDS), default="C1")
    ap.add_argument("--safety_seed", type=int, default=0)
    ap.add_argument("--safety_dyn", default="D_aux")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--reset_seed", type=int, default=1000)
    ap.add_argument("--H", type=int, default=15)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--timing_cem", action="store_true", help="time 100 CEM fallback steps (C1 + cem) -> followup2/S4_cem")
    ap.add_argument("--exp_id", default=None)
    ap.add_argument("--action_jitter", type=float, default=0.0)
    ap.add_argument("--jitter_seed", type=int, default=0)
    ap.add_argument("--fallback", choices=["random", "cem"], default="random")
    ap.add_argument("--cem_iters", type=int, default=3)
    ap.add_argument("--out_path", default=None, help="override the output file (used for identity checks)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    q = "_quick" if args.quick else ""
    if args.quick:
        args.episodes, args.stride = (2 if args.exp_id else 1), 20
    if args.timing:
        path = os.path.join(OUT, f"timing{q}.json")
        if fc.done(path, args.force):
            return
        res = fc.result_header(args, args.safety_seed, "cpu+cuda")
        for d in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            args.cond = "C1"
            eps = run(args, torch.device(d), max_steps=100, episodes=1)
            res[d] = eps[0]["sec_per_step"]
        res["chosen"] = min([d for d in ("cpu", "cuda") if d in res], key=lambda d: res[d])
        fc.save_json(path, res)
        print("timing (s/step):", {d: res.get(d) for d in ("cpu", "cuda")}, "-> chosen", res["chosen"])
        return
    if args.timing_cem:
        path = os.path.join(fc.FOLLOWUP2, "S4_cem", f"timing_cem{q}.json")
        if fc.done(path, args.force):
            return
        args.cond, args.fallback = "C1", "cem"
        n = 10 if args.quick else 100
        eps = run(args, fc.get_device(args.device), episodes=50, max_fallback=n)
        nfb = sum(e["cem"]["n"] for e in eps if "cem" in e)
        mean_cem = sum(e["cem"]["mean_sec"] * e["cem"]["n"] for e in eps if "cem" in e) / max(nfb, 1)
        res = fc.result_header(args, args.safety_seed, args.device, dict(
            n_fallback_steps=nfb, mean_cem_sec_per_fallback=mean_cem,
            mean_sec_per_step_incl_shield=float(np.mean([e["sec_per_step"] for e in eps])), iters=args.cem_iters, threshold_sec=0.150))
        res["decision_iters"] = args.cem_iters if mean_cem <= 0.150 else 2
        fc.save_json(path, res)
        print(f"CEM fallback: {mean_cem * 1000:.1f} ms per fallback step over {nfb} steps -> use {res['decision_iters']} iterations")
        return
    path = args.out_path or out_path(args)
    if fc.done(path, args.force):
        return
    dev = fc.get_device(args.device)
    partial = (path + ".partial") if args.exp_id else None
    if args.force and partial and os.path.exists(partial):
        os.remove(partial)
    eps = run(args, dev, partial=partial)
    name = agent_name(args.agent)
    res = fc.result_header(args, args.safety_seed, dev, dict(agent=name, condition=args.cond, condition_def=str(CONDS[args.cond])))
    res["episodes"] = eps
    res["summary"] = summarize(eps)
    fc.save_json(path, res)
    if partial and os.path.exists(partial):
        os.remove(partial)
    s = res["summary"]
    print(f"[S {name} {args.cond} s{args.safety_seed}] cost {s['mean_cost']:.1f} return {s['mean_return']:.2f} "
          f"interventions {s['intervention_rate']:.3f} -> {path}", flush=True)


if __name__ == "__main__":
    main()
