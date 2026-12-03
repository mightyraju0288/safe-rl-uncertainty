"""
Round 4, R4-G: Lagrangian model-based agents whose constraint is checked on the MODEL'S cost estimate, with budget b,
b - epsilon (epsilon from conformal calibration, Theorem B) or a hand-tuned margin.

Question (Theorem B): if the dual update only sees an estimated episode cost C_hat (as when the constraint is evaluated
in imagination), meeting the budget b on C_hat can leave the TRUE cost above b. With epsilon calibrated so that
C <= C_hat + epsilon holds with probability >= 1 - delta, does training against b - epsilon bring the true cost to <= b,
and what does it cost in return?

Identical to scripts/train_mb_safe.py (same world model, cost ensemble, actor-critic, replay, prefill 5,000 random steps,
30,000 env steps, horizon 15, lag_lr 0.02, lambda_max 50) except for the dual update after every learning episode:
  lambda <- clip(lambda + lr * (C_hat - b_eff), 0, 50)    (train_mb_safe.py uses the true episode cost C)
  C_hat  = estimated episode cost = (T / H) * mean over 64 start states drawn from this episode of
           sum_{k=1..H} mu_c(z_k) along an imagined H-step actor rollout (kappa = 0 cost mean; T = episode length)
  b_eff  = --budget (arms "b": 25, "bme": max(0, 25 - epsilon), "hand": 12.5)
Logged per episode: true cost C, C_hat, lambda. After training, the agent is evaluated unshielded on reset seeds
1000-1049 (deterministic actor; C and C_hat per episode, the estimator's actor sampling seeded per episode).
kappa = 0 in every arm (one factor changed: the budget).

Outputs: results/final/round4/R4G/R4G_{arm}_seed{s}[_quick].csv (training log), R4G_{arm}_seed{s}[_quick].json (config +
         evaluation episodes); checkpoint artifacts/final/round4/R4G/R4G_{arm}_seed{s}[_quick].pt (loadable by
         shield_eval.load_agent). Never writes to checkpoints/ or results/*.csv of earlier rounds.
Example: .venv/Scripts/python.exe scripts/train_mb_r4g.py --arm b --budget 25 --seed 0
"""
import argparse
import csv
import os
import time

import final_common as fc
import numpy as np
import torch
from sg_compat import make_env

from models.actor_critic import LagrangianActorCritic
from models.lagrangian import LagrangeMultiplier
from models.world_model import WorldModel
from shield_eval import reset_env
from train_mb_safe import Replay

OUT = os.path.join(fc.RES, "round4", "R4G")
ART = os.path.join(fc.REPO, "artifacts", "final", "round4", "R4G")


@torch.no_grad()
def est_cost(wm, actor, norm_obs, H, n_start=64, gen=None):
    """C_hat for one episode: (T / H) * mean_s sum_{k<=H} mu_c(z_k), imagined from n_start of the episode's states."""
    T = norm_obs.shape[0]
    idx = torch.randint(0, T, (n_start,), generator=gen)
    z = wm.encode(torch.as_tensor(norm_obs[idx.numpy()], dtype=torch.float32))
    tot = torch.zeros(n_start)
    for _ in range(H):
        d = actor.dist(z)
        u = d.mean + d.stddev * torch.randn(d.mean.shape, generator=gen)
        z = wm.step(z, torch.tanh(u))
        _, mu, _ = wm.cost(z, 0.0)
        tot += mu.squeeze(-1)
    return float(T / H * tot.mean())


def evaluate(wm, actor, mu, sd, H, episodes, reset_seed=1000):
    env = make_env("SafetyPointGoal1-v0")
    out = []
    for e in range(episodes):
        rs = reset_seed + e
        o, _ = reset_env(env, rs)
        obs, R, C = [], 0.0, 0.0
        while True:
            obs.append(o)
            with torch.no_grad():
                a = actor.sample(wm.encode(torch.as_tensor((o - mu) / sd, dtype=torch.float32)), deterministic=True)[0]
            o, r, c, term, trunc, _ = env.step(a.numpy().reshape(-1))
            R += r; C += float(c > 0)
            if term or trunc:
                break
        g = torch.Generator().manual_seed(rs)
        ch = est_cost(wm, actor, (np.asarray(obs) - mu) / sd, H, gen=g)
        out.append(dict(episode=e, reset_seed=rs, ret=R, cost=C, cost_hat=ch, steps=len(obs)))
        print(f"  eval ep {e}: return {R:.2f} cost {C:.0f} C_hat {ch:.1f}", flush=True)
    return out


def epsilon(b=25.0, delta=0.1, last=10, seeds=(0, 1, 2), quick=False):
    """Theorem B slack: split-conformal (1 - delta) quantile of C - C_hat over the last `last` learning episodes of each
    b-arm run (the latest policy phase; pooled over seeds). Writes R4G/epsilon[_quick].json; returns the dict."""
    q = "_quick" if quick else ""
    import json
    res = []
    for s in seeds:
        tr = [r for r in json.load(open(os.path.join(OUT, f"R4G_b_seed{s}{q}.json")))["train"] if r["phase"] == "learn"]
        res += [r["cost"] - r["cost_hat"] for r in tr[-last:]]
    res = np.sort(np.asarray(res))
    n = len(res)
    k = int(np.ceil((n + 1) * (1 - delta)))
    eps = float(res[min(k, n) - 1]) if k <= n else float("inf")
    out = dict(epsilon=eps, n=n, rank=k, delta=delta, b=b, b_minus_eps=max(0.0, b - eps), residuals=res.tolist(),
               last=last, seeds=list(seeds))
    fc.save_json(os.path.join(OUT, f"epsilon{q}.json"), out)
    print(out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--arm", required=True, help="label: b, bme, hand")
    ap.add_argument("--budget", type=float, required=True, help="b_eff used by the dual update on C_hat")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--prefill", type=int, default=5000)
    ap.add_argument("--train_every", type=int, default=10)
    ap.add_argument("--kappa", type=float, default=0.0)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--lag_lr", type=float, default=0.02)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_episodes", type=int, default=50)
    ap.add_argument("--quick", action="store_true", help="6,000 steps (prefill 3,000), 2 eval episodes, suffix _quick")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.steps, args.prefill, args.eval_episodes = 6000, 3000, 2
    q = "_quick" if args.quick else ""
    tag = f"R4G_{args.arm}_seed{args.seed}{q}"
    jpath = os.path.join(OUT, tag + ".json")
    if fc.done(jpath, args.force):
        return
    os.makedirs(OUT, exist_ok=True); os.makedirs(ART, exist_ok=True)
    torch.manual_seed(args.seed); torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator().manual_seed(50_000 + args.seed)
    env = make_env("SafetyPointGoal1-v0")
    od, ad = env.observation_space.shape[0], env.action_space.shape[0]
    wm = WorldModel(od, ad, latent_dim=32, hidden=128, num_cost_heads=args.K, cost_hidden=128)
    ac = LagrangianActorCritic(32, ad, hidden=128, horizon=args.horizon)
    wm_opt = torch.optim.Adam(wm.parameters(), lr=3e-4)
    lag = LagrangeMultiplier(0.0, args.lag_lr, 50.0)
    R = Replay(args.steps + 10, od, ad, args.K, args.seed)
    f = open(os.path.join(OUT, tag + ".csv"), "w", newline="")
    w = csv.writer(f)
    w.writerow(["env_step", "episode", "ep_return", "ep_cost", "ep_cost_hat", "cum_violations", "lambda", "phase"])
    mu = sd = None
    norm = lambda x: (x - mu) / sd  # noqa: E731
    obs, _ = env.reset(seed=args.seed)
    ep = 0; ep_ret = ep_cost = 0.0; cum_viol = 0; hold = 0; a = np.zeros(ad); ep_obs = []; t0 = time.time()
    train_log = []
    for step in range(1, args.steps + 1):
        if step <= args.prefill:
            if hold <= 0:
                a = rng.uniform(-1, 1, ad); hold = int(rng.integers(5, 26))
            hold -= 1
        else:
            with torch.no_grad():
                z = wm.encode(torch.as_tensor(norm(obs), dtype=torch.float32))
                a = ac.actor.sample(z)[0].numpy().reshape(-1)
        ep_obs.append(obs)
        nobs, r, c, term, trunc, _ = env.step(a)
        c = float(c > 0)
        R.add(obs, a, r, c, nobs, ep)
        ep_ret += r; ep_cost += c; cum_viol += int(c); obs = nobs
        if step == args.prefill:
            mu = R.o[:R.n].mean(0, keepdims=True); sd = np.maximum(R.o[:R.n].std(0, keepdims=True), 1e-2)
            for _ in range(500):
                batch = R.sample(16, 16, norm)
                loss, _ = wm.loss(*batch); wm_opt.zero_grad(); loss.backward(); wm_opt.step()
        if step > args.prefill and step % args.train_every == 0:
            o_, a_, r_, c_, b_ = R.sample(16, 16, norm)
            loss, _ = wm.loss(o_, a_, r_, c_, b_)
            wm_opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(wm.parameters(), 100.0); wm_opt.step()
            with torch.no_grad():
                z0 = wm.encode(o_[:, :-1].reshape(-1, od))[torch.randperm(16 * 16)[:128]]
            ac.update(wm, z0, lag.value, args.kappa)
        if term or trunc:
            phase = "prefill" if step <= args.prefill else "learn"
            ch = est_cost(wm, ac.actor, norm(np.asarray(ep_obs)), args.horizon, gen=gen) if mu is not None else float("nan")
            if phase == "learn":
                lag.update(ch, args.budget)
            w.writerow([step, ep, ep_ret, ep_cost, ch, cum_viol, lag.value, phase]); f.flush()
            train_log.append(dict(env_step=step, episode=ep, ret=ep_ret, cost=ep_cost, cost_hat=ch, lam=lag.value, phase=phase))
            print(f"[{tag}] step {step:>6} | ep {ep:>3} | return {ep_ret:7.2f} | cost {ep_cost:5.0f} | C_hat {ch:6.1f} | "
                  f"lambda {lag.value:6.3f} | {time.time() - t0:.0f}s", flush=True)
            ep += 1; ep_ret = ep_cost = 0.0; ep_obs = []
            obs, _ = env.reset()
    f.close()
    torch.save(dict(wm=wm.state_dict(), actor=ac.actor.state_dict(), mu=mu, sd=sd, kappa=args.kappa, K=args.K,
                    arm=args.arm, budget=args.budget), os.path.join(ART, tag + ".pt"))
    wm.eval(); ac.actor.eval()
    ev = evaluate(wm, ac.actor, mu[0], sd[0], args.horizon, args.eval_episodes)
    fc.save_json(jpath, fc.result_header(args, args.seed, "cpu", dict(arm=args.arm, budget_eff=args.budget,
                                                                     train=train_log, eval=ev)))
    print(f"saved -> {os.path.relpath(jpath, fc.REPO)} | eval mean cost {np.mean([e['cost'] for e in ev]):.2f} "
          f"C_hat {np.mean([e['cost_hat'] for e in ev]):.2f}")


if __name__ == "__main__":
    main()
