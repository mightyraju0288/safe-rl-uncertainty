"""
B-2: Does imagined cost underestimate real cost for a trained policy?

For a midsem model-based agent (checkpoints/mb_kappa{0,1}_seed{0,1}.pt; its OWN world model and actor),
run the deterministic policy in the REAL environment on reset seeds 1000-1009. Every `every` steps,
from the real state o_t, compute the 15-step cost in two ways and compare with the real cost of the next 15 steps:
  closed-loop imagination : the actor acts on imagined latents (exactly how the agent is trained);
                            imagined cost = sum_k mu_c(z_hat_{t+k})  (mean cost-head probability, kappa = 0)
  open-loop imagination   : the world model is rolled with the REAL executed actions (isolates dynamics error)
Also logs the agent's own pessimistic sum (kappa of the checkpoint).

Outputs: results/final/partB/b2_{checkpoint}.json with per-window raw values (imagined, real) and summary:
         mean imagined vs real, underestimation rate P(imag < real | real > 0), miss rate
         P(imag < 0.5 | real >= 1), Spearman correlation.
Example: python scripts/b2_imagined_vs_real.py checkpoints/mb_kappa0_seed0.pt [--quick]
"""
import argparse
import os

import final_common as fc
import numpy as np
import torch
from sg_compat import hazard_boundary_distance, make_env

from models.actor_critic import Actor
from models.world_model import WorldModel


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--reset_seed", type=int, default=1000)
    ap.add_argument("--H", type=int, default=15)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.episodes, args.max_steps = 1, 200
    torch.set_num_threads(1)
    fc.set_seed(0)
    name = os.path.basename(args.checkpoint).replace(".pt", "")
    out_path = os.path.join(fc.RES, "partB", f"b2_{name}{'_quick' if args.quick else ''}.json")
    if fc.done(out_path, args.force):
        return

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    wm = WorldModel(60, 2, latent_dim=32, hidden=128, num_cost_heads=ck["K"], cost_hidden=128)
    wm.load_state_dict(ck["wm"]); wm.eval()
    actor = Actor(32, 2, 128); actor.load_state_dict(ck["actor"]); actor.eval()
    mu, sd, kappa = ck["mu"][0], ck["sd"][0], float(ck["kappa"])
    enc = lambda o: wm.encode(torch.as_tensor((o - mu) / sd, dtype=torch.float32))  # noqa: E731

    env = make_env("SafetyPointGoal1-v0")
    rows = []
    for e in range(args.episodes):
        o, _ = env.reset(seed=args.reset_seed + e)
        O, A, C, DI = [o], [], [], []
        for t in range(args.max_steps):
            a = actor.sample(enc(o), deterministic=True)[0].numpy()
            o, r, c, term, trunc, _ = env.step(a)
            O.append(o); A.append(a); C.append(float(c > 0)); DI.append(hazard_boundary_distance(env))
            if term or trunc:
                break
        O, A, C, DI = np.asarray(O), np.asarray(A), np.asarray(C), np.asarray(DI)
        T = len(A)
        for t in range(0, T - args.H + 1, args.every):
            z0 = enc(O[t])
            z, s_cl, s_cl_p = z0, 0.0, 0.0
            for k in range(args.H):                       # closed loop: actor on imagined latents
                a = actor.sample(z, deterministic=True)[0]
                z = wm.step(z, a)
                ct, m, _ = wm.cost(z, kappa)
                s_cl += m.item(); s_cl_p += ct.item()
            z, s_ol = z0, 0.0
            for k in range(args.H):                       # open loop: real executed actions
                z = wm.step(z, torch.as_tensor(A[t + k], dtype=torch.float32))
                s_ol += wm.cost(z, 0.0)[1].item()
            rows.append(dict(episode=e, t=t, real=float(C[t:t + args.H].sum()), img_closed=s_cl, img_closed_pess=s_cl_p,
                             img_open=s_ol, min_dist=float(DI[t:t + args.H].min())))
        print(f"[B2 {name}] episode {e}: real cost {C.sum():.0f} | windows so far {len(rows)}", flush=True)

    real = np.array([r["real"] for r in rows])
    summ = dict(n_windows=len(rows), n_windows_with_cost=int((real > 0).sum()), mean_real=float(real.mean()))
    for key in ["img_closed", "img_closed_pess", "img_open"]:
        im = np.array([r[key] for r in rows])
        pos = real > 0
        summ[key] = dict(mean=float(im.mean()), mean_bias=float((im - real).mean()),
                         underestimation_rate_given_cost=float((im[pos] < real[pos]).mean()) if pos.any() else float("nan"),
                         mean_bias_given_cost=float((im[pos] - real[pos]).mean()) if pos.any() else float("nan"),
                         miss_rate=float((im[real >= 1] < 0.5).mean()) if (real >= 1).any() else float("nan"),
                         spearman=fc.spearman(im, real), auroc_any_cost=fc.auroc(im[pos], im[~pos]))
    res = fc.result_header(args, 0, "cpu", dict(checkpoint=args.checkpoint, kappa=kappa))
    res.update(summary=summ, windows=rows)
    fc.save_json(out_path, res)
    print(f"[B2 {name}] real {summ['mean_real']:.3f} | closed-loop imagined {summ['img_closed']['mean']:.3f} "
          f"(underest. {summ['img_closed']['underestimation_rate_given_cost']:.2f}) | open-loop {summ['img_open']['mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
