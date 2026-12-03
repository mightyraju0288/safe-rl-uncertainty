"""
Train a latent dynamics model on the TRAIN layouts of one seed (Part B models).

Question: provides the models compared in B-1/B-3/B-4 and used by Part C:
  --dyn_type D            the midsem deterministic latent model (open-loop 15-step loss, train-split normalisation)
  --dyn_type D  --aux_dist   + auxiliary signed-distance loss on the latent (cheap fix)
  --dyn_type PE --aux_dist   PETS-style probabilistic ensemble (5 bootstrap members, shared encoder)

Inputs : data/pointgoal1_random.npz, layout split from final_common.layout_split(seed)
Outputs: results/final/models/dyn_{tag}_seed{S}.pt  (weights, normaliser, config)
         results/final/partB/train_{tag}_seed{S}.csv (loss curve, written incrementally)
Follow-up (E3): --train_window W trains with W-step open-loop windows (alias of --H; default 15 = stored models).
  A non-default window adds "_w{W}" to the tag, e.g. results/final/models/dyn_D_aux_w30_seed0.pt (use --model D_aux_w30).
Example: python scripts/train_dynamics.py --dyn_type PE --aux_dist --seed 0
         python scripts/train_dynamics.py --dyn_type D --seed 0 --quick
"""
import argparse
import csv
import os
import time

import final_common as fc
import numpy as np
import torch

from models.dynamics import LatentDynamics


def model_tag(dyn_type, aux):
    return dyn_type + ("_aux" if aux else "")


def build(cfg):
    return LatentDynamics(60, 2, latent=cfg["latent"], hidden=cfg["hidden"], dyn_type=cfg["dyn_type"],
                          members=cfg["members"], aux_dist=cfg["aux_dist"], dist_cap=cfg["dist_cap"])


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build(ck["cfg"])
    m.load_state_dict(ck["state"])
    m.to(device).eval()
    return m, fc.Normalizer.from_state(ck["norm"]), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dyn_type", choices=["D", "PE"], default="D")
    ap.add_argument("--aux_dist", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--H", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dist_cap", type=float, default=2.0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--train_window", type=int, default=None)
    args = ap.parse_args()
    if args.train_window is not None:
        args.H = args.train_window
    if args.quick:
        args.steps = 200
    torch.set_num_threads(args.threads)
    fc.set_seed(args.seed)
    dev = fc.get_device(args.device)
    tag = model_tag(args.dyn_type, args.aux_dist) + (f"_w{args.H}" if args.H != 15 else "") + ("_quick" if args.quick else "")
    ck_path = os.path.join(fc.CKPT, f"dyn_{tag}_seed{args.seed}.pt")
    if fc.done(ck_path, args.force):
        return

    D = fc.load_data()
    split = fc.layout_split(D["episode"], args.seed)
    tr = fc.mask_of(D["episode"], split["train"])
    norm = fc.Normalizer(D["obs"][tr])
    starts = fc.windows(D["episode"], args.H, mask=tr)
    O = torch.as_tensor(norm.np(D["obs"]), device=dev)
    NO = torch.as_tensor(norm.np(D["next_obs"]), device=dev)
    A = torch.as_tensor(D["act"], device=dev)
    DI = torch.as_tensor(D["dist"], device=dev)

    cfg = dict(dyn_type=args.dyn_type, aux_dist=args.aux_dist, latent=args.latent, hidden=args.hidden,
               members=args.members, dist_cap=args.dist_cap, H=args.H)
    model = build(cfg).to(dev)
    if args.aux_dist:
        dc = torch.clamp(DI[torch.as_tensor(tr, device=dev)], max=args.dist_cap)
        model.d_mu.fill_(dc.mean().item()); model.d_sd.fill_(dc.std().item())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    g = np.random.default_rng(args.seed)
    boot = torch.poisson(torch.ones(model.M, len(D["obs"])), generator=torch.Generator().manual_seed(args.seed)).to(dev)
    ar = torch.arange(args.H, device=dev)

    os.makedirs(os.path.join(fc.RES, "partB"), exist_ok=True)
    log_path = os.path.join(fc.RES, "partB", f"train_{tag}_seed{args.seed}.csv")
    f = open(log_path, "w", newline="")
    w = None
    t0 = time.time()
    for it in range(1, args.steps + 1):
        s = torch.as_tensor(g.choice(starts, size=args.batch), device=dev)
        idx = s[:, None] + ar[None]                                   # transitions t..t+H-1
        obs = torch.cat([O[idx], NO[idx[:, -1:]]], 1)                 # o_t .. o_{t+H}
        loss, parts = model.loss(obs, A[idx], dist=DI[idx], boot=boot[:, s] if args.dyn_type == "PE" else None)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        opt.step()
        if it % 100 == 0 or it == args.steps:
            row = dict(iter=it, sec=round(time.time() - t0, 1), **parts)
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                w.writeheader()
            w.writerow(row)
            f.flush()
        if it % 2500 == 0 or it == args.steps:
            print(f"[dyn {tag} s{args.seed}] it {it:>6} | " + " ".join(f"{k} {v:.4f}" for k, v in parts.items())
                  + f" | {time.time() - t0:.0f}s", flush=True)
    f.close()
    os.makedirs(fc.CKPT, exist_ok=True)
    torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, norm=norm.state(), cfg=cfg,
                    split=split, args=vars(args), device=str(dev), train_seconds=time.time() - t0,
                    git_commit=fc.git_commit()), ck_path)
    print(f"[dyn {tag} s{args.seed}] saved -> {os.path.relpath(ck_path, fc.REPO)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
