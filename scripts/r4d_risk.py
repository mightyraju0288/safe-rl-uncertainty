"""
Round 4, R4-D: a Recovery-RL-style risk critic Q_risk(s, a) learned offline, and its recovery policy.

Question: Recovery RL (Thananjeyan et al. 2021) switches from the task policy to a recovery policy when a learned
safety critic Q_risk(s, a) (discounted probability of a future constraint violation) exceeds eps_risk. Can such a
critic, trained on the same offline random-policy data as the margin head, replace the shield's unguaranteed recovery?

Critic (pre-registered in docs/PREREGISTRATION.md, Round 4):
  data    : data/pointgoal1_random.npz, the 36 TRAIN layouts of the safety seed (fc.layout_split)
  target  : y = c_t + (1 - c_t) * gamma_risk * Q_targ(s_{t+1}, a_{t+1}), gamma_risk = 0.85; a_{t+1} = the logged next
            action (behaviour policy = the held-action random policy, as Recovery RL's offline pretraining); y = c_t at
            the last step of an episode. c_t = cost of transition t (contact after the step).
  model   : MLP (60 + 2 -> 256 -> 256 -> 1, ELU, sigmoid), inputs normalised with training statistics; BCE on y;
            Adam 3e-4, batch 512, 30,000 steps, target network Polyak tau 0.005; torch seed = safety seed.
  eps_risk: on the 12 CALIBRATION layouts, the threshold on Q_risk(s_t, a_t) maximising Youden's J for "contact within
            the next 10 steps" (t..t+9, same episode).
  recovery: pi_rec(s) = argmin over a fixed 17 x 17 grid of actions in [-1, 1]^2 of Q_risk(s, a) (deterministic; a
            sampling-based stand-in for Recovery RL's learned recovery policy).
Offline checks on the 12 TEST layouts: AUROC of Q_risk(s_t, a_t) for contact within 10 steps; switch rate at eps_risk.

Outputs: artifacts/final/round4/R4D/qrisk_seed{s}[_quick].pt, results/final/round4/R4D/qrisk_seed{s}[_quick].json
Example: .venv/Scripts/python.exe scripts/r4d_risk.py --seed 0
"""
import argparse
import os

import final_common as fc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = os.path.join(fc.RES, "round4", "R4D")
ART = os.path.join(fc.REPO, "artifacts", "final", "round4", "R4D")
GAMMA, WIN = 0.85, 10
GRID = np.stack(np.meshgrid(np.linspace(-1, 1, 17), np.linspace(-1, 1, 17), indexing="ij"), -1).reshape(-1, 2).astype(np.float32)


class QRisk(nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(62, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1))
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))

    def logit(self, o, a):
        return self.net(torch.cat([(o - self.mu) / self.sd, a], -1)).squeeze(-1)

    def forward(self, o, a):
        return torch.sigmoid(self.logit(o, a))


class RiskAgent:
    """Loaded critic + threshold + grid recovery policy for the closed loop (scripts/shield_r4x.py)."""

    def __init__(self, seed, dev, quick=False):
        ck = torch.load(os.path.join(ART, f"qrisk_seed{seed}{'_quick' if quick else ''}.pt"), map_location="cpu", weights_only=False)
        self.q = QRisk(ck["mu"], ck["sd"]); self.q.load_state_dict(ck["state"]); self.q.to(dev).eval()
        self.eps, self.dev = float(ck["eps_risk"]), dev
        self.grid = torch.as_tensor(GRID, device=dev)

    @torch.no_grad()
    def risk(self, o, a):
        return float(self.q(torch.as_tensor(o, dtype=torch.float32, device=self.dev)[None],
                            torch.as_tensor(a, dtype=torch.float32, device=self.dev)[None])[0])

    @torch.no_grad()
    def recover(self, o):
        ot = torch.as_tensor(o, dtype=torch.float32, device=self.dev)[None].expand(len(self.grid), -1)
        r = self.q(ot, self.grid)
        return self.grid[int(torch.argmin(r))].cpu().numpy(), float(r.min())


def future_contact(cost, ep, w=WIN):
    """1 if a contact occurs at t..t+w-1 within the same episode."""
    n = len(cost)
    y = np.zeros(n, bool)
    for k in range(w):
        idx = np.arange(n - k)
        same = ep[idx] == ep[idx + k]
        y[idx] |= same & (cost[idx + k] > 0)
    return y


def auroc(score, y):
    o = np.argsort(score)
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--quick", action="store_true", help="2,000 steps, suffix _quick")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.steps = 2000
    q = "_quick" if args.quick else ""
    jpath = os.path.join(OUT, f"qrisk_seed{args.seed}{q}.json")
    if fc.done(jpath, args.force):
        return
    torch.manual_seed(args.seed); torch.set_num_threads(1)
    D = fc.load_data()
    ep, obs, act, cost = D["episode"], D["obs"], D["act"], (D["cost"] > 0).astype(np.float32)
    split = fc.layout_split(ep, args.seed)
    n = len(ep)
    last = np.r_[ep[1:] != ep[:-1], True]                       # last transition of an episode
    nxt = np.minimum(np.arange(n) + 1, n - 1)
    tr = np.where(fc.mask_of(ep, split["train"]))[0]
    mu, sd = obs[tr].mean(0), np.maximum(obs[tr].std(0), 1e-2)
    Q = QRisk(mu, sd); Qt = QRisk(mu, sd); Qt.load_state_dict(Q.state_dict())
    for p in Qt.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(Q.parameters(), lr=3e-4)
    T = lambda x: torch.as_tensor(x, dtype=torch.float32)  # noqa: E731
    rng = np.random.default_rng(args.seed)
    for it in range(args.steps):
        b = tr[rng.integers(0, len(tr), 512)]
        with torch.no_grad():
            qn = Qt(T(obs[nxt[b]]), T(act[nxt[b]]))
            y = T(cost[b]) + (1 - T(cost[b])) * GAMMA * qn * T(~last[b])
        loss = F.binary_cross_entropy_with_logits(Q.logit(T(obs[b]), T(act[b])), y)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for p, pt in zip(Q.parameters(), Qt.parameters()):
                pt.mul_(0.995).add_(0.005 * p)
        if it % 5000 == 0:
            print(f"[qrisk s{args.seed}] step {it} loss {loss.item():.4f}", flush=True)
    Q.eval()
    with torch.no_grad():
        score = np.concatenate([Q(T(obs[i:i + 8192]), T(act[i:i + 8192])).numpy() for i in range(0, n, 8192)])
    yf = future_contact(cost, ep)
    cal, te = fc.mask_of(ep, split["cal"]), fc.mask_of(ep, split["test"])
    cand = np.unique(np.quantile(score[cal], np.linspace(0.5, 0.999, 500)))
    J = [(score[cal & yf] > c).mean() - (score[cal & ~yf] > c).mean() for c in cand]
    eps = float(cand[int(np.argmax(J))])
    res = dict(seed=args.seed, gamma_risk=GAMMA, window=WIN, steps=args.steps, eps_risk=eps, youden_J_cal=float(max(J)),
               auroc_test=auroc(score[te], yf[te]), auroc_cal=auroc(score[cal], yf[cal]),
               switch_rate_test=float((score[te] > eps).mean()), tpr_test=float((score[te & yf] > eps).mean()),
               fpr_test=float((score[te & ~yf] > eps).mean()), base_rate_test=float(yf[te].mean()), final_loss=float(loss.item()))
    os.makedirs(ART, exist_ok=True)
    torch.save(dict(state=Q.state_dict(), mu=mu, sd=sd, eps_risk=eps, gamma=GAMMA), os.path.join(ART, f"qrisk_seed{args.seed}{q}.pt"))
    fc.save_json(jpath, fc.result_header(args, args.seed, "cpu", res))
    print(res)


if __name__ == "__main__":
    main()
