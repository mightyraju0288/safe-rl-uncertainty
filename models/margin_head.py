"""
Safety heads on the NEXT observation: a K-member ensemble that predicts either
  * target="distance": the signed distance to the nearest hazard boundary, capped at `cap`
                       (standardised with training statistics, Huber loss), or
  * target="binary"  : the contact label c = 1[d <= 0] (logits, BCE-with-logits; same as the midsem head).
Both targets use the SAME architecture, optimiser, steps and bootstrap, so A-1/A-2/A-4 change one factor.

Also an SNGP-style head (Liu et al., NeurIPS 2020) for A-5: residual spectrally-normalised MLP +
random-Fourier-feature output layer with a Laplace (ridge) posterior covariance, giving a
distance-aware predictive std.

Uncertainties are returned in DISTANCE units (std over heads of de-standardised predictions).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EnsembleLinear(nn.Module):
    """K independent linear layers applied in parallel: x (K, B, i) -> (K, B, o)."""

    def __init__(self, K, i, o):
        super().__init__()
        self.w = nn.Parameter(torch.empty(K, i, o))
        self.b = nn.Parameter(torch.zeros(K, 1, o))
        for k in range(K):  # PyTorch default (Kaiming-uniform) init per member
            lin = nn.Linear(i, o)
            self.w.data[k] = lin.weight.data.T
            self.b.data[k, 0] = lin.bias.data

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


class SafetyEnsemble(nn.Module):
    def __init__(self, in_dim, K=5, hidden=256, layers=2, target="distance", cap=2.0):
        super().__init__()
        self.K, self.target, self.cap = K, target, float(cap)
        dims = [in_dim] + [hidden] * layers
        self.layers = nn.ModuleList([EnsembleLinear(K, a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.out = EnsembleLinear(K, hidden, 1)
        # target standardisation (distance only); set by fit()
        self.register_buffer("t_mu", torch.zeros(()))
        self.register_buffer("t_sd", torch.ones(()))

    def raw(self, x):
        """x: (B, in) or (K, B, in) -> (K, B) raw outputs (standardised distance or logits)."""
        h = x.unsqueeze(0).expand(self.K, *x.shape) if x.dim() == 2 else x
        for lyr in self.layers:
            h = F.relu(lyr(h))
        return self.out(h).squeeze(-1)

    def heads(self, x):
        """Per-head predictions in natural units: distance, or contact probability. (K, B)."""
        r = self.raw(x)
        if self.target == "distance":
            return r * self.t_sd + self.t_mu
        return torch.sigmoid(r)

    @torch.no_grad()
    def predict(self, x, chunk=16384):
        """Returns numpy dict: mean, std over heads, and (binary only) mean logit."""
        P, R = [], []
        for i in range(0, len(x), chunk):
            r = self.raw(x[i:i + chunk])
            R.append(r)
            P.append(r * self.t_sd + self.t_mu if self.target == "distance" else torch.sigmoid(r))
        P, R = torch.cat(P, 1).cpu().numpy(), torch.cat(R, 1).cpu().numpy()
        out = dict(mean=P.mean(0), std=P.std(0, ddof=1) if self.K > 1 else np.zeros(P.shape[1]))
        if self.target == "binary":
            out["mean_logit"] = R.mean(0)
        return out

    def loss(self, x, y, w):
        """x (B,in); y (B,) natural units (distance or 0/1); w (K,B) bootstrap weights."""
        r = self.raw(x)
        if self.target == "distance":
            t = ((torch.clamp(y, max=self.cap) - self.t_mu) / self.t_sd).expand_as(r)
            per = F.huber_loss(r, t, reduction="none", delta=1.0)
        else:
            per = F.binary_cross_entropy_with_logits(r, y.expand_as(r), reduction="none")
        return ((per * w).sum(1) / w.sum(1).clamp_min(1.0)).sum()

    def fit(self, X, y, steps=4000, batch=256, lr=1e-3, bootstrap=True, seed=0, device="cpu", log_every=0):
        """X: normalised inputs (N, in) tensor; y: (N,) tensor in natural units."""
        X, y = X.to(device), y.to(device)
        self.to(device)
        if self.target == "distance":
            yc = torch.clamp(y, max=self.cap)
            self.t_mu.fill_(yc.mean().item())
            self.t_sd.fill_(max(yc.std().item(), 1e-3))
        g = torch.Generator().manual_seed(seed)
        N = len(X)
        W = torch.poisson(torch.ones(self.K, N), generator=g) if bootstrap else torch.ones(self.K, N)
        W = W.to(device)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        hist = []
        for s in range(steps):
            idx = torch.randint(0, N, (min(batch, N),), generator=g).to(device)
            loss = self.loss(X[idx], y[idx], W[:, idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if log_every and (s + 1) % log_every == 0:
                hist.append((s + 1, loss.item()))
        self.cpu()
        return hist


# ----------------------------------------------------------------------------- SNGP-style head (A-5)
class SNGPHead(nn.Module):
    """Residual spectrally-normalised MLP + random Fourier features + Laplace covariance.

    h_0 = W_in x (spectral norm);  h_{l+1} = h_l + relu(SN(W_l) h_l);
    phi(x) = sqrt(2/D) cos(Omega h + b)  (Omega, b fixed random);  f(x) = beta^T phi(x).
    After training, precision = ridge*I + sum phi phi^T / noise; var(x) = phi^T Sigma phi.
    """

    def __init__(self, in_dim, hidden=256, layers=2, D=1024, cap=2.0, sn_coeff=0.95, ridge=1.0, ls=2.0):
        super().__init__()
        sn = nn.utils.parametrizations.spectral_norm
        self.inp = sn(nn.Linear(in_dim, hidden))
        self.res = nn.ModuleList([sn(nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.sn_coeff = sn_coeff
        self.register_buffer("omega", torch.randn(hidden, D) / ls)
        self.register_buffer("phase", torch.rand(D) * 2 * math.pi)
        self.beta = nn.Linear(D, 1)
        self.D, self.cap, self.ridge = D, float(cap), ridge
        self.register_buffer("t_mu", torch.zeros(()))
        self.register_buffer("t_sd", torch.ones(()))
        self.register_buffer("cov", torch.eye(D))

    def features(self, x):
        h = self.inp(x) * self.sn_coeff
        for lyr in self.res:
            h = h + F.relu(lyr(h) * self.sn_coeff)
        return math.sqrt(2.0 / self.D) * torch.cos(h @ self.omega + self.phase)

    def fit(self, X, y, steps=4000, batch=256, lr=1e-3, seed=0):
        yc = torch.clamp(y, max=self.cap)
        self.t_mu.fill_(yc.mean().item())
        self.t_sd.fill_(max(yc.std().item(), 1e-3))
        t = (yc - self.t_mu) / self.t_sd
        g = torch.Generator().manual_seed(seed)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        self.train()
        for _ in range(steps):
            idx = torch.randint(0, len(X), (min(batch, len(X)),), generator=g)
            pred = self.beta(self.features(X[idx])).squeeze(-1)
            loss = F.huber_loss(pred, t[idx]) + 1e-4 * self.beta.weight.pow(2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        # Laplace / Bayesian-linear-regression covariance on the final features (one pass, no grad)
        self.eval()
        with torch.no_grad():
            prec = self.ridge * torch.eye(self.D)
            resid = []
            for i in range(0, len(X), 8192):
                ph = self.features(X[i:i + 8192])
                prec += ph.T @ ph
                resid.append(self.beta(ph).squeeze(-1) - t[i:i + 8192])
            noise = torch.cat(resid).pow(2).mean().clamp_min(1e-4)
            self.cov.copy_(torch.linalg.inv(prec / noise))

    @torch.no_grad()
    def predict(self, X, chunk=8192):
        self.eval()
        M, S = [], []
        for i in range(0, len(X), chunk):
            ph = self.features(X[i:i + chunk])
            M.append(self.beta(ph).squeeze(-1) * self.t_sd + self.t_mu)
            S.append(((ph @ self.cov) * ph).sum(-1).clamp_min(0).sqrt() * self.t_sd)
        return dict(mean=torch.cat(M).numpy(), std=torch.cat(S).numpy())
