"""
Latent dynamics models for Part B (behind the flag dyn_type in {D, PE}).

Shared pieces (same as models/world_model.py):  z = LN(enc(o)),  o_hat = dec(z).

D  (deterministic; the midsem model):   z_{t+1} = LN(z_t + f([z_t, a_t]))
   Trained open-loop over windows of H steps: latent MSE to sg(enc(o_{t+k})) + decoder MSE to o_{t+k}
   + reconstruction MSE (exactly the dynamics part of WorldModel.loss).

PE (PETS-style probabilistic ensemble; Chua et al. 2018): M members sharing the encoder/decoder.
   Member m predicts a Gaussian over the latent change dz = z_{t+1} - z_t:
       mean mu_m([z_t, a_t]),  log-variance bounded with PETS' learned soft clamp
       lv = max_lv - softplus(max_lv - raw);  lv = min_lv + softplus(lv - min_lv)
   Loss = one-step Gaussian NLL on dz (Poisson bootstrap weights per member, target detached)
        + the same open-loop multi-step mean loss as D (each member rolls its own mean)
        + reconstruction + 0.01 * (sum max_lv - sum min_lv)            (PETS App. A.1)
   Rollout: each member propagates its own mean (no sampling), giving M imagined trajectories;
   disagreement across members is the dynamics uncertainty.

Flag aux_dist: auxiliary signed-distance head on the latent (capped, standardised, Huber), applied to
posterior latents and to open-loop imagined latents, so the dynamics must keep distance information.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .margin_head import EnsembleLinear
from .world_model import mlp


class EnsembleMLP(nn.Module):
    def __init__(self, M, i, h, o, n=2):
        super().__init__()
        dims = [i] + [h] * n
        self.hidden = nn.ModuleList([EnsembleLinear(M, a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.out = EnsembleLinear(M, h, o)

    def forward(self, x):  # (M, B, i)
        for lyr in self.hidden:
            x = F.elu(lyr(x))
        return self.out(x)


class LatentDynamics(nn.Module):
    def __init__(self, obs_dim=60, act_dim=2, latent=64, hidden=256, dyn_type="D", members=5,
                 aux_dist=False, dist_cap=2.0):
        super().__init__()
        self.dyn_type, self.Z, self.aux = dyn_type, latent, aux_dist
        self.M = members if dyn_type == "PE" else 1
        self.enc = mlp(obs_dim, hidden, latent)
        self.enc_ln = nn.LayerNorm(latent)
        self.dec = mlp(latent, hidden, obs_dim)
        if dyn_type == "D":
            self.dyn = mlp(latent + act_dim, hidden, latent)
            self.dyn_ln = nn.LayerNorm(latent)
        elif dyn_type == "PE":
            self.dyn = EnsembleMLP(self.M, latent + act_dim, hidden, 2 * latent)
            self.max_lv = nn.Parameter(torch.full((latent,), 0.5))
            self.min_lv = nn.Parameter(torch.full((latent,), -10.0))
        else:
            raise ValueError(dyn_type)
        if aux_dist:
            self.dist_head = mlp(latent, hidden, 1)
            self.dist_cap = dist_cap
            self.register_buffer("d_mu", torch.zeros(()))
            self.register_buffer("d_sd", torch.ones(()))

    # ------------------------------------------------------------------ core
    def encode(self, o):
        return self.enc_ln(self.enc(o))

    def bounded_logvar(self, raw):
        lv = self.max_lv - F.softplus(self.max_lv - raw)
        return self.min_lv + F.softplus(lv - self.min_lv)

    def step(self, z, a):
        """z: (M, B, Z) (PE) or (B, Z) (D). Returns next latent mean (same shape) and log-variance (PE) or None."""
        if self.dyn_type == "D":
            return self.dyn_ln(z + self.dyn(torch.cat([z, a], -1))), None
        if a.dim() == 2:
            a = a.unsqueeze(0).expand(self.M, *a.shape)
        mu, raw = self.dyn(torch.cat([z, a], -1)).chunk(2, -1)
        return z + mu, self.bounded_logvar(raw)

    def rollout(self, z0, acts):
        """z0: (B, Z); acts: (B, H, A). Returns latents (M, B, H, Z) and log-variances (M, B, H, Z) or None."""
        H = acts.shape[1]
        z = z0 if self.dyn_type == "D" else z0.unsqueeze(0).expand(self.M, *z0.shape)
        zs, lvs = [], []
        for k in range(H):
            z, lv = self.step(z, acts[:, k])
            zs.append(z)
            lvs.append(lv)
        Zs = torch.stack(zs, -2)
        if self.dyn_type == "D":
            return Zs.unsqueeze(0), None
        return Zs, torch.stack(lvs, -2)

    def dist_loss(self, z, d):
        t = ((torch.clamp(d, max=self.dist_cap) - self.d_mu) / self.d_sd)
        return F.huber_loss(self.dist_head(z).squeeze(-1), t.expand(z.shape[:-1]))

    # ------------------------------------------------------------------ training loss
    def loss(self, obs, act, dist=None, boot=None, nll_w=1.0, aux_w=1.0):
        """
        obs: (B, H+1, O) normalised observations o_t .. o_{t+H};  act: (B, H, A)
        dist: (B, H) true signed distance of o_{t+1..t+H} (needed if aux_dist)
        boot: (M, B) bootstrap weights for the PE one-step NLL
        """
        B, H = act.shape[:2]
        z_post = self.encode(obs)                                         # (B, H+1, Z)
        recon = F.mse_loss(self.dec(z_post), obs)
        Zs, _ = self.rollout(z_post[:, 0], act)                          # (M, B, H, Z) open-loop means
        tgt = z_post[:, 1:].detach().unsqueeze(0).expand_as(Zs)
        lat = F.mse_loss(Zs, tgt)
        pred = F.mse_loss(self.dec(Zs), obs[:, 1:].unsqueeze(0).expand(Zs.shape[0], *obs[:, 1:].shape))
        total = recon + lat + pred
        parts = dict(recon=recon.item(), latent=lat.item(), pred=pred.item())
        if self.dyn_type == "PE":
            z_in = z_post[:, :-1].reshape(B * H, -1)
            a_in = act.reshape(B * H, -1)
            dz = (z_post[:, 1:] - z_post[:, :-1]).detach().reshape(B * H, -1)
            mean, lv = self.step(z_in.unsqueeze(0).expand(self.M, *z_in.shape), a_in)
            mu = mean - z_in.unsqueeze(0)
            nll = (((mu - dz) ** 2) * torch.exp(-lv) + lv).mean(-1)      # (M, B*H)
            w = torch.ones_like(nll) if boot is None else boot.unsqueeze(-1).expand(self.M, B, H).reshape(self.M, B * H)
            nll = ((nll * w).sum(1) / w.sum(1).clamp_min(1.0)).mean()
            reg = 0.01 * (self.max_lv.sum() - self.min_lv.sum())
            total = total + nll_w * nll + reg
            parts.update(nll=nll.item(), lv_mean=lv.mean().item())
        if self.aux:
            aux = self.dist_loss(z_post[:, 1:], dist) + self.dist_loss(Zs, dist.unsqueeze(0).expand(Zs.shape[0], -1, -1))
            total = total + aux_w * aux
            parts["aux_dist"] = aux.item()
        parts["total"] = total.item()
        return total, parts
