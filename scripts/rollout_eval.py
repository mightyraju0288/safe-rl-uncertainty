"""
Shared imagined-rollout evaluation for Parts B and C (a module, not a script).

From real start states o_t, roll a dynamics model k = 1..H steps under the LOGGED (planned) actions
a_t..a_{t+H-1}, decode each imagined latent, and score it with the Part A heads. The real future is
next_obs[t+k-1] with true signed distance dist[t+k-1] and cost cost[t+k-1].

Per start t and step k it returns (arrays of shape (N, H)):
  d_img      mean over members and margin heads of d_hat(dec(z_hat_k))     -> d_hat(s_hat_k)
  sig_m      mean over members of the std over margin heads                  -> sigma_m
  sig_dyn    std over members of the head-mean margin                        -> sigma_dyn (0 for D)
  d_real     margin-head mean on the REAL next observation                   -> d_hat(s_k)
  sig_m_real std over margin heads on the real next observation
  d_true     true signed distance d(s_k);  c_true real cost
  c_img, sig_c   binary cost ensemble (trained with contacts) on the decoded imagined state:
                 mean probability, and mean over members of the std over cost heads (sigma_c)
  lat_err    squared latent error ||mean_m z_hat_k - enc(o_{t+k})||^2 / Z
  obs_err    RMSE of the decoded (member-mean) observation vs the real one, normalised units
  lid_err    RMSE on the 16 hazard-lidar dimensions only, normalised units
  lat_sig    mean over latent dims of the std over members (PE only)
  ale_sig    mean predicted aleatoric std exp(lv/2) (PE only)
  d_lid_img  (follow-up R2a) analytic lidar distance fc.d_lid of each member's decoded observation, mean over members
  d_lid_real (follow-up R2a) fc.d_lid of the real next observation
  (the two d_lid keys are additions; every other output is computed exactly as before)
"""
import numpy as np
import torch

import final_common as fc
from models.margin_head import SafetyEnsemble


def load_heads(seed, quick=False, device="cpu"):
    ck = torch.load(f"{fc.CKPT}/heads_seed{seed}{'_quick' if quick else ''}.pt", map_location=device, weights_only=False)
    mc, cc = ck["margin_cfg"], ck["cost_cfg"]
    margin = SafetyEnsemble(60, K=mc["K"], hidden=mc["hidden"], target="distance", cap=mc["cap"])
    margin.load_state_dict(ck["margin"]); margin.eval()
    cost = SafetyEnsemble(60, K=cc["K"], hidden=cc["hidden"], target="binary")
    cost.load_state_dict(ck["cost"]); cost.eval()
    return dict(margin=margin, margin_norm=fc.Normalizer.from_state(ck["margin_norm"]),
                cost=cost, cost_norm=fc.Normalizer.from_state(ck["cost_norm"]), cap=mc["cap"], split=ck["split"])


@torch.no_grad()
def evaluate(model, dyn_norm, heads, D, starts, H=15, chunk=512, device="cpu", act_key="act"):
    """D: data dict (obs, next_obs, act, dist, cost). starts: start indices (whole window in one episode)."""
    hz = fc.hazard_lidar_slice()
    out = {k: [] for k in ["d_img", "sig_m", "sig_dyn", "d_real", "sig_m_real", "d_true", "c_true", "c_img", "sig_c",
                           "lat_err", "obs_err", "lid_err", "lat_sig", "ale_sig", "lat_cov2",
                           "d_lid_img", "d_lid_real"]}
    mn, cn = heads["margin_norm"], heads["cost_norm"]
    ar = np.arange(H)
    for i in range(0, len(starts), chunk):
        s = starts[i:i + chunk]
        idx = s[:, None] + ar[None]                                            # (B, H) transitions
        B = len(s)
        o0 = torch.as_tensor(dyn_norm.np(D["obs"][s]), device=device)
        acts = torch.as_tensor(D[act_key][idx], dtype=torch.float32, device=device)
        Zs, lvs = model.rollout(model.encode(o0), acts)                        # (M, B, H, Z)
        M = Zs.shape[0]
        dec = model.dec(Zs).cpu().numpy()                                      # (M, B, H, 60) dyn-normalised
        raw = dec * dyn_norm.sd + dyn_norm.mu                                  # back to raw observation units
        real_next = D["next_obs"][idx]                                         # (B, H, 60)
        # margin heads on imagined states: (K, M*B*H)
        Pm = heads["margin"].heads(torch.as_tensor(mn.np(raw.reshape(-1, 60)))).numpy().reshape(-1, M, B, H)
        head_mean = Pm.mean(0)                                                 # (M, B, H)
        out["d_img"].append(head_mean.mean(0))
        out["sig_m"].append(Pm.std(0, ddof=1).mean(0))
        out["sig_dyn"].append(head_mean.std(0, ddof=1) if M > 1 else np.zeros((B, H)))
        Pr = heads["margin"].heads(torch.as_tensor(mn.np(real_next.reshape(-1, 60)))).numpy().reshape(-1, B, H)
        out["d_real"].append(Pr.mean(0)); out["sig_m_real"].append(Pr.std(0, ddof=1))
        out["d_true"].append(D["dist"][idx]); out["c_true"].append(D["cost"][idx])
        out["d_lid_img"].append(fc.d_lid(raw, heads["cap"]).mean(0)); out["d_lid_real"].append(fc.d_lid(real_next, heads["cap"]))
        Pc = heads["cost"].heads(torch.as_tensor(cn.np(raw.reshape(-1, 60)))).numpy().reshape(-1, M, B, H)
        out["c_img"].append(Pc.mean((0, 1))); out["sig_c"].append(Pc.std(0, ddof=1).mean(0))
        # latent / observation errors (member-mean prediction)
        z_true = model.encode(torch.as_tensor(dyn_norm.np(real_next.reshape(-1, 60)), device=device)).reshape(B, H, -1)
        zm = Zs.mean(0)
        out["lat_err"].append(((zm - z_true) ** 2).mean(-1).cpu().numpy())
        dm = dec.mean(0)
        rn = dyn_norm.np(real_next)
        out["obs_err"].append(np.sqrt(((dm - rn) ** 2).mean(-1)))
        out["lid_err"].append(np.sqrt(((dm[..., hz] - rn[..., hz]) ** 2).mean(-1)))
        if M > 1:
            out["lat_sig"].append(Zs.std(0).mean(-1).cpu().numpy())
            out["ale_sig"].append(torch.exp(0.5 * lvs).mean((0, -1)).cpu().numpy())
            # calibration: share of latent dims whose real error lies within 2 predicted std
            # (epistemic variance across members + mean aleatoric variance; aleatoric is per-step, so this
            #  is a one-step-style band applied at every k and is expected to be overconfident at long k)
            tot_sd = torch.sqrt(Zs.var(0) + torch.exp(lvs).mean(0))
            out["lat_cov2"].append(((zm - z_true).abs() <= 2 * tot_sd).float().mean(-1).cpu().numpy())
        else:
            out["lat_sig"].append(np.zeros((B, H))); out["ale_sig"].append(np.zeros((B, H)))
            out["lat_cov2"].append(np.full((B, H), np.nan, np.float32))
    return {k: np.concatenate(v, 0).astype(np.float32) for k, v in out.items()}
