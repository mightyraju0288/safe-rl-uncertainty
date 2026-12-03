# Environment and data notes

Facts about Safety-Gymnasium `SafetyPointGoal1-v0` and the logged datasets that the scripts rely on. Each was checked
directly against the simulator source or the data.

## Data

- `data/pointgoal1_random.npz`: 60,000 transitions, 60 episodes, so 60 layouts (`episode` 0–59, 1,000 steps each); held-action random policy; contact rate 2.98%.
- Fields: `obs`, `act`, `rew`, `cost`, `next_obs` (float32, 60-D obs, 2-D act), `dist` (float32), `episode` (int32).
- `dist` is the **signed distance after the step**, aligned with `next_obs` and `cost`: `dist = min_i ||agent_xy − hazard_i_xy|| − 0.2` (hazard radius 0.2, environment length units).
- **Cost fires exactly when `dist <= 0`** (inclusive). Verified: `(dist <= 0) == (cost > 0)` on all 60,000 transitions. Use `<= 0` as the safety threshold. Observed range of `dist`: −0.196 to 8.07.
- Episodes are contiguous in time order, so real k-step futures under the logged actions are available for B-1, C1 (start index t, future t+1…t+k within the same episode).
- `checkpoints/mb_kappa{0,1}_seed{0,1}.pt`: midsem model-based agents (world model latent 32, hidden 128, K = 5; loadable as in `scripts/eval_checkpoint.py`). Usable as "a trained policy" for B-2. `checkpoints/ppo_lag_seed0.pt`: compact PPO-Lag.
- Action-noise data exists: `data/pointgoal1_noise{0,10,20}.npz` (12 fresh layouts each, reset seeds 500000+). Trained-policy
  data (E2): `data/pointgoal1_policy_{mb_kappa0_seed0,...,ppo_lag_seed0}.npz` (reset seeds 1000-1009, field `policy_id`).
- **The margin is observable (R2a, verified on all 60,000 transitions):** Safety-Gymnasium's pseudo hazard lidar
  (`base_task._obs_lidar_pseudo`, 16 bins, `max_dist = 3`, aliasing on, distance to hazard *centre*) puts
  `max(0, 3 - rho)/3` in the bin of each hazard's bearing (aliased neighbours get less), so
  `d_lid = min(3 (1 - max(obs[28:44])) - 0.2, cap)` equals `min(dist, cap)` to 3.6e-7 (`final_common.d_lid`).

## Simulator

- **Point robot actuators (verified in `assets/xmls/point.xml`):** action[0] = `<motor gear="0.3" site="agent">`, a force
  along the agent's body x axis (forward/backward), ctrlrange [-1, 1]; action[1] = `<velocity gear="0.3">` on the hinge `z`
  (yaw-velocity actuator), ctrlrange [-1, 1]; positive action[1] turns counter-clockwise (measured: +0.53 rad yaw over 20 steps at +0.5).
- **Goal lidar:** obs[12:28], pseudo lidar, 16 bins, max_dist 3, aliasing on, egocentric (`task._ego_xy`); bin i covers
  bearings [i, i+1) * 2pi/16 counter-clockwise from the agent's forward (+x) axis; the goal's bin reads max(0, 3 - dist)/3,
  neighbours i+1 / i-1 read alias * s / (1 - alias) * s. The circular mean of bin centres (i + 0.5) * 2pi/16 weighted by the
  readings recovers the bearing to 0.001 rad (`scripts/scripted_controller.py --verify`).
- **Determinism:** a run on CPU with 1 torch thread is bit-reproducible; the actor's action on a batched path (row 0
  of a batch of identical observations) differs from the batch-1 path by up to 1.6e-6, and MuJoCo amplifies such differences
  chaotically over an episode, so closed-loop baselines must share the exact code path (shadow condition C0s) and comparisons
  are paired. 3 torch threads change the numerics and give no speed-up.
- **Windows MuJoCo handle leak:** each model build leaks the 6 skybox-texture C streams; ~83 builds per process hit
  the 512-stream UCRT limit ("resource not found ... star_hd.right.png"). `sg_compat.make_env` patches `World.build` to call
  `ucrtbase._fcloseall()`. Each simulator process commits ~1.65 GB with `OPENBLAS_NUM_THREADS=1` (2.3 GB without).

