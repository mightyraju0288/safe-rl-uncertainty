# Why C5 lowers cost (logged files only; scripts/r4a_why.py)

Episodes matched by (agent, reset seed, safety seed) to C1 and by (agent, reset seed) to C0s (safety seed 0). CIs: bootstrap over episodes, 95 %.

## midsem agents

| episodes | n | cost C5 / C1 / C0s | C5 - C0s [CI] | C5 - C1 [CI] | return C5 / C1 / C0s |
|---|---|---|---|---|---|
| all | 600 | 10.96 / 31.80 / 26.91 | -15.96 [-24.87, -6.51] | -20.84 [-32.00, -9.85] | -1.61 / -1.11 / -2.39 |
| certified | 448 | 3.37 / 32.50 / 25.69 | -22.33 [-29.54, -16.24] | -29.13 [-40.76, -18.91] | -2.15 / -1.09 / -2.13 |
| never_certified | 152 | 33.32 / 29.72 / 30.49 | +2.82 [-27.14, +34.72] | +3.59 [-25.79, +34.82] | -0.02 / -1.18 / -3.14 |

- Share of the C5 - C0s cost difference that comes from episodes with a certificate: 104.5%.
- Step rates, all episodes: C5 certified 65.1% (contacts per step 0.00049), committed 4.4%, recovery 30.5% (contacts per step 0.0344); C1 intervention 56.6% (contacts per intervention step 0.0513), contacts per actor step 0.00629.
- No-certified-plan rate C5 34.9% vs C1 36.6%; intervention C5 59.2% vs C1 56.6%.
- Spread of no-certified-plan steps over episodes (share of episodes with per-episode rate 0 / between 0 and 90 % / >= 90 %): C5 5.8% / 65.5% / 28.7%; C1 5.8% / 72.0% / 22.2%.
- C5 executed candidate types (share of steps): actor 40.8%, other certified 14.2%, brake-now 4.5%, tail 5.6%.

## scripted controller

| episodes | n | cost C5 / C1 / C0s | C5 - C0s [CI] | C5 - C1 [CI] | return C5 / C1 / C0s |
|---|---|---|---|---|---|
| all | 150 | 8.59 / 61.03 / 58.38 | -49.79 [-60.25, -34.44] | -52.43 [-85.91, -22.03] | -2.90 / -0.48 / 20.70 |
| certified | 112 | 3.30 / 61.46 / 59.88 | -56.58 [-62.91, -50.44] | -58.15 [-95.47, -28.30] | -3.88 / -0.62 / 20.73 |
| never_certified | 38 | 24.18 / 59.76 / 53.95 | -29.76 [-62.68, +24.79] | -35.58 [-116.27, +36.71] | -0.03 / -0.06 / 20.58 |

- Share of the C5 - C0s cost difference that comes from episodes with a certificate: 84.9%.
- Step rates, all episodes: C5 certified 63.1% (contacts per step 0.00027), committed 6.0%, recovery 30.9% (contacts per step 0.0271); C1 intervention 74.9% (contacts per intervention step 0.0738), contacts per actor step 0.02283.
- No-certified-plan rate C5 36.9% vs C1 41.8%; intervention C5 69.6% vs C1 74.9%.
- Spread of no-certified-plan steps over episodes (share of episodes with per-episode rate 0 / between 0 and 90 % / >= 90 %): C5 5.3% / 64.7% / 30.0%; C1 4.7% / 71.3% / 24.0%.
- C5 executed candidate types (share of steps): actor 30.4%, other certified 22.0%, brake-now 3.6%, tail 7.2%.

