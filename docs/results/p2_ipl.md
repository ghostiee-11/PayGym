# PayGym evaluation

20 seeds per scenario. Intervals are 95% t-intervals over seeds; differences are paired per seed (common random numbers). Regret is in percentage points of first-attempt expected success.

## ipl_surge-v1

![regret](regret_ipl_surge-v1.png)

### ipl_surge-v1: mean [95% CI] over seeds

| policy | SR excl. user % | order SR % | regret vs oracle (pp) | regret vs static best (pp) | SR in degradation % | exploration cost (pp) | HHI |
|---|---|---|---|---|---|---|---|
| static_priority | 97.20 [97.19, 97.20] | 94.76 [94.75, 94.76] | 1.307 [1.307, 1.308] | 1.325 [1.325, 1.326] | 92.76 [92.75, 92.77] | 0.201 [0.200, 0.201] | 0.91 [0.91, 0.91] |
| uniform_random | 96.94 [96.93, 96.94] | 94.62 [94.61, 94.62] | 1.498 [1.498, 1.499] | 1.516 [1.516, 1.516] | 96.14 [96.13, 96.15] | 1.158 [1.157, 1.158] | 0.17 [0.17, 0.17] |
| sr_window | 95.57 [95.55, 95.59] | 93.89 [93.88, 93.90] | 2.627 [2.607, 2.646] | 2.645 [2.625, 2.664] | 87.91 [87.83, 87.98] | 0.637 [0.620, 0.655] | 0.57 [0.57, 0.58] |
| eps_greedy | 97.97 [97.95, 97.99] | 95.15 [95.14, 95.16] | 0.518 [0.495, 0.540] | 0.536 [0.513, 0.558] | 96.57 [96.48, 96.66] | 0.270 [0.249, 0.290] | 0.25 [0.24, 0.26] |
| ucb1 | 97.52 [97.51, 97.53] | 94.92 [94.91, 94.92] | 0.935 [0.928, 0.943] | 0.953 [0.946, 0.960] | 95.54 [95.51, 95.58] | 0.475 [0.469, 0.481] | 0.23 [0.23, 0.23] |
| d_ucb | 96.64 [96.63, 96.66] | 94.46 [94.45, 94.47] | 1.759 [1.746, 1.772] | 1.777 [1.764, 1.790] | 95.04 [94.99, 95.08] | 1.196 [1.188, 1.204] | 0.18 [0.18, 0.18] |
| sw_ucb | 93.20 [93.14, 93.25] | 92.61 [92.58, 92.65] | 4.850 [4.798, 4.901] | 4.868 [4.816, 4.919] | 90.55 [90.41, 90.70] | 3.400 [3.347, 3.452] | 0.36 [0.36, 0.37] |
| d_ts | 97.94 [97.93, 97.95] | 95.13 [95.13, 95.14] | 0.554 [0.548, 0.559] | 0.572 [0.566, 0.577] | 96.96 [96.94, 96.98] | 0.383 [0.379, 0.387] | 0.24 [0.23, 0.24] |

### ipl_surge-v1: paired per-seed differences against static_priority

| policy | SR excl. user minus static_priority (pp) | regret minus static_priority (pp) |
|---|---|---|
| uniform_random | -0.260 [-0.263, -0.257] | 0.191 [0.190, 0.191] |
| sr_window | -1.628 [-1.649, -1.607] | 1.319 [1.300, 1.339] |
| eps_greedy | 0.772 [0.748, 0.797] | -0.790 [-0.812, -0.767] |
| ucb1 | 0.323 [0.316, 0.331] | -0.372 [-0.379, -0.365] |
| d_ucb | -0.555 [-0.570, -0.540] | 0.452 [0.439, 0.464] |
| sw_ucb | -3.997 [-4.051, -3.943] | 3.542 [3.491, 3.594] |
| d_ts | 0.742 [0.736, 0.749] | -0.754 [-0.759, -0.748] |

### Notes

- Run: GitHub Actions workflow `p2-ipl`, one job per seed, merged with `experiments/p2_ipl.py merge`.
- Exit criterion met: D-TS beats static priority on SR excluding user failures by 0.742 pp [0.736, 0.749], paired over 20 seeds.
- D-TS against epsilon-greedy (paired): SR excluding user failures -0.0003 pp [-0.0005, -0.0001], SR during degradation +0.39 pp [0.31, 0.48], regret +0.036 pp [0.013, 0.059]. The two are tied overall; D-TS is better while gateways are degraded.
- SR-window and SW-UCB lose to static priority; most of their regret comes in the 1100 to 1500 s surge. Herding check (`experiments/p2_herding.py`, seed 0, figure `herding_ipl.png`): it is oscillating herding, not sustained overload. Both swing traffic in bursts between backups, so mean backup utilisation in the surge stays near 0.3 to 0.6 but short spikes go past capacity: their mean capacity factor on the backups is 0.965 to 0.98, against 0.987 to 1.0 for D-TS. They also keep 63% (SR-window) and 46% (SW-UCB) of traffic on the degraded primary G0, against 11% for D-TS. D-TS drains G0 and fills G1 and G2 smoothly to about capacity.

![herding](herding_ipl.png)
- Regret against the static best is larger than against the oracle because the static best ignores the capacity penalty, so it is optimistic under load.

Herding check over 5 seeds (workflow `p2-herding`), surge window, mean [min, max]:

| policy | traffic share on degraded G0 | mean backup capacity factor |
|---|---|---|
| static_priority | 0.93 [0.93, 0.93] | 1.000 [1.000, 1.000] |
| sr_window | 0.64 [0.63, 0.64] | 0.968 [0.967, 0.968] |
| sw_ucb | 0.44 [0.39, 0.47] | 0.978 [0.977, 0.979] |
| d_ts | 0.13 [0.12, 0.13] | 0.995 [0.994, 0.996] |
