# Qwen3.5 9B on Loc-Bench V1 (external), base and shipped adapter

Base: `Qwen/Qwen3.5-9B`. Tuned: `Qwen/Qwen3.5-9B` with `c1b-qwen-lr3e-5/checkpoint-1518`. Seeds 0, 1, 2; clean pass only. 255 task-seed pairs compared of 255 wanted; 0 excluded for setup or provider errors. Every pair started from the same prompt. Difference: tuned minus base, per task mean over seeds. 95 % CI: percentile bootstrap, 10000 resamples, seed 20261212, over tasks and over repositories.

Primary metric (reward, fixed in PROTOCOL.md): **gain**.

Primary metric by seed (unpaired means over the tasks of that seed):

| Seed | Base | Tuned | Difference |
|---|---|---|---|
| 0 | 0.464 | 0.428 | -0.036 |
| 1 | 0.425 | 0.479 | +0.054 |
| 2 | 0.415 | 0.507 | +0.092 |

## All tasks (85 tasks, 61 repositories)

| Metric | Base | Tuned | Difference | 95 % CI, tasks | 95 % CI, repositories | Better / worse |
|---|---|---|---|---|---|---|
| Reward | 0.435 | 0.471 | +0.037 | [+0.012, +0.061] | [+0.011, +0.062] | 46 / 19 |
| Complete and tight | 46.3 % | 48.6 % | +2.4 pp | [-0.8 pp, +5.5 pp] | [-0.8 pp, +5.9 pp] | 10 / 5 |
| File F1 | 0.557 | 0.599 | +0.043 | [+0.011, +0.075] | [+0.009, +0.077] | 27 / 12 |
| File precision | 0.641 | 0.691 | +0.051 | [+0.009, +0.094] | [+0.007, +0.097] | 25 / 14 |
| File recall | 0.539 | 0.592 | +0.052 | [+0.021, +0.085] | [+0.019, +0.087] | 21 / 5 |
| Line F0.5 | 0.212 | 0.248 | +0.036 | [+0.003, +0.068] | [+0.004, +0.067] | 39 / 20 |
| Episodes without a valid answer | 0.4 % | 0.0 % | -0.4 pp | [-1.2 pp, +0.0 pp] | [-1.2 pp, +0.0 pp] | 0 / 1 |

## One gold file (55 tasks, 35 repositories)

| Metric | Base | Tuned | Difference | 95 % CI, tasks | 95 % CI, repositories | Better / worse |
|---|---|---|---|---|---|---|
| Reward | 0.536 | 0.557 | +0.021 | [-0.012, +0.053] | [-0.014, +0.054] | 27 / 14 |
| Complete and tight | 67.3 % | 70.9 % | +3.6 pp | [-0.0 pp, +7.9 pp] | [-0.6 pp, +8.0 pp] | 9 / 3 |
| File F1 | 0.662 | 0.676 | +0.014 | [-0.024, +0.053] | [-0.028, +0.056] | 12 / 10 |
| File precision | 0.654 | 0.657 | +0.003 | [-0.040, +0.045] | [-0.043, +0.047] | 11 / 12 |
| File recall | 0.679 | 0.715 | +0.036 | [-0.000, +0.079] | [-0.006, +0.080] | 9 / 3 |
| Line F0.5 | 0.234 | 0.256 | +0.022 | [-0.020, +0.064] | [-0.018, +0.062] | 22 / 14 |
| Episodes without a valid answer | 0.0 % | 0.0 % | +0.0 pp | [+0.0 pp, +0.0 pp] | [+0.0 pp, +0.0 pp] | 0 / 0 |

## Several gold files (30 tasks, 28 repositories)

| Metric | Base | Tuned | Difference | 95 % CI, tasks | 95 % CI, repositories | Better / worse |
|---|---|---|---|---|---|---|
| Reward | 0.249 | 0.315 | +0.065 | [+0.032, +0.098] | [+0.032, +0.098] | 19 / 5 |
| Complete and tight | 7.8 % | 7.8 % | -0.0 pp | [-4.4 pp, +5.6 pp] | [-4.8 pp, +5.7 pp] | 1 / 2 |
| File F1 | 0.364 | 0.459 | +0.095 | [+0.044, +0.150] | [+0.043, +0.150] | 15 / 2 |
| File precision | 0.617 | 0.755 | +0.138 | [+0.056, +0.225] | [+0.055, +0.227] | 14 / 2 |
| File recall | 0.283 | 0.365 | +0.082 | [+0.031, +0.138] | [+0.030, +0.140] | 12 / 2 |
| Line F0.5 | 0.172 | 0.232 | +0.060 | [+0.011, +0.109] | [+0.010, +0.105] | 17 / 6 |
| Episodes without a valid answer | 1.1 % | 0.0 % | -1.1 pp | [-3.3 pp, +0.0 pp] | [-3.6 pp, +0.0 pp] | 0 / 1 |
