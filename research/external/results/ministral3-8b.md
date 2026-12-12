# Ministral 3 8B on Loc-Bench V1 (external), base and shipped adapter

Base: `mistralai/Ministral-3-8B-Instruct-2512-BF16`. Tuned: `mistralai/Ministral-3-8B-Instruct-2512-BF16` with `c2-ministral-lr2e-5/checkpoint-300`. Seeds 0, 1, 2; clean pass only. 255 task-seed pairs compared of 255 wanted; 0 excluded for setup or provider errors. Every pair started from the same prompt. Difference: tuned minus base, per task mean over seeds. 95 % CI: percentile bootstrap, 10000 resamples, seed 20261212, over tasks and over repositories.

Primary metric (reward, fixed in PROTOCOL.md): **gain**.

Primary metric by seed (unpaired means over the tasks of that seed):

| Seed | Base | Tuned | Difference |
|---|---|---|---|
| 0 | 0.387 | 0.419 | +0.032 |
| 1 | 0.392 | 0.476 | +0.084 |
| 2 | 0.413 | 0.462 | +0.049 |

## All tasks (85 tasks, 61 repositories)

| Metric | Base | Tuned | Difference | 95 % CI, tasks | 95 % CI, repositories | Better / worse |
|---|---|---|---|---|---|---|
| Reward | 0.397 | 0.452 | +0.055 | [+0.019, +0.092] | [+0.020, +0.092] | 44 / 33 |
| Complete and tight | 45.5 % | 52.5 % | +7.1 pp | [+1.2 pp, +12.9 pp] | [+1.6 pp, +12.6 pp] | 20 / 8 |
| File F1 | 0.531 | 0.588 | +0.058 | [+0.013, +0.105] | [+0.015, +0.104] | 32 / 26 |
| File precision | 0.530 | 0.611 | +0.081 | [+0.030, +0.132] | [+0.033, +0.133] | 36 / 21 |
| File recall | 0.617 | 0.639 | +0.022 | [-0.029, +0.074] | [-0.029, +0.078] | 18 / 18 |
| Line F0.5 | 0.137 | 0.177 | +0.040 | [+0.010, +0.068] | [+0.008, +0.068] | 48 / 21 |
| Episodes without a valid answer | 2.4 % | 0.8 % | -1.6 pp | [-3.9 pp, +0.4 pp] | [-3.8 pp, +0.4 pp] | 2 / 6 |

## One gold file (55 tasks, 35 repositories)

| Metric | Base | Tuned | Difference | 95 % CI, tasks | 95 % CI, repositories | Better / worse |
|---|---|---|---|---|---|---|
| Reward | 0.479 | 0.544 | +0.066 | [+0.020, +0.114] | [+0.022, +0.111] | 31 / 20 |
| Complete and tight | 63.6 % | 73.3 % | +9.7 pp | [+2.4 pp, +17.6 pp] | [+2.9 pp, +16.7 pp] | 14 / 4 |
| File F1 | 0.609 | 0.676 | +0.067 | [+0.008, +0.130] | [+0.012, +0.127] | 19 / 15 |
| File precision | 0.559 | 0.629 | +0.070 | [+0.009, +0.133] | [+0.016, +0.127] | 19 / 15 |
| File recall | 0.739 | 0.782 | +0.042 | [-0.024, +0.115] | [-0.028, +0.120] | 11 / 6 |
| Line F0.5 | 0.157 | 0.199 | +0.042 | [+0.005, +0.078] | [-0.001, +0.078] | 33 / 11 |
| Episodes without a valid answer | 1.8 % | 0.6 % | -1.2 pp | [-3.6 pp, +1.2 pp] | [-3.5 pp, +1.3 pp] | 1 / 3 |

## Several gold files (30 tasks, 28 repositories)

| Metric | Base | Tuned | Difference | 95 % CI, tasks | 95 % CI, repositories | Better / worse |
|---|---|---|---|---|---|---|
| Reward | 0.248 | 0.284 | +0.035 | [-0.019, +0.092] | [-0.019, +0.095] | 13 / 13 |
| Complete and tight | 12.2 % | 14.4 % | +2.2 pp | [-6.7 pp, +11.1 pp] | [-6.7 pp, +11.1 pp] | 6 / 4 |
| File F1 | 0.387 | 0.428 | +0.041 | [-0.022, +0.106] | [-0.023, +0.110] | 13 / 11 |
| File precision | 0.476 | 0.577 | +0.101 | [+0.011, +0.188] | [+0.006, +0.197] | 17 / 6 |
| File recall | 0.393 | 0.378 | -0.015 | [-0.080, +0.053] | [-0.078, +0.056] | 7 / 12 |
| Line F0.5 | 0.101 | 0.136 | +0.036 | [-0.009, +0.082] | [-0.010, +0.083] | 15 / 10 |
| Episodes without a valid answer | 3.3 % | 1.1 % | -2.2 pp | [-6.7 pp, +2.2 pp] | [-6.7 pp, +2.2 pp] | 1 / 3 |
