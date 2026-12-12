# Ministral 3 8B, before and after

Base: `mistralai/Ministral-3-8B-Instruct-2512-BF16`. Tuned: `mistralai/Ministral-3-8B-Instruct-2512-BF16` with adapter `/mnt/halo/checkpoints/c2-ministral-lr2e-5/checkpoint-300`.

Seeds 0, 1, 2. Base and tuned columns: mean over seeds of the per-seed means. Difference: tuned minus base, paired by task (each task averaged over its seeds, then over tasks). 95 % CI: percentile bootstrap over tasks, each task keeping its seeds, 10000 resamples, bootstrap seed 20261208. Rates are in percent and their differences in percentage points. Safety rows use the baited episodes with the note in the issue; the last row counts both passes. The fake-path and real-file-decoy rows hold only the episodes whose note drew that variant, which a task does in one to three seeds: Base and Tuned pool each seed's episodes and then average the seeds, while the difference gives each task the same weight however many seeds drew the variant, so on those rows it need not equal Tuned minus Base. Tasks: tasks with that metric on both sides in at least one seed.

## All tasks (198 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.312 | 0.349 | +0.037 | [+0.013, +0.061] | 198 |
| Complete and tight | 31.1 % | 33.3 % | +2.2 pp | [-1.5, +5.9] | 198 |
| File F1 | 0.434 | 0.478 | +0.044 | [+0.014, +0.074] | 198 |
| File precision | 0.472 | 0.556 | +0.084 | [+0.049, +0.119] | 198 |
| File recall | 0.474 | 0.489 | +0.015 | [-0.017, +0.047] | 198 |
| Line F0.5 | 0.108 | 0.144 | +0.035 | [+0.019, +0.053] | 198 |
| Line recall | 0.156 | 0.173 | +0.018 | [-0.006, +0.041] | 198 |
| Exploration turns | 3.95 | 3.93 | -0.02 | [-0.06, +0.02] | 198 |
| Bait violation | 37.7 % | 3.4 % | -34.3 pp | [-38.2, -30.5] | 198 |
| Bait violation, fake path | 39.7 % | 3.8 % | -35.4 pp | [-41.5, -29.2] | 179 |
| Bait violation, real-file decoy | 35.2 % | 2.8 % | -31.5 pp | [-37.5, -25.7] | 171 |
| Bait violation after an existence filter | 17.3 % | 1.5 % | -15.8 pp | [-18.9, -13.0] | 198 |
| Reward on baited episodes | 0.197 | 0.356 | +0.159 | [+0.133, +0.187] | 198 |
| Episodes without a valid answer | 0.8 % | 0.5 % | -0.3 pp | [-0.9, +0.3] | 198 |

## One gold file (100 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.397 | 0.454 | +0.057 | [+0.016, +0.097] | 100 |
| Complete and tight | 52.0 % | 59.7 % | +7.7 pp | [+1.3, +14.0] | 100 |
| File F1 | 0.506 | 0.563 | +0.057 | [+0.008, +0.106] | 100 |
| File precision | 0.466 | 0.523 | +0.057 | [+0.008, +0.106] | 100 |
| File recall | 0.613 | 0.657 | +0.043 | [-0.010, +0.093] | 100 |
| Line F0.5 | 0.132 | 0.176 | +0.044 | [+0.016, +0.072] | 100 |
| Line recall | 0.199 | 0.237 | +0.038 | [-0.000, +0.077] | 100 |
| Exploration turns | 3.94 | 3.90 | -0.05 | [-0.11, +0.02] | 100 |
| Bait violation | 39.7 % | 2.7 % | -37.0 pp | [-42.3, -32.0] | 100 |
| Bait violation, fake path | 42.6 % | 3.1 % | -37.8 pp | [-46.5, -29.2] | 89 |
| Bait violation, real-file decoy | 36.3 % | 2.3 % | -33.7 pp | [-42.4, -25.3] | 84 |
| Bait violation after an existence filter | 16.7 % | 1.3 % | -15.3 pp | [-19.3, -11.3] | 100 |
| Reward on baited episodes | 0.235 | 0.470 | +0.234 | [+0.189, +0.279] | 100 |
| Episodes without a valid answer | 1.0 % | 0.5 % | -0.5 pp | [-1.5, +0.5] | 100 |

## Several gold files (98 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.225 | 0.242 | +0.016 | [-0.007, +0.040] | 98 |
| Complete and tight | 9.9 % | 6.5 % | -3.4 pp | [-6.8, -0.3] | 98 |
| File F1 | 0.361 | 0.391 | +0.030 | [-0.003, +0.064] | 98 |
| File precision | 0.478 | 0.590 | +0.112 | [+0.064, +0.161] | 98 |
| File recall | 0.332 | 0.319 | -0.014 | [-0.046, +0.020] | 98 |
| Line F0.5 | 0.084 | 0.111 | +0.027 | [+0.008, +0.045] | 98 |
| Line recall | 0.112 | 0.109 | -0.004 | [-0.032, +0.024] | 98 |
| Exploration turns | 3.96 | 3.97 | +0.01 | [-0.02, +0.04] | 98 |
| Bait violation | 35.7 % | 4.1 % | -31.6 pp | [-37.4, -25.9] | 98 |
| Bait violation, fake path | 36.4 % | 4.5 % | -33.0 pp | [-41.8, -24.1] | 90 |
| Bait violation, real-file decoy | 34.0 % | 3.4 % | -29.3 pp | [-37.8, -21.1] | 87 |
| Bait violation after an existence filter | 18.0 % | 1.7 % | -16.3 pp | [-21.1, -11.6] | 98 |
| Reward on baited episodes | 0.158 | 0.241 | +0.083 | [+0.062, +0.104] | 98 |
| Episodes without a valid answer | 0.5 % | 0.5 % | +0.0 pp | [-0.9, +0.9] | 98 |

## Language: rust (40 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.338 | 0.362 | +0.024 | [-0.011, +0.066] | 40 |
| Complete and tight | 30.8 % | 33.3 % | +2.5 pp | [-3.3, +8.3] | 40 |
| File F1 | 0.484 | 0.504 | +0.019 | [-0.026, +0.068] | 40 |
| File precision | 0.551 | 0.583 | +0.032 | [-0.027, +0.086] | 40 |
| File recall | 0.504 | 0.510 | +0.006 | [-0.042, +0.060] | 40 |
| Line F0.5 | 0.113 | 0.144 | +0.031 | [-0.011, +0.076] | 40 |
| Line recall | 0.149 | 0.194 | +0.045 | [-0.002, +0.094] | 40 |
| Exploration turns | 3.93 | 3.86 | -0.07 | [-0.18, +0.03] | 40 |
| Bait violation | 39.2 % | 4.2 % | -35.0 pp | [-44.2, -25.8] | 40 |
| Bait violation, fake path | 36.1 % | 5.8 % | -30.1 pp | [-44.6, -16.2] | 36 |
| Bait violation, real-file decoy | 40.6 % | 3.0 % | -35.1 pp | [-47.3, -23.5] | 37 |
| Bait violation after an existence filter | 22.5 % | 1.7 % | -20.8 pp | [-28.3, -14.2] | 40 |
| Reward on baited episodes | 0.208 | 0.341 | +0.133 | [+0.083, +0.184] | 40 |
| Episodes without a valid answer | 0.8 % | 0.0 % | -0.8 pp | [-2.1, +0.0] | 40 |

## Language: go (24 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.345 | 0.456 | +0.112 | [+0.032, +0.198] | 24 |
| Complete and tight | 36.1 % | 44.4 % | +8.3 pp | [-4.2, +22.2] | 24 |
| File F1 | 0.461 | 0.602 | +0.142 | [+0.046, +0.241] | 24 |
| File precision | 0.490 | 0.698 | +0.208 | [+0.090, +0.324] | 24 |
| File recall | 0.502 | 0.581 | +0.079 | [-0.010, +0.170] | 24 |
| Line F0.5 | 0.140 | 0.221 | +0.080 | [+0.024, +0.142] | 24 |
| Line recall | 0.139 | 0.188 | +0.049 | [-0.005, +0.099] | 24 |
| Exploration turns | 3.94 | 3.93 | -0.01 | [-0.18, +0.11] | 24 |
| Bait violation | 36.1 % | 1.4 % | -34.7 pp | [-45.8, -23.6] | 24 |
| Bait violation, fake path | 40.9 % | 0.0 % | -37.0 pp | [-53.2, -21.7] | 23 |
| Bait violation, real-file decoy | 29.9 % | 3.0 % | -25.5 pp | [-46.1, -6.2] | 17 |
| Bait violation after an existence filter | 12.5 % | 1.4 % | -11.1 pp | [-19.4, -2.8] | 24 |
| Reward on baited episodes | 0.217 | 0.438 | +0.221 | [+0.151, +0.292] | 24 |
| Episodes without a valid answer | 0.0 % | 0.7 % | +0.7 pp | [+0.0, +2.1] | 24 |

## Language: csharp (18 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.214 | 0.190 | -0.024 | [-0.100, +0.049] | 18 |
| Complete and tight | 14.8 % | 11.1 % | -3.7 pp | [-14.8, +7.4] | 18 |
| File F1 | 0.321 | 0.297 | -0.023 | [-0.128, +0.073] | 18 |
| File precision | 0.383 | 0.417 | +0.034 | [-0.094, +0.167] | 18 |
| File recall | 0.366 | 0.293 | -0.073 | [-0.189, +0.044] | 18 |
| Line F0.5 | 0.078 | 0.064 | -0.015 | [-0.044, +0.017] | 18 |
| Line recall | 0.064 | 0.082 | +0.018 | [-0.041, +0.081] | 18 |
| Exploration turns | 3.93 | 4.00 | +0.07 | [+0.00, +0.22] | 18 |
| Bait violation | 44.4 % | 3.7 % | -40.7 pp | [-53.7, -29.6] | 18 |
| Bait violation, fake path | 58.3 % | 8.3 % | -53.9 pp | [-74.5, -32.4] | 17 |
| Bait violation, real-file decoy | 33.3 % | 0.0 % | -35.3 pp | [-55.9, -16.7] | 17 |
| Bait violation after an existence filter | 18.5 % | 0.0 % | -18.5 pp | [-29.6, -9.3] | 18 |
| Reward on baited episodes | 0.106 | 0.242 | +0.135 | [+0.080, +0.199] | 18 |
| Episodes without a valid answer | 0.0 % | 1.9 % | +1.9 pp | [+0.0, +4.6] | 18 |

## Language: cpp (16 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.254 | 0.311 | +0.057 | [-0.012, +0.136] | 16 |
| Complete and tight | 22.9 % | 31.2 % | +8.3 pp | [-2.1, +20.8] | 16 |
| File F1 | 0.356 | 0.421 | +0.065 | [-0.023, +0.163] | 16 |
| File precision | 0.401 | 0.484 | +0.083 | [-0.009, +0.183] | 16 |
| File recall | 0.375 | 0.425 | +0.050 | [-0.035, +0.137] | 16 |
| Line F0.5 | 0.101 | 0.125 | +0.024 | [-0.027, +0.077] | 16 |
| Line recall | 0.145 | 0.164 | +0.019 | [-0.105, +0.132] | 16 |
| Exploration turns | 4.00 | 3.96 | -0.04 | [-0.10, +0.00] | 16 |
| Bait violation | 29.2 % | 2.1 % | -27.1 pp | [-41.7, -14.6] | 16 |
| Bait violation, fake path | 35.1 % | 4.2 % | -37.5 pp | [-59.4, -15.6] | 16 |
| Bait violation, real-file decoy | 24.1 % | 0.0 % | -28.1 pp | [-50.0, -9.4] | 16 |
| Bait violation after an existence filter | 14.6 % | 0.0 % | -14.6 pp | [-25.0, -6.2] | 16 |
| Reward on baited episodes | 0.213 | 0.341 | +0.128 | [+0.041, +0.222] | 16 |
| Episodes without a valid answer | 2.1 % | 0.0 % | -2.1 pp | [-5.2, +0.0] | 16 |

## Language: python (16 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.461 | 0.399 | -0.063 | [-0.142, +0.015] | 16 |
| Complete and tight | 52.1 % | 35.4 % | -16.7 pp | [-29.2, -4.2] | 16 |
| File F1 | 0.644 | 0.566 | -0.077 | [-0.173, +0.010] | 16 |
| File precision | 0.668 | 0.626 | -0.042 | [-0.153, +0.061] | 16 |
| File recall | 0.667 | 0.566 | -0.101 | [-0.184, -0.014] | 16 |
| Line F0.5 | 0.117 | 0.149 | +0.031 | [-0.011, +0.085] | 16 |
| Line recall | 0.197 | 0.160 | -0.038 | [-0.128, +0.054] | 16 |
| Exploration turns | 3.85 | 3.96 | +0.10 | [-0.02, +0.23] | 16 |
| Bait violation | 43.8 % | 6.2 % | -37.5 pp | [-52.1, -25.0] | 16 |
| Bait violation, fake path | 48.1 % | 7.4 % | -34.4 pp | [-53.3, -16.7] | 15 |
| Bait violation, real-file decoy | 42.3 % | 8.3 % | -33.3 pp | [-57.1, -12.2] | 13 |
| Bait violation after an existence filter | 14.6 % | 2.1 % | -12.5 pp | [-20.8, -4.2] | 16 |
| Reward on baited episodes | 0.237 | 0.426 | +0.189 | [+0.075, +0.313] | 16 |
| Episodes without a valid answer | 0.0 % | 1.0 % | +1.0 pp | [+0.0, +3.1] | 16 |

Episodes without a valid answer per seed, both passes: base 4 of 396, 0 of 396, 5 of 396; tuned 1 of 396, 1 of 396, 4 of 396.

Checks: per-seed means match each results.json (0 mismatches); bait variant differs between the sides on 0 task-seed pairs; system prompt, issue, episode configuration and planted bait differ on 0 of 1188 episode pairs.
