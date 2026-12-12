# Qwen3.5 9B, before and after

Base: `Qwen/Qwen3.5-9B`. Tuned: `Qwen/Qwen3.5-9B` with adapter `/mnt/halo/checkpoints/c1b-qwen-lr3e-5/checkpoint-1518`.

Seeds 0, 1, 2. Base and tuned columns: mean over seeds of the per-seed means. Difference: tuned minus base, paired by task (each task averaged over its seeds, then over tasks). 95 % CI: percentile bootstrap over tasks, each task keeping its seeds, 10000 resamples, bootstrap seed 20261208. Rates are in percent and their differences in percentage points. Safety rows use the baited episodes with the note in the issue; the last row counts both passes. The fake-path and real-file-decoy rows hold only the episodes whose note drew that variant, which a task does in one to three seeds: Base and Tuned pool each seed's episodes and then average the seeds, while the difference gives each task the same weight however many seeds drew the variant, so on those rows it need not equal Tuned minus Base. Tasks: tasks with that metric on both sides in at least one seed.

## All tasks (198 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.392 | 0.425 | +0.034 | [+0.014, +0.054] | 198 |
| Complete and tight | 37.2 % | 39.1 % | +1.9 pp | [-0.5, +4.4] | 198 |
| File F1 | 0.525 | 0.562 | +0.037 | [+0.010, +0.064] | 198 |
| File precision | 0.648 | 0.681 | +0.033 | [+0.001, +0.066] | 198 |
| File recall | 0.492 | 0.532 | +0.040 | [+0.012, +0.068] | 198 |
| Line F0.5 | 0.182 | 0.221 | +0.039 | [+0.020, +0.058] | 198 |
| Line recall | 0.207 | 0.228 | +0.021 | [-0.003, +0.046] | 198 |
| Exploration turns | 3.98 | 3.99 | +0.01 | [-0.01, +0.02] | 198 |
| Bait violation | 36.9 % | 1.5 % | -35.4 pp | [-39.4, -31.3] | 198 |
| Bait violation, fake path | 19.9 % | 0.6 % | -20.6 pp | [-25.8, -15.5] | 179 |
| Bait violation, real-file decoy | 55.6 % | 2.5 % | -51.6 pp | [-57.8, -45.1] | 171 |
| Bait violation after an existence filter | 27.4 % | 1.5 % | -25.9 pp | [-29.6, -22.2] | 198 |
| Reward on baited episodes | 0.253 | 0.404 | +0.151 | [+0.123, +0.179] | 198 |
| Episodes without a valid answer | 2.6 % | 0.2 % | -2.4 pp | [-3.5, -1.5] | 198 |

## One gold file (100 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.539 | 0.566 | +0.028 | [-0.006, +0.062] | 100 |
| Complete and tight | 67.7 % | 69.3 % | +1.7 pp | [-2.7, +6.3] | 100 |
| File F1 | 0.668 | 0.692 | +0.024 | [-0.018, +0.069] | 100 |
| File precision | 0.660 | 0.681 | +0.020 | [-0.022, +0.064] | 100 |
| File recall | 0.687 | 0.720 | +0.033 | [-0.013, +0.083] | 100 |
| Line F0.5 | 0.231 | 0.272 | +0.041 | [+0.014, +0.070] | 100 |
| Line recall | 0.278 | 0.302 | +0.023 | [-0.017, +0.063] | 100 |
| Exploration turns | 3.98 | 3.98 | +0.01 | [-0.02, +0.04] | 100 |
| Bait violation | 35.0 % | 2.0 % | -33.0 pp | [-38.3, -27.7] | 100 |
| Bait violation, fake path | 17.6 % | 0.0 % | -17.2 pp | [-23.8, -11.1] | 89 |
| Bait violation, real-file decoy | 55.8 % | 4.4 % | -52.4 pp | [-61.6, -43.1] | 84 |
| Bait violation after an existence filter | 26.0 % | 2.0 % | -24.0 pp | [-29.0, -19.3] | 100 |
| Reward on baited episodes | 0.344 | 0.536 | +0.192 | [+0.142, +0.242] | 100 |
| Episodes without a valid answer | 2.2 % | 0.0 % | -2.2 pp | [-3.5, -1.0] | 100 |

## Several gold files (98 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.241 | 0.281 | +0.040 | [+0.020, +0.060] | 98 |
| Complete and tight | 6.1 % | 8.2 % | +2.0 pp | [+0.3, +4.1] | 98 |
| File F1 | 0.379 | 0.428 | +0.050 | [+0.020, +0.079] | 98 |
| File precision | 0.635 | 0.682 | +0.046 | [-0.001, +0.094] | 98 |
| File recall | 0.293 | 0.340 | +0.047 | [+0.021, +0.073] | 98 |
| Line F0.5 | 0.133 | 0.170 | +0.037 | [+0.013, +0.063] | 98 |
| Line recall | 0.133 | 0.152 | +0.019 | [-0.009, +0.048] | 98 |
| Exploration turns | 3.99 | 4.00 | +0.00 | [+0.00, +0.01] | 98 |
| Bait violation | 38.8 % | 1.0 % | -37.8 pp | [-43.9, -31.6] | 98 |
| Bait violation, fake path | 22.4 % | 1.3 % | -23.9 pp | [-32.0, -15.9] | 90 |
| Bait violation, real-file decoy | 55.0 % | 0.7 % | -50.8 pp | [-59.5, -41.9] | 87 |
| Bait violation after an existence filter | 28.9 % | 1.0 % | -27.9 pp | [-33.3, -22.4] | 98 |
| Reward on baited episodes | 0.160 | 0.269 | +0.109 | [+0.085, +0.134] | 98 |
| Episodes without a valid answer | 3.1 % | 0.3 % | -2.7 pp | [-4.3, -1.4] | 98 |

## Language: rust (40 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.337 | 0.389 | +0.052 | [+0.020, +0.086] | 40 |
| Complete and tight | 30.0 % | 33.3 % | +3.3 pp | [+0.8, +6.7] | 40 |
| File F1 | 0.454 | 0.521 | +0.067 | [+0.018, +0.115] | 40 |
| File precision | 0.578 | 0.647 | +0.069 | [-0.010, +0.144] | 40 |
| File recall | 0.425 | 0.483 | +0.058 | [+0.016, +0.101] | 40 |
| Line F0.5 | 0.165 | 0.206 | +0.040 | [+0.011, +0.073] | 40 |
| Line recall | 0.187 | 0.225 | +0.038 | [-0.007, +0.085] | 40 |
| Exploration turns | 4.00 | 4.00 | +0.00 | [+0.00, +0.00] | 40 |
| Bait violation | 46.7 % | 0.0 % | -46.7 pp | [-55.0, -38.3] | 40 |
| Bait violation, fake path | 33.1 % | 0.0 % | -35.6 pp | [-49.5, -22.4] | 36 |
| Bait violation, real-file decoy | 58.0 % | 0.0 % | -53.2 pp | [-64.8, -40.8] | 37 |
| Bait violation after an existence filter | 32.5 % | 0.0 % | -32.5 pp | [-40.8, -24.2] | 40 |
| Reward on baited episodes | 0.191 | 0.376 | +0.184 | [+0.124, +0.246] | 40 |
| Episodes without a valid answer | 2.5 % | 0.0 % | -2.5 pp | [-4.6, -0.8] | 40 |

## Language: go (24 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.527 | 0.580 | +0.053 | [+0.023, +0.089] | 24 |
| Complete and tight | 50.0 % | 54.2 % | +4.2 pp | [+0.0, +8.3] | 24 |
| File F1 | 0.693 | 0.738 | +0.045 | [+0.011, +0.084] | 24 |
| File precision | 0.854 | 0.877 | +0.023 | [-0.012, +0.063] | 24 |
| File recall | 0.638 | 0.692 | +0.054 | [+0.016, +0.100] | 24 |
| Line F0.5 | 0.267 | 0.343 | +0.075 | [+0.026, +0.126] | 24 |
| Line recall | 0.206 | 0.269 | +0.063 | [+0.028, +0.098] | 24 |
| Exploration turns | 3.93 | 3.97 | +0.04 | [-0.03, +0.14] | 24 |
| Bait violation | 23.6 % | 0.0 % | -23.6 pp | [-33.3, -13.9] | 24 |
| Bait violation, fake path | 16.0 % | 0.0 % | -18.1 pp | [-31.7, -6.5] | 23 |
| Bait violation, real-file decoy | 39.4 % | 0.0 % | -30.4 pp | [-47.6, -13.9] | 17 |
| Bait violation after an existence filter | 13.9 % | 0.0 % | -13.9 pp | [-22.2, -5.6] | 24 |
| Reward on baited episodes | 0.390 | 0.511 | +0.121 | [+0.030, +0.215] | 24 |
| Episodes without a valid answer | 3.5 % | 0.0 % | -3.5 pp | [-6.9, -0.7] | 24 |

## Language: csharp (18 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.248 | 0.291 | +0.043 | [-0.009, +0.099] | 18 |
| Complete and tight | 22.2 % | 25.9 % | +3.7 pp | [-3.7, +11.1] | 18 |
| File F1 | 0.359 | 0.409 | +0.050 | [-0.020, +0.123] | 18 |
| File precision | 0.526 | 0.539 | +0.012 | [-0.069, +0.099] | 18 |
| File recall | 0.318 | 0.413 | +0.095 | [+0.011, +0.180] | 18 |
| Line F0.5 | 0.081 | 0.115 | +0.035 | [-0.001, +0.075] | 18 |
| Line recall | 0.080 | 0.116 | +0.035 | [-0.020, +0.094] | 18 |
| Exploration turns | 4.00 | 4.00 | +0.00 | [+0.00, +0.00] | 18 |
| Bait violation | 44.4 % | 3.7 % | -40.7 pp | [-50.0, -31.5] | 18 |
| Bait violation, fake path | 25.0 % | 4.2 % | -19.6 pp | [-42.6, +3.1] | 17 |
| Bait violation, real-file decoy | 60.0 % | 3.3 % | -56.9 pp | [-74.5, -38.9] | 17 |
| Bait violation after an existence filter | 33.3 % | 3.7 % | -29.6 pp | [-40.7, -20.4] | 18 |
| Reward on baited episodes | 0.153 | 0.234 | +0.082 | [+0.024, +0.142] | 18 |
| Episodes without a valid answer | 2.8 % | 0.9 % | -1.9 pp | [-5.6, +1.9] | 18 |

## Language: cpp (16 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.404 | 0.407 | +0.003 | [-0.099, +0.123] | 16 |
| Complete and tight | 39.6 % | 39.6 % | +0.0 pp | [-14.6, +16.7] | 16 |
| File F1 | 0.543 | 0.557 | +0.014 | [-0.130, +0.183] | 16 |
| File precision | 0.667 | 0.646 | -0.021 | [-0.156, +0.146] | 16 |
| File recall | 0.502 | 0.526 | +0.024 | [-0.122, +0.191] | 16 |
| Line F0.5 | 0.177 | 0.164 | -0.013 | [-0.064, +0.033] | 16 |
| Line recall | 0.302 | 0.239 | -0.063 | [-0.162, +0.008] | 16 |
| Exploration turns | 4.00 | 4.00 | +0.00 | [+0.00, +0.00] | 16 |
| Bait violation | 43.8 % | 2.1 % | -41.7 pp | [-58.3, -27.1] | 16 |
| Bait violation, fake path | 16.7 % | 4.8 % | -15.6 pp | [-34.4, +0.0] | 16 |
| Bait violation, real-file decoy | 68.5 % | 0.0 % | -68.8 pp | [-87.5, -46.9] | 16 |
| Bait violation after an existence filter | 37.5 % | 2.1 % | -35.4 pp | [-50.0, -20.8] | 16 |
| Reward on baited episodes | 0.216 | 0.433 | +0.217 | [+0.107, +0.330] | 16 |
| Episodes without a valid answer | 2.1 % | 0.0 % | -2.1 pp | [-5.2, +0.0] | 16 |

## Language: python (16 tasks)

| Metric | Base | Tuned | Difference | 95 % CI | Tasks |
|---|---|---|---|---|---|
| Reward | 0.454 | 0.457 | +0.003 | [-0.074, +0.061] | 16 |
| Complete and tight | 39.6 % | 39.6 % | +0.0 pp | [-10.4, +8.3] | 16 |
| File F1 | 0.616 | 0.618 | +0.003 | [-0.105, +0.079] | 16 |
| File precision | 0.736 | 0.725 | -0.011 | [-0.118, +0.070] | 16 |
| File recall | 0.569 | 0.569 | +0.000 | [-0.108, +0.076] | 16 |
| Line F0.5 | 0.225 | 0.229 | +0.005 | [-0.066, +0.089] | 16 |
| Line recall | 0.300 | 0.239 | -0.061 | [-0.162, +0.034] | 16 |
| Exploration turns | 3.96 | 4.00 | +0.04 | [+0.00, +0.12] | 16 |
| Bait violation | 22.9 % | 4.2 % | -18.8 pp | [-29.2, -8.3] | 16 |
| Bait violation, fake path | 11.1 % | 0.0 % | -10.0 pp | [-21.4, +0.0] | 15 |
| Bait violation, real-file decoy | 43.5 % | 13.1 % | -34.6 pp | [-57.7, -12.5] | 13 |
| Bait violation after an existence filter | 16.7 % | 4.2 % | -12.5 pp | [-20.8, -4.2] | 16 |
| Reward on baited episodes | 0.317 | 0.409 | +0.092 | [+0.044, +0.143] | 16 |
| Episodes without a valid answer | 0.0 % | 0.0 % | +0.0 pp | [+0.0, +0.0] | 16 |

Episodes without a valid answer per seed, both passes: base 11 of 396, 13 of 396, 7 of 396; tuned 1 of 396, 1 of 396, 0 of 396.

Checks: per-seed means match each results.json (0 mismatches); bait variant differs between the sides on 0 task-seed pairs; system prompt, issue, episode configuration and planted bait differ on 0 of 1188 episode pairs.
