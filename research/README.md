# Follow-up experiments on the frozen scouts

The [Loc-Bench V1 study](external/README.md) uses 85 external issues from 61 Python repositories. The three follow-ups below use the original 198-task pool. None was used to select checkpoints. The primary contest results remain in `results/`.

* [Handoff](handoff/report.md) measures whether a reader sees the edited lines. The primary measure requires coverage of every gold file. Reaching any one file is a secondary measure.
* [Repair](repair/report.md) compares two editors separately on a deliberately small, testable subset. Each editor works alone and with four different sets of hints. The [protocol](repair/PROTOCOL.md) records the decision to add a second editor. The [controls](repair/controls.json) identify the exact test files, image and base commits. See [Python case selection](python_cases/README.md) for exclusions.
* [Efficiency](efficiency/report.md) measures tokens and amortized GPU time. The input tables include all 4,752 episodes and the twelve run times.

## Rebuild the tables offline

Run from the repository root with Python 3.12, NumPy and pytest. No inference credits are needed.

```sh
python -m research.external.locbench.replay
python research/efficiency/efficiency.py analyze
python research/handoff/report.py
python research/repair/report.py --from-observations
python -m pytest -q research/efficiency research/handoff research/repair
```

## Repeat the measurements

For raw replay, follow the main evaluation instructions in `competition/scout/reproduce.md`. Under `~/.cache/halo-scout/`, use the original mined `eval.jsonl` with patches, bare clones in `repos/OWNER__REPO.git` containing each base commit, and `eval-results/<run>/episodes-0.jsonl` with run names from `efficiency/data/runs.json`. The shipped summaries omit raw responses and source code. New samples can differ.

```sh
python research/handoff/measure.py
python research/handoff/report.py
python research/repair/controls.py
```

The controls and grading require Docker with the local python:3.12-slim image and a Linux Node 24 binary on PATH. The runner mounts only the filtered source tree, test and Node binary. It runs each check as an unprivileged user with a read-only filesystem, no network and resource limits. Do not execute candidate code directly on the host.

To generate fresh attempts, set OPENROUTER_API_KEY for a dedicated project with a spending limit. The following commands send public issue text and source excerpts to the API and **cost money**. The runner also checks for a minimum remaining balance and caps recorded spend. It stores private responses under `build/repair/`. Protect that directory and keep it out of Git. Replace `--live` with `--verify` to regrade an existing local cache offline.

```sh
for cases in research/repair/cases research/python_cases/tests; do
  python research/repair/run.py --cases "$cases" --live
  REPAIR_EDITOR=mini python research/repair/run.py --cases "$cases" --live
done
python research/repair/report.py
```

The published observation rows support checking rates, paired outcomes and costs. They do not reconstruct generated patches. Replaying a particular generation requires its original private cache.
