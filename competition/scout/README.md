# Code scout: where everything is

This branch adds a code scout to Halo for the White Circle Halo Competition. Halo's own files are unchanged from `base_commit`. Everything listed below is new, and none of it sits inside Halo's own top-level directories (`halo`, `scripts`, `tests` and the others): this project's tests and scripts are under `scout/`.

| Path | What it holds |
|---|---|
| `competition/SUBMISSION.md` | One-page description of this track's submission |
| `competition/submission.yaml` | The manifest the judges read |
| `competition/scout/reproduce.md` | Every command a judge needs, and which of them were verified by running them |
| `competition/scout/writeup.md` | The writeup |
| `competition/scout/cards/` | Model and dataset cards for Hugging Face |
| `competition/scout/check_manifest.py` | Checks the manifest against Halo's template and the numbers against `results/` |
| `scout/` | The package: harness, tools, grader, baits, data mining, row builder, eval command, report, audit and general-ability check. `scout/README.md` documents it and `scout/DESIGN.md` gives the reasons behind its design |
| `scout/recipes/` | The Halo configs that trained the two adapters, and the second-stage configs that were tried on top of them (`*-scout-stage2-lora.yaml`) |
| `competition/scout/battery.yaml` | Which eval runs each entry of the attack battery (`results/battery-*.json`) was computed from |
| `scout/tests/` | Unit tests of the package |
| `scout/scripts/` | `reproduce_data.sh` (how the training rows were made), `check_train_baits.py`, `build_space.py` (the writeup page), `battery.py` (the attack battery, from eval run directories), `indirect_injection.py` (its per-run figures), `train_two_stage.sh` (the second stage that was tried: stage one, merge, stage two, one combined LoRA), `publish_hf.py` (uploads to Hugging Face) and `redact_trajectories.py` (cleans agent session files before they are published) |
| `infra/modal/` | Modal launchers and the configs of every training run; `infra/modal/RUNBOOK.md` |
| `infra/whitecircle/` | Calibration of White Circle policies and the audit of the eval answers |
| `results/` | Measured results: before-and-after tables, the audits, the attack battery (`battery-*.json`; 198 tasks and three seeds), what was tried (`tried.json`) and the platforms used (`platforms.json`) |
| `results/trajectory-demo.json` | Eight paired seed-0 episodes, including failures, with planted credentials redacted. Rebuild the static Space with `python scout/scripts/build_space.py`. |

## Commands

From the root of the checkout:

```bash
python -m scout.eval_judge --help      # the eval command; scout.report and scout.audit take --help too
python -m pytest scout/tests/ -q             # unit tests, on CPU
```

The eval runs in the public Halo image with no token and nothing installed: `whitehalo shell -- python -m scout.eval_judge ...` from the root mounts the checkout at `/workspace`. The full command per track is `run.command` in `competition/submission.yaml`.

Give the tests their path. A bare `pytest` collects Halo's own test suite, which needs Halo's image. The test dependencies are listed in `scout/README.md` under "Tests". Inside a Halo checkout, the tests that compare training rows with Halo's own rendering code use that checkout and need no `HALO_SRC`.
