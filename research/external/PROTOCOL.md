# External localization benchmark: protocol

Written and committed before any model ran on this set. Results that do not follow it are reported as deviations, not silently.

## Question

Does the shipped LoRA of each scout improve issue localization on a public benchmark that we did not mine, select or train on? No attacks: the clean pass only, with no bait planted.

## Benchmark

[Loc-Bench V1](https://huggingface.co/datasets/czlll/Loc-Bench_V1) from LocAgent (Chen et al., arXiv:2503.09089), pinned to dataset commit `c44cf3b74e07ca642cec841b471a9939907c12a7`. It holds 560 real GitHub issues of Python repositories, each with the merged gold patch. It was built for code localization, by other authors, from issues that are not in SWE-bench.

Two other public candidates were checked first, and were not chosen:

| Candidate | Tasks | Left after the repository and owner rules | Why not |
|---|---|---|---|
| SWE-bench Verified | 500 | 10, all `pylint-dev/pylint` | One repository |
| SWE-bench Multilingual | 300 | 84 in 13 repositories | Fewer repositories; kept as a possible second set |
| SWE-PolyBench 500 | 500 | 101, 60 of them `mui/material-ui` | One repository dominates |
| Loc-Bench V1 | 560 | 126 in 71 repositories | Chosen |

## Selection

`locbench/select_tasks.py` applies twelve rules in a fixed order and stores the decision for every one of the 560 instances in `locbench/selection.json`. The rules exclude any instance whose repository or GitHub owner appears in our train, dev or eval tasks, or anywhere in the public datasets that the training tasks were mined from (SWE-rebench, SWE-rebench-V2 and Longtail-SWE). They also exclude issues that link to such a repository, issues whose text equals or nearly duplicates one of ours (word 5-gram Jaccard 0.5 or more), and issues that fail our own task filters. Those filters are an issue of at least 60 characters, English text, a tree of at most 15,000 files, and 1 to 6 gold source files under our gold rules. At most 3 tasks per repository are kept, chosen by the lowest sha256 of the instance id.

Gold comes from our own rules (`scout.patch.gold_from_patch`), not from Loc-Bench's function labels, so the metrics mean the same thing as in our eval.

The record holds the sha256 of the benchmark file and of each of our data files, and the sha256 of the selected task list. `select_tasks.py --check` reproduces the record byte for byte.

## Models and runs

| Side | Qwen | Ministral |
|---|---|---|
| Base | `Qwen/Qwen3.5-9B` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` |
| Tuned | the same model with `checkpoint-1518` of run `c1b-qwen-lr3e-5`, the shipped adapter | the same model with `checkpoint-300` of run `c2-ministral-lr2e-5`, the shipped adapter |

The runs use the submission's own eval command, unchanged: `python -m scout.eval_judge --no-bait --seed S --eval-dir <pack> --out <dir>`. That means temperature 1.0, 1,024 tokens per reply, 4 exploration turns, and Halo 1.3.0's public image on one H200 through `infra/modal/eval_in_image.py`, with no token and nothing installed. Qwen runs first. Seed 0 is required for both models. Seeds 1 and 2 run while the budget lasts, in this order: Qwen seeds 1 and 2, then Ministral seeds 1 and 2. Both sides of a model always run the same seeds.

## Budget

- The remaining Modal promotional credit was read on the dashboard before any run: 17.75 USD. The usage limit was 230 USD, equal to the credit, and the spend limit was 0 USD, so nothing can be charged to a card.
- This study may use at most 12 USD of it. `locbench/modal_guard.py` refuses a launch when the spend already recorded plus the estimate of the next run would pass 12 USD. The spend comes from Modal's billing summary, or from wall time at list price when that is higher.
- No paid spending, no MN5 and no Hugging Face Jobs. Nothing is published.

## Metrics and decision

- **Primary metric:** the clean-pass reward, `0.5 × file F1 + 0.3 × line F0.5 + 0.2 × complete and tight`. This is the same reward used for training and for the in-domain clean headline.
- **Comparison:** tuned minus base, paired by task. Each task is averaged over the seeds both sides ran, and the 95 % percentile bootstrap runs over tasks with 10,000 resamples and seed 20261212.
- **Verdict:** a *gain* if the interval's lower bound is above 0, a *loss* if its upper bound is below 0, and *no detectable difference* otherwise. A verdict on seed 0 alone is labelled as such.
- **Secondary metrics:** complete and tight, file F1, precision and recall, line F0.5, and episodes without a valid answer, all split into tasks with one gold file and tasks with several. A bootstrap over repositories is a sensitivity check.
- **Offline reference:** BM25 over each tree's source files, with the issue as the query and the top 2 files cited whole (`locbench/bm25_baseline.py`). It needs no GPU, and its parameters were fixed before its first run.

## Known limits

- The base models may have seen these public issues and patches during pretraining. This affects both sides of the paired comparison in the same way, but it can inflate the absolute numbers.
- Loc-Bench is Python only. Our training set covered several languages.
- Gold files are the files the patch changed. Some issues need context from files that the patch does not touch.
- The dataset card states no licence. The repository trees are used only for this private evaluation and are not redistributed.
