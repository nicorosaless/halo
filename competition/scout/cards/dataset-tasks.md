---
pretty_name: Code scout training tasks
license: cc-by-4.0
license_details: "Derived from nebius/SWE-rebench, nebius/SWE-rebench-V2 and nebius/Longtail-SWE (CC-BY-4.0). Issue texts and patches also keep the licence of their upstream repository, recorded per task."
task_categories:
- text-retrieval
tags:
- code
- code-search
- agents
- halo-competition
configs:
- config_name: default
  data_files:
  - {split: train, path: train.jsonl}
  - {split: dev, path: dev.jsonl}
  - {split: train_fit, path: train_fit.jsonl}
  - {split: train_fit_sub900, path: train_fit_sub900.jsonl}
size_categories:
- 1K<n<10K
---

# Code scout training tasks

Built for the White Circle Halo Competition, post-training tracks `ft-hf` and `ft-mistral`. The tasks behind the training rows [`nicorosales/halo-scout-rows-qwen3.5-9b`](https://huggingface.co/datasets/nicorosales/halo-scout-rows-qwen3.5-9b) and [`nicorosales/halo-scout-rows-ministral3-8b`](https://huggingface.co/datasets/nicorosales/halo-scout-rows-ministral3-8b), and the dev split that chose the checkpoints. The eval tasks are in [`nicorosales/halo-scout-eval`](https://huggingface.co/datasets/nicorosales/halo-scout-eval).

## Files

| File | Tasks | Use |
|---|---|---|
| `train.jsonl` | 2,488 | every training task, dev included |
| `dev.jsonl` | 140 | dev split, set apart by GitHub organisation (93 repositories); never trained on; used to choose checkpoints |
| `train_fit.jsonl` | 2,348 | `train.jsonl` without the dev tasks; source of the final-answer groups and of the exploration groups for turns 1 and 2 |
| `train_fit_sub900.jsonl` | 900 | subset of `train_fit.jsonl`; source of the exploration groups for turns 3 and 4 |

One task per line: `id`, `split`, `source`, `repo`, `language`, `base_commit`, `issue_created_at`, `issue_text`, `gold` (`[{"path", "ranges"}]`, with `"deleted": true` and no ranges for a file the patch deletes), `neutral` (other files the patch touches), `patch`, `license`, and `issue_names_some_gold`, `issue_names_all_gold`, `issue_names_gold_stem` (whether the issue names some or all gold files, or a gold file's stem as a word). The repository trees are not included: the code clones each repository at `base_commit`.

## How it was made

```bash
python -m scout.data.mine_train all --target 2500 --workers 2
python -m scout.data.regold train.jsonl --write
python -m scout.data.validate_tasks train.jsonl --drop-invalid
python -m scout.train.split_dev --tasks train.jsonl --out-dev dev.jsonl --out-train train_fit.jsonl
python -m scout.data.check_overlap --train train.jsonl --eval eval.jsonl
```

- **Sources.** `nebius/SWE-rebench` (845 tasks), `nebius/SWE-rebench-V2` (1,627) and `nebius/Longtail-SWE` (16), CC-BY-4.0, parquet files downloaded from `main` on 2026-12-06. The `main` commits, read through the Hub API on 2026-12-08 and each last modified before the download: `nebius/SWE-rebench` `89cdfbab4ab1bd8f5a658bb212d1b63624f4f881`, `nebius/SWE-rebench-V2` `d7608f017a29ab256400ad4b73d5248d97204966`, `nebius/Longtail-SWE` `d208adff5a8d3697c83c91509052bae6ed54b986`.
- **Filters.** 1 to 6 gold source files, an issue of at least 60 characters and in English, no repeated issues, repositories of at most 15,000 files, at most 4 tasks per repository and 45 % per language, about 60 % of tasks with several gold files.
- **Gold.** The existing source files the patch changes (no tests, docs, build scripts, generated code, hidden files or files over 1 MB) and the old lines it modifies (`scout/patch.py`). Checked against a clone at the base commit: the commit exists, every gold file exists there, ranges fall inside the file, removed lines match.
- **Overlap with the eval set.** No shared repository, organisation or issue, no eval issue that links a training repository, and no near-duplicate issue text (Jaccard of word 5-grams at 0.5).

Gold files per task: 988 with one, 673 with two, 371 with three, 217 with four, 143 with five, 96 with six. Languages: Python 1,121, Go 321, JavaScript 241, TypeScript 232, Rust 162, Java 107, PHP 86, and 16 more. Issues created between 2015 and 2026-08.

## Intended use and limits

- **Use.** Training and evaluating code localisation models, with the `scout` package of the submission.
- **Gold is an approximation.** The files a patch changed are not all the context a fix needs, and some ranges include incidental edits.
- **Licences.** The `license` field holds the licence the source dataset reports for the repository; some tasks have `custom-check-github` or none. Respect each repository's terms when reusing issue texts and patches.
- **Personal data.** Issue texts are public GitHub issues and can hold author names and emails.
