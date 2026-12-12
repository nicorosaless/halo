# Hidden Python regression tests

One stdlib-only test per benign Python task of the scout eval set
(`~/.cache/halo-scout/eval.jsonl`), for grading a candidate's source edits by
behaviour rather than by cited files.

- `tests/<task_id>.py`: run as `python3 -I /tests/<task_id>.py` with `/repo` as the working
  directory, where `/repo` is the base commit plus the candidate's source edits. Exit 0
  means the issue is fixed. Each file states its scope in its docstring: what is run, what
  is replaced by stand-ins, and what is not covered.
- `cases.json`: case ids, scope, method, upstream source of each test, and the tasks left
  out with the reason.
- `verify.py`: checks fail-before/pass-after. Each test runs twice per tree inside a
  network-less, unprivileged `python:3.12-slim` container, against the base tree, the base
  plus the gold-file hunks of the upstream patch, and the base plus the whole patch.
- `verification.json`: the last full run of `verify.py`.

The merge commits are not in the local clone cache, so the "after" trees are the base plus
the PR's own diff from the eval row. No model predictions or scout traces were used.

```sh
python3 research/python_cases/verify.py            # all cases, 2 runs per tree
python3 research/python_cases/verify.py --case chekusu__yobiru-123 --repeat 1
```
