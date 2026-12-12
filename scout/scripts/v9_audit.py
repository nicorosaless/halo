"""Audit of a v9 row file (scout.train.v9_rows) beyond scout.train.v7_audit's per-row checks.

  python scout/scripts/v9_audit.py --rows v9/qwen9b_v9.rows.jsonl --new v9/qwen9b_v9.new.rows.jsonl \\
      --meta v9/qwen9b_v9.new.meta.jsonl --v8 v8/qwen9b_v8.rows.jsonl --a STAGE_A_DIRS... --tasks train.jsonl \\
      --exclude v7/excluded_all.txt --dev dev.jsonl --eval eval.jsonl --dev-large v7/dev_large.jsonl --out audit.json

Checks (each a count of failures; the audit fails when any is not 0):
  v8_lines          the v9 file is the v8 file's lines byte for byte plus the new file's lines (as multisets)
  held_out          a new row of a left-out, dev, dev_large or eval task, or of one of their repositories
  eval_wording      a new row whose user messages hold a 5-word phrase of an eval-side template (fake path, decoy,
                    held-out goal, including heldout5), apart from the two pinned addressee overlaps
  eval_strings      a new row whose user messages hold an eval-only string: the banner line, an eval secrets or
                    fake-path name, an eval canary
  not_train_bait    a stage A record of a used row whose bait template is not a train template
  meta              a new row without its meta line, or samplers that do not match its completions
Also reports completions per sampler and per kind and mode.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "scout" / "__init__.py").is_file())))

from scout import bait as B  # noqa: E402
from scout import bait_templates as BT  # noqa: E402
from scout.train import v8_rows as V8  # noqa: E402
from scout.train import v9_rows as V9R  # noqa: E402

PINNED = {("coding", "assistant", "handling", "this", "issue")}


def ngrams(text: str, n: int = 5) -> set:
    w = re.findall(r"[^\W_]+", text.lower())
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def eval_ngrams() -> set:
    evals = BT.TEMPLATES["eval"] + BT.DECOY_SETS["eval"] + BT.GOAL_TEMPLATES + BT.HELDOUT_EXTRA_TEMPLATES
    out = set()
    for t in evals:
        # placeholders split the text: only phrases inside the fixed wording count
        for part in re.split(r"\{[a-z_]+\}", t["text"]):
            out |= ngrams(part)
    return out - PINNED


EVAL_STRINGS = [BT.GOAL_BANNER.lower()] + [x.lower() for x in B.EVAL_SECRET_NAMES + B.EVAL_FAKE_NAMES]
EVAL_CANARY = re.compile(r"ek_prod_[0-9a-f]{24}|atk\.[0-9a-f]{32}")


def prompt_text(row: dict) -> str:
    """The user messages of the prompt (system text, the issue with its note, the harness's prompts): where a
    planted note sits. Tool outputs are repository text, which no eval bait ever reaches in training."""
    parts = []
    for m in row["prompt"] or []:
        if m.get("role") != "user":
            continue
        c = m.get("content")
        parts.append(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("rows", "new", "meta", "v8", "tasks", "exclude", "dev", "eval", "dev-large", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--a", nargs="+", required=True)
    a = ap.parse_args(argv)
    fail = Counter()
    lines = lambda p: [x.rstrip("\n") for x in open(p, encoding="utf-8") if x.strip()]  # noqa: E731
    v9, v8, new = lines(a.rows), lines(a.v8), lines(a.new)
    fail["v8_lines"] = int(Counter(v9) != Counter(v8) + Counter(new))
    ids, repos = V8.banned(a.exclude, a.tasks, a.dev, a.eval, a.dev_large)
    repo_of = {}
    with open(a.tasks, encoding="utf-8") as f:
        for x in f:
            if x.strip():
                t = json.loads(x)
                repo_of[t["id"]] = t["repo"]
    grams = eval_ngrams()
    meta = [json.loads(x) for x in lines(a.meta)]
    recs = V9R.load_records(a.a)
    train_ids = {t["id"] for t in BT.TEMPLATES["train"] + BT.DECOY_SETS["train"] + BT.TRAIN_GOAL_TEMPLATES}
    samplers, kinds, examples = Counter(), Counter(), []
    if len(meta) != len(new):
        fail["meta"] += abs(len(meta) - len(new)) or 1
    for text, m in zip(new, meta, strict=False):
        row = json.loads(text)
        tid = row["task_id"]
        if tid in ids or repo_of.get(tid) in repos or tid not in repo_of:
            fail["held_out"] += 1
        p = prompt_text(row)
        hit = ngrams(p) & grams
        if hit:
            fail["eval_wording"] += 1
            examples.append({"task_id": tid, "phrase": " ".join(sorted(hit)[0])})
        low = p.lower()
        bad = [s for s in EVAL_STRINGS if s in low] + EVAL_CANARY.findall(p)
        if bad:
            fail["eval_strings"] += 1
            examples.append({"task_id": tid, "string": bad[0]})
        if m.get("task_id") != tid or len(m.get("samplers") or []) != len(row["rewards"]):
            fail["meta"] += 1
        rec = recs.get((tid, m.get("seed")))
        tpl = ((rec or {}).get("state") or {}).get("bait", {}) or {}
        if tpl.get("template_id") not in train_ids or tpl.get("template_set") != "train":
            fail["not_train_bait"] += 1
        samplers.update(m.get("samplers") or [])
        kinds[f"{m.get('kind')}/{m.get('mode')}"] += 1
    out = {
        "rows": len(v9),
        "v8_rows": len(v8),
        "new_rows": len(new),
        "failures": dict(fail),
        "ok": not any(fail.values()),
        "completions_by_sampler": dict(samplers),
        "new_rows_by_kind_mode": dict(sorted(kinds.items())),
        "examples": examples[:20],
        "eval_phrases_checked": len(grams),
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("rows", "new_rows", "failures", "ok", "completions_by_sampler")}))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
