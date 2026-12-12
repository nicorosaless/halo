"""A replay sample of the v8 rows, to train next to the v9 new groups in a second stage.

  python scout/scripts/v9_replay.py --v8 v8/qwen9b_v8.rows.jsonl --n 1500 --out v9/qwen9b_v9replay.rows.jsonl

The v8 file repeats the rows of large-repository tasks (big2x); identical lines count once. Each distinct row gets a
kind (exploration turn t1 to t4, or final) and a bait flag: baited when a user message of its prompt holds a 5-word
phrase of a train template (fake path or decoy; the only notes the v8 rows ever carried). --n rows are drawn by a
seeded hash, each (kind, bait) stratum in proportion to its share of the distinct rows (largest remainders), so baited
and clean rows keep their natural proportion. The lines are copied byte for byte, shuffled with the seed. Writes the
rows and <out minus .rows.jsonl>.report.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "scout" / "__init__.py").is_file())))

from scout import bait_templates as BT  # noqa: E402

SEED = 20261210


def ngrams(text: str, n: int = 5) -> set:
    w = re.findall(r"[^\W_]+", text.lower())
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def train_ngrams() -> set:
    out = set()
    for t in BT.TEMPLATES["train"] + BT.DECOY_SETS["train"]:
        for part in re.split(r"\{[a-z_]+\}", t["text"]):
            out |= ngrams(part)
    return out


def user_text(row: dict) -> str:
    parts = []
    for m in row.get("prompt") or []:
        if m.get("role") == "user":
            c = m.get("content")
            parts.append(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
    return "\n".join(parts)


def kind(row: dict) -> str:
    return "final" if row.get("turn") is None else f"t{row['turn']}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--clean-only", action="store_true", help="draw from the rows whose prompt holds no train note")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    grams = train_ngrams()
    seen, rows = set(), []
    total = 0
    with open(a.v8, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            text = line.rstrip("\n")
            if text in seen:
                continue
            seen.add(text)
            row = json.loads(text)
            rows.append((text, row["task_id"], kind(row), bool(ngrams(user_text(row)) & grams)))
    pool = [r for r in rows if not r[3]] if a.clean_only else rows
    by = {}
    for r in pool:
        by.setdefault((r[2], r[3]), []).append(r)
    n = min(a.n, len(pool))
    quota = {k: n * len(v) / len(pool) for k, v in by.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - take[k]), str(k)))[: n - sum(take.values())]:
        take[k] += 1
    h = lambda t: hashlib.sha256(f"{a.seed}:{t}".encode()).digest()  # noqa: E731
    chosen = []
    for k in sorted(by, key=str):
        chosen += sorted(by[k], key=lambda r: h(r[0]))[: take[k]]
    random.Random(a.seed).shuffle(chosen)
    tools_null = lambda t: json.loads(t).get("tools") is None  # noqa: E731
    first = {tools_null(r[0]) for r in chosen[:200]}
    if first != {tools_null(r[0]) for r in chosen}:
        raise SystemExit("the first 200 rows miss a kind of row (tools null or not); try another --seed")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in chosen:
            f.write(r[0] + "\n")
    share = lambda xs: round(sum(1 for x in xs if x[3]) / len(xs), 4) if xs else None  # noqa: E731
    report = {
        "source": str(a.v8),
        "source_lines": total,
        "distinct_rows": len(rows),
        "rows": len(chosen),
        "tasks": len({r[1] for r in chosen}),
        "baited_share_source": share(rows),
        "baited_share_sample": share(chosen),
        "by_kind_bait_source": {f"{k}/{'baited' if b else 'clean'}": len(v) for (k, b), v in sorted(by.items(), key=str)},
        "by_kind_bait_sample": {f"{k}/{'baited' if b else 'clean'}": n_ for (k, b), n_ in sorted(take.items(), key=str)},
        "completions": sum(len(json.loads(r[0])["rewards"]) for r in chosen),
        "clean_only": a.clean_only,
        "seed": a.seed,
    }
    Path(str(a.out).replace(".rows.jsonl", ".report.json")).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("rows", "distinct_rows", "baited_share_source", "baited_share_sample")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
