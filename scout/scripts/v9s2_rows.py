"""Stage-two rows: the v9 new groups plus the v8 replay sample of one model, shuffled into one file.

  python scout/scripts/v9s2_rows.py ~/.cache/halo-scout/v9 qwen9b      # -> qwen9b_v9s2.rows.jsonl and .report.json
"""

import hashlib
import json
import random
import sys
from pathlib import Path

SEED = 20261210


def main(argv=None) -> int:
    root, prefix = (argv or sys.argv[1:])[:2]
    root = Path(root)
    lines, counts = [], {}
    for part in ("v9new", "v9replay"):
        src = root / f"{prefix}_{part}.rows.jsonl"
        got = [x for x in src.read_text().splitlines() if x.strip()]
        counts[part] = {"rows": len(got), "completions": sum(len(json.loads(x)["completions"]) for x in got),
                        "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
        lines += got
    random.Random(SEED).shuffle(lines)
    out = root / f"{prefix}_v9s2.rows.jsonl"
    out.write_text("\n".join(lines) + "\n")
    report = {"file": out.name, "seed": SEED, "parts": counts, "rows": len(lines),
              "completions": sum(c["completions"] for c in counts.values()),
              "steps_per_pass_at_32": sum(c["completions"] for c in counts.values()) / 32,
              "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    (root / f"{prefix}_v9s2.report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
