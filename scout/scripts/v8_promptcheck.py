"""Rebuild stored control final rows from the stored f2 records with v8_rows.new_final_row and compare."""
import json, sys, itertools
from scout.chat import get_adapter
from scout.train import v8_rows as V8
H = sys.argv[1]
ctl = {}
for line in open(f"{H}/v7/qwen9b_v7.control.rows.jsonl"):
    r = json.loads(line)
    if r["turn"] is None:
        ctl[r["task_id"]] = r
want = set(sorted(ctl)[:40])
ad = get_adapter("qwen")
same = diff = 0
for line in open(f"{H}/round2/qwen9b_f2.groups.jsonl"):
    rec = json.loads(line)
    if rec["task_id"] not in want:
        continue
    row, why = V8.new_final_row(rec, [f["reward"] for f in rec["finals"]], ad, 3)
    c = ctl[rec["task_id"]]
    ok = row is not None and row["prompt"] == c["prompt"] and row["tools"] == c["tools"] and row["completions"] == c["completions"] and row["rewards"] == c["rewards"]
    same += ok; diff += not ok
    if not ok:
        print("differs", rec["task_id"], why, row and row["prompt"] == c["prompt"], row and len(row["completions"]), len(c["completions"]))
print(json.dumps({"rebuilt_identical": same, "differs": diff}))
