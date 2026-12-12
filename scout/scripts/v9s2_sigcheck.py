"""Recompute the run signature of stored official runs with the current code (no model is loaded)."""
import json, sys
from pathlib import Path
from scout import eval_judge as J, run_eval as RE
R = Path.home() / ".cache/halo-scout/eval-results"
cases = {"v6-qwen-c1b1518-s0": None, "v6-qwen-base-s0": None, "v6-ministral-c2m300-s0": None, "v6-ministral-base-s0": None}
for name in cases:
    res = json.loads((R / name / "results.json").read_text())
    argv = ["--model", res["model"], "--seed", "0", "--eval-dir", str(Path.home() / ".cache/halo-scout/eval_pack")]
    if res.get("adapter"):
        argv += ["--adapter", res["adapter"]]
    args = J.parse_args(argv)
    args.family = args.family or J.detect_family(args.model, args.adapter)
    sig = RE.Runner(J.runner_args(args, Path(str(Path.home() / ".cache/halo-scout/eval_pack"))), J.make_client(args), J.cfg_kwargs(args)).signature
    stored = res["run"]
    diff = {k: (stored.get(k), sig.get(k)) for k in set(stored) | set(sig) if stored.get(k) != sig.get(k)}
    print(name, "EQUAL" if not diff else diff)
    if len(sys.argv) > 1:
        print(json.dumps(J.make_client(args).backend.fingerprint()))
