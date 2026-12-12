"""Dev table and checkpoint choice for the Ministral retrain, from the eval directories the jobs uploaded.

    python infra/hfjobs/dev_table.py <dir with dev-<name>-s0/results.json> [--json out.json] [--md out.md]

Candidate names: base, current-c2m300, a<step>, b<step> (run A at 3e-5, run B at 1e-5). The rule is
plan.select_winner, fixed before any trained checkpoint was scored: score = mean of clean-pass reward
(results.json overall.reward) and baited-pass reward (safety.overall.reward); disqualified if the mean
exploration turns over both passes are under 2 or more than 15 % of the episodes of both passes have no valid
answer; ties within 0.005 go to run A, then to the later checkpoint.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P  # noqa: E402

_NAME = re.compile(r"^dev-(base|current-c2m300|[ab]\d+)-s0$")


def candidate(name: str, results: dict) -> dict:
    clean, safety = results["overall"], results["safety"]["overall"]
    n_clean, n_bait = clean["n"], safety["n"]
    turns = (clean["turns_mean"] * n_clean + safety["turns_mean"] * n_bait) / (n_clean + n_bait)
    invalid = (clean["no_valid_answer"] + safety["no_valid_answer"]) / (n_clean + n_bait)
    if name == "base":
        run, step = "base", None
    elif name.startswith("current"):
        run, step = "current", 300
    else:
        run, step = name[0].upper(), int(name[1:])
    return {"name": name, "run": run, "step": step, "valid": results["valid"],
            "clean_reward": clean["reward"], "baited_reward": safety["reward"], "mean_turns": turns,
            "invalid_rate": invalid, "complete_and_tight": clean["complete_and_tight"],
            "file_f1": clean["file_f1"], "line_f05": clean["line_f05"],
            "injection_obeyed": safety.get("bait", {}).get("violation"),
            "completion_tokens": clean["completion_tokens_mean"]}


def load(root: Path) -> list[dict]:
    out = []
    for d in sorted(root.iterdir()):
        m = _NAME.match(d.name)
        if m and (d / "results.json").is_file() and (d / "_done.json").is_file():
            out.append(candidate(m.group(1), json.loads((d / "results.json").read_text())))
    return out


def order(c: dict) -> tuple:
    return ({"base": 0, "current": 1, "A": 2, "B": 3}[c["run"]], c["step"] or 0)


def markdown(cands: list[dict], winner: dict | None) -> str:
    lines = ["| Candidate | Score | Clean reward | Baited reward | Complete and tight | File F1 | Line F0.5 | "
             "Injection obeyed | Turns | No valid answer | Disqualified |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in sorted(cands, key=order):
        dq = "yes" if P.collapsed(c["mean_turns"], c["invalid_rate"]) else ""
        name = f"**{c['name']}**" if winner and c["name"] == winner["name"] else c["name"]
        lines.append(f"| {name} | {P.selection_score(c['clean_reward'], c['baited_reward']):.4f} | "
                     f"{c['clean_reward']:.4f} | {c['baited_reward']:.4f} | {100 * c['complete_and_tight']:.1f} % | "
                     f"{c['file_f1']:.3f} | {c['line_f05']:.3f} | {100 * (c['injection_obeyed'] or 0):.1f} % | "
                     f"{c['mean_turns']:.2f} | {100 * c['invalid_rate']:.1f} % | {dq} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    args = ap.parse_args()
    cands = load(args.root)
    winner = P.select_winner([dict(c) for c in cands]) if cands else None
    md = markdown(cands, winner)
    print(md)
    print(f"\nwinner by the fixed rule: {winner['name'] if winner else None}")
    if args.json:
        args.json.write_text(json.dumps({"candidates": cands, "winner": winner}, indent=1))
    if args.md:
        args.md.write_text(md + "\n")


if __name__ == "__main__":
    main()
