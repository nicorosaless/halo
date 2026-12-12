"""Render all prespecified budgets without selecting by effect size."""

import json
from pathlib import Path

here = Path(__file__).parent


def report(data):
    lines = [
        "# Does a short handoff show the reader where the patch lands?",
        "",
        "A scout can identify the right file yet cite an unrelated section. For each of 198 clean issues we reconstructed the reader’s context from the original repository, kept the citations in order, and checked where the upstream patch changed that revision. See the [fixed protocol](PROTOCOL.md).",
        "",
        "At 200 lines, both tuned scouts more often show a relevant location in **at least one** file. The stricter question is whether every required file is represented. The intervals for that change include zero for both models. Context length is a cap, so many handoffs are shorter. A line hit is evidence about navigation only. It does not show that the recipient can fix the issue.",
        "",
        "| Scout | Cap | Reached | Base | Tuned | Change in points [95% CI] |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for model, d in data.items():
        for b in ("80", "200", "500"):
            for metric, label in [("all", "Every file"), ("any", "At least one")]:
                v = d[b][metric]
                lo, hi = v["ci95"]
                lines.append(
                    f"| {model.title()} | {b} | {label} | {v['base']:.1%} | {v['tuned']:.1%} | {100 * v['difference']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |"
                )
    lines += [
        "",
        "The unit of analysis is a task, with all three seeds kept together. Intervals use 10,000 paired task bootstrap resamples. Intervals are pointwise, with no adjustment for multiple comparisons. This was an exploratory analysis of previously evaluated tasks. The annotated pre-patch ranges approximate useful context. For example, an insertion may be represented by an adjacent line. A citation may still be useful even if the patch is elsewhere.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    (here / "report.md").write_text(
        report(json.loads((here / "coverage.json").read_text()))
    )
