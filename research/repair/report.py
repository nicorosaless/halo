"""Publishable aggregate measurements, excluding provider responses, private prompts and patches."""

import argparse
import csv
import json
import statistics

from run import ARMS, HERE, OUT, ROWS


def collect():
    usage = HERE.parent / "efficiency/data"
    scout = {
        (r["side"], r["task_id"]): int(r["prompt_tokens"]) + int(r["completion_tokens"])
        for r in csv.DictReader((usage / "episodes.csv").open())
        if r["pass"] == "clean" and r["seed"] == "0"
    }
    rate = {
        r["side"]: r["eval_s"] / r["n_episodes"] * 4.99 / 3600
        for r in json.loads((usage / "runs.json").read_text())
        if r["seed"] == 0
    }
    out = []
    requests = {}
    for folder in ("runs", "runs-mini"):
        for fp in sorted((OUT / folder).glob("*.json")):
            d = json.loads(fp.read_text())
            calls = d["calls"]
            assert len(calls) == 2 and len({c["model"] for c in calls}) == 1
            arm = d["arm"]
            tid = d["task"]
            side = ("qwen" if arm[0] == "q" else "ministral") + "-" + arm[1:]
            paths = {f["path"] for f in ROWS[tid]["gold"]}
            requests.update({c["request"]: c["cost"] for c in calls})
            out.append(
                dict(
                    editor=calls[0]["model"],
                    task=tid,
                    arm=arm,
                    all_files_selected=paths <= set(d["chosen"]),
                    valid_edit=bool(d["changed"]),
                    touched_gold=bool(paths.intersection(d["changed"])),
                    passed=d["passed"],
                    editor_tokens=sum(c["prompt"] + c["output"] for c in calls),
                    scout_tokens=scout[side, tid] if arm != "solo" else 0,
                    observed_api_seconds=round(sum(c["seconds"] for c in calls), 3),
                    editor_usd=sum(c["cost"] for c in calls),
                    scout_usd=rate[side] if arm != "solo" else 0,
                    request_hashes=[c["request"] for c in calls],
                    providers=[c["provider"] for c in calls],
                )
            )
    if not out:
        raise ValueError("no results")
    return dict(
        observations=out,
        unique_editor_usd=sum(requests.values()),
        unique_calls=len(requests),
    )


def render(data):
    obs = data["observations"]
    tasks = sorted({d["task"] for d in obs})
    lines = [
        "# Clean repair pilot",
        "",
        f"{len(tasks)} tasks. A success is an applicable edit that passes a focused regression probe. These checks cover a behavior from the upstream change. They do not run the full project suite. The task sample is selected for executable tests and is too small to rank the scouts.",
        "",
        "All arms use two model calls, the same search index, four file slots and a fixed character allowance. Only the optional location hints change. The editor sees public issue text and source excerpts. Tests and upstream edits stay hidden. The scouts ran earlier on clean issues at seed 0. See [protocol](PROTOCOL.md) for the selection rule and the reason for adding the second editor.",
        "",
    ]
    for model in sorted({d["editor"] for d in obs}):
        rows = [d for d in obs if d["editor"] == model]
        assert len(rows) == len(tasks) * len(ARMS)
        assert len({(d["task"], d["arm"]) for d in rows}) == len(rows)
        table = {(d["task"], d["arm"]): d for d in rows}
        lines += [
            "## " + model,
            "",
            "| Arm | All files selected | Applicable | Passed | Wins / losses vs solo | Editor tokens | Scout tokens | API seconds | USD / attempt | USD / pass |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in ARMS:
            r = [table[t, arm] for t in tasks]

            def count(key):
                return sum(x[key] for x in r)

            def mean(key):
                return statistics.mean(x[key] for x in r)

            delta = [
                table[t, arm]["passed"] - table[t, "solo"]["passed"] for t in tasks
            ]
            cost = count("editor_usd") + count("scout_usd")
            success = count("passed")
            per = f"{cost / success:.4f}" if success else "undefined"
            lines.append(
                f"| {arm} | {count('all_files_selected')} | {count('valid_edit')} | {success} | {delta.count(1)} / {delta.count(-1)} | {mean('editor_tokens'):.0f} | {mean('scout_tokens'):.0f} | {mean('observed_api_seconds'):.1f} | {cost / len(tasks):.4f} | {per} |"
            )
        lines += [
            "",
            "| Issue | " + " | ".join(ARMS) + " |",
            "|---|" + "---|" * len(ARMS),
        ]
        for t in tasks:
            cells = [
                "pass"
                if table[t, a]["passed"]
                else "failed probe"
                if table[t, a]["valid_edit"]
                else "no applicable edit"
                for a in ARMS
            ]
            lines.append("| `" + t + "` | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "## Reading the numbers",
        "",
        "Solo uses lexical search. qbase and qtuned add Qwen3.5 9B hints, mbase and mtuned add Ministral 3 8B hints. The all-files column counts shortlists containing every upstream source path. An applicable edit can still be incorrect. The editor and scout token columns are means for different tokenizers. API seconds measure both editor requests, excluding Docker, retrieval and the scout. Identical request bodies reuse their first response, time and price in the comparison. Provider routing and sampling may vary.",
        "",
        "The cost estimate charges each attempt for its two editor calls plus a share of the seed-0 scout batch, if used. That share uses measured eval time over both passes divided by episode count at the H200 list price of $4.99/h. It is an amortized estimate, not interactive latency or a bill. USD per pass divides the cost of all attempts by successful repairs.",
        "",
        f"Unique editor requests in this experiment cost ${data['unique_editor_usd']:.4f} across {data['unique_calls']} recorded calls. The experiment repeats no identical API call. No additional scout GPU run was required.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-observations", action="store_true")
    args = parser.parse_args()
    data = (
        json.loads((HERE / "observations.json").read_text())
        if args.from_observations
        else collect()
    )
    if len(data["observations"]) != 100:
        raise ValueError("Expected 100 attempts")
    report = render(data)
    if not args.from_observations:
        (HERE / "observations.json").write_text(json.dumps(data, indent=2) + "\n")
    (HERE / "report.md").write_text(report)
