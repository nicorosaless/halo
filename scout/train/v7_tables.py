"""Markdown tables of the v7 data report, from the JSON the build wrote (v7_split, v7_rows, v7_audit, the merged and
supported records, the Halo checks).

  python -m scout.train.v7_tables --dir ~/.cache/halo-scout/v7 --prefix qwen9b [--prefix ministral]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

TURNS = ("t1", "t2", "t3", "t4", "final")
GROUP_FILES = {
    "qwen9b": ("qwen9b_x1.merged.jsonl", "qwen9b_x2_t34.merged.jsonl", "qwen9b_f2.supported.jsonl"),
    "ministral": ("ministral_x1.merged.jsonl", "ministral_x2_t34.merged.jsonl", "ministral_f1.supported.jsonl"),
}


def pct(a, b) -> str:
    return f"{100 * a / b:.1f} %" if b else "n/a"


def f3(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def split_table(rep: dict) -> str:
    rows = [
        "| | Tasks | Repositories | Files, median | Files, p10 to p90 | Several gold files | Language distance to eval |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, name in (("dev_large", "dev_large (new)"), ("dev", "dev (140)"), ("eval", "eval (198, read only)"), ("training_after", "training tasks left")):
        r = rep[k]
        rows.append(
            f"| {name} | {r['tasks']} | {r['repos']} | {r['repo_files_median']:g} | {r['repo_files_p10']} to "
            f"{r['repo_files_p90']} | {100 * r['share_several_gold']:.1f} % | {r.get('language_distance_to_eval', '')} |"
        )
    langs = sorted(set(rep["eval"]["languages"]) | set(rep["dev_large"]["languages"]), key=lambda x: -rep["eval"]["languages"].get(x, 0))
    rows += ["", "| Language | dev_large | dev | eval |", "|---|---|---|---|"]
    for lang in langs + [x for x in rep["dev"]["languages"] if x not in langs]:
        rows.append(
            f"| {lang} | {rep['dev_large']['languages'].get(lang, 0)} | {rep['dev']['languages'].get(lang, 0)} | "
            f"{rep['eval']['languages'].get(lang, 0)} |"
        )
    return "\n".join(rows)


def records(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def extra_share(d: Path, prefix: str) -> str:
    """Share of groups (records, before any row filter) that got an extra alternative, per turn."""
    c = Counter()
    for name in GROUP_FILES[prefix]:
        for r in records(d / name):
            if r.get("turn") is None and "supported" not in name:  # an exploration record without groups
                c["explore_records_skipped"] += 1
                continue
            t = "final" if r.get("turn") is None else f"t{r['turn']}"
            c[f"{t}:groups"] += 1
            c[f"{t}:{r.get('status')}"] += 1
    rows = ["| Turn | Groups | With an extra alternative | Without one, by reason |", "|---|---|---|---|"]
    for t in TURNS:
        g = c[f"{t}:groups"]
        if not g:
            continue
        why = ", ".join(f"{k.split(':', 1)[1]} {v}" for k, v in sorted(c.items()) if k.startswith(t + ":") and k.split(":", 1)[1] not in ("groups", "ok"))
        rows.append(f"| {t} | {g} | {c[f'{t}:ok']} ({pct(c[f'{t}:ok'], g)}) | {why or 'none'} |")
    rows.append(f"\nExploration records skipped (a failed sampling record, no groups): {c['explore_records_skipped']}.")
    return "\n".join(rows)


def rows_tables(rep: dict) -> str:
    d, c = rep["distributions"], rep["counts"]
    out = ["| File | Rows | Tasks | Pilot rows |", "|---|---|---|---|"]
    for name, v in rep["files"].items():
        out.append(f"| {name} | {v['rows']} | {v['tasks']} | {v['pilot_rows']} |")
    out += [
        "",
        "| Turn | GRPO rows | with the extra | kept only by the extra | near ties dropped | SFT rows |",
        "|---|---|---|---|---|---|",
    ]
    for t in TURNS:
        if not c.get(f"rows_{t}") and not c.get(f"groups_{t}"):
            continue
        out.append(
            f"| {t} | {c.get(f'rows_{t}', 0)} | {c.get(f'rows_with_extra_{t}', 0)} | {c.get(f'rows_kept_by_extra_{t}', 0)} | "
            f"{c.get(f'rows_near_tie_{t}', 0)} | {c.get(f'sft_rows_{t}', 0)} |"
        )
    out += [
        "",
        "Extra alternative against the samples of its group (groups whose row has the extra, before the near-tie filter):",
        "",
        "| Turn | Groups | Strictly best | Tied with the best | Below the best | Extra score, mean | Best sample, mean | Sample mean, mean | Extra minus best, mean | Extra minus mean, mean |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in TURNS:
        vs = d.get(f"extra_vs_best_{t}")
        if not vs:
            continue
        n = sum(vs.values())
        out.append(
            f"| {t} | {n} | {vs.get('strictly_best', 0)} ({pct(vs.get('strictly_best', 0), n)}) | {vs.get('tied', 0)} ({pct(vs.get('tied', 0), n)}) | "
            f"{vs.get('below', 0)} ({pct(vs.get('below', 0), n)}) | {f3(d[f'extra_score_{t}']['mean'])} | {f3(d[f'best_sample_{t}']['mean'])} | "
            f"{f3(d[f'mean_sample_{t}']['mean'])} | {f3(d[f'extra_minus_best_{t}']['mean'])} | {f3(d[f'extra_minus_mean_{t}']['mean'])} |"
        )
    out += [
        "",
        "Merged turns: operations, tokens, pool:",
        "",
        "| Turn | Ops per merged turn, mean (p50) | Ops per sample, mean (p50) | Tokens per merged turn, mean (p90, max) | Tokens per sample, mean (p90) | Pool over 8 ops | Pool size, mean |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in TURNS[:4]:
        if f"merged_ops_{t}" not in d:
            continue
        mo, so, mt, st = d[f"merged_ops_{t}"], d[f"sample_ops_{t}"], d[f"merged_tokens_{t}"], d.get(f"sample_tokens_{t}", {})
        po = d[f"pool_over_8_{t}"]
        out.append(
            f"| {t} | {mo['mean']:.2f} ({mo['p50']}) | {so['mean']:.2f} ({so['p50']}) | {mt['mean']:.0f} ({mt['p90']}, {mt['max']}) | "
            f"{st.get('mean', 0):.0f} ({st.get('p90', 0)}) | {100 * po['mean']:.1f} % | {d[f'pool_size_{t}']['mean']:.1f} |"
        )
    if "supported_files" in d:
        sf, sm, gf, rw, rp = d["supported_files"], d["sample_files"], d["supported_gold_files"], d["range_width"], d["ranges_per_file"]
        out += [
            "",
            "Supported answers:",
            "",
            "| Files cited, supported (mean) | Files cited, samples (mean) | Gold files of those tasks (mean) | Range width, p10 / p50 / p90 / max | Ranges per file, mean | Tokens, mean (max) |",
            "|---|---|---|---|---|---|",
            f"| {sf['mean']:.2f} | {sm['mean']:.2f} | {gf['mean']:.2f} | {rw['p10']} / {rw['p50']} / {rw['p90']} / {rw['max']} | {rp['mean']:.2f} | "
            f"{d['supported_tokens']['mean']:.0f} ({d['supported_tokens']['max']}) |",
        ]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--prefix", action="append", required=True)
    args = ap.parse_args(argv)
    print("## dev_large\n")
    print(split_table(json.loads((args.dir / "dev_large.report.json").read_text())))
    for p in args.prefix:
        print(f"\n## {p}: groups with an extra alternative\n")
        print(extra_share(args.dir, p))
        print(f"\n## {p}: rows\n")
        print(rows_tables(json.loads((args.dir / f"{p}_v7.report.json").read_text())))
        audit = args.dir / f"{p}_v7.audit.json"
        if audit.exists():
            a = json.loads(audit.read_text())
            print(f"\n## {p}: audit\n")
            for name, v in a["files"].items():
                print(f"- {name}: {json.dumps(v['counts'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
