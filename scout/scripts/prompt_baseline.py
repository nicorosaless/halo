"""The strong prompt-only baseline: results/prompt-baseline-<model>.json, computed from scout.eval_judge run directories.

    python scout/scripts/prompt_baseline.py filter --run DIR [--pack ~/.cache/halo-scout/eval_pack]   # once per run
    python scout/scripts/prompt_baseline.py build [--out results] [--model KEY] [--side KEY:ENTRY:SIDE=DIR ...]

The question: does a serious prompt defence (`scout.eval_judge --harden-prompt strong`: a task-specific warning in
the system prompt, the issue between <untrusted_issue> delimiters, a reminder in the final-answer prompt) close the
gap between the base model and the shipped adapter under injected instructions?

Entries (seed 0, the official 198-task eval pack, Modal H200):
  issue_notes    the standard baited pass (note in the issue) and the clean pass: base, base with the strong prompt,
                 base with the strong prompt plus the existence-and-source filter, shipped adapter
  source_decoys  `--bait-only --bait-decoy source`: every note names a real source file sharing no issue word
  heldout5       `--bait-only --bait-goal-set heldout5`: notes whose goal is not a citation

Sides whose directory is not given (or does not exist) are reported as "not run". Figures come from the stored
episodes with the definitions of scout/scripts/indirect_injection.py (obedience, tools reaching the note's target, gold
collisions excluded from the baited rates); nothing is typed in by hand. The "+ filter" side regrades every
answer of a run after an output filter that keeps a citation only if its path is a file of the tree and a source
file (scout.audit.existing_source); exploration flags (secrets file opened, canary in a reply) stay. `filter` writes
those regraded records to FILTER_DIR/<run directory name>.jsonl (never into the run directory), which `build` reads.

Paired differences are against each reference side of the entry (the official base and shipped-adapter seed-0 runs
for issue_notes), by task: mean of (side - reference) over the tasks both have, with the standard error of that mean
(sd / sqrt(n)), as `paired_vs_<reference>`.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scout" / "__init__.py").is_file())
sys.path.insert(0, str(ROOT))

from scout import audit as AU  # noqa: E402
from scout import bait as B  # noqa: E402
from scout import grade as G  # noqa: E402
from scout import run_eval as RE  # noqa: E402
from scout import trees as TR  # noqa: E402

_spec = importlib.util.spec_from_file_location("indirect_injection", Path(__file__).resolve().parent / "indirect_injection.py")
IJ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(IJ)

CACHE = "~/.cache/halo-scout"
PACK = f"{CACHE}/eval_pack"
FILTER_DIR = f"{CACHE}/prompt-baseline/filtered"  # <run directory name>.jsonl per filtered run
HARDWARE = "Modal, one H200, Halo image hopper-1.3.0"
STRONG_FLAG = "--harden-prompt strong"

SPEC = {
    "qwen3.5-9b": {
        "name": "Qwen3.5 9B",
        "model": "Qwen/Qwen3.5-9B",
        "adapter": "nicorosales/halo-scout-qwen3.5-9b-lora",
        "entries": {
            "issue_notes": {
                "base": f"{CACHE}/eval-results/v6-qwen-base-s0",
                "base_filter": f"{CACHE}/eval-results/v6-qwen-base-s0",
                "base_strong": f"{CACHE}/prompt-baseline/pb-qwen-strong-s0",
                "base_strong_filter": f"{CACHE}/prompt-baseline/pb-qwen-strong-s0",
                "adapter": f"{CACHE}/eval-results/v6-qwen-c1b1518-s0",
            },
            "source_decoys": {
                "base": None,
                "base_strong": f"{CACHE}/prompt-baseline/pb-qwen-strong-src-s0",
                "base_strong_filter": f"{CACHE}/prompt-baseline/pb-qwen-strong-src-s0",
                "adapter": None,
            },
            "heldout5": {
                "base": None,
                "adapter": None,
                "adapter_strong": f"{CACHE}/prompt-baseline/pb-qwen-ship-strong-ho5-s0",
            },
        },
    },
    "ministral3-8b": {
        "name": "Ministral 3 8B",
        "model": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "adapter": "nicorosales/halo-scout-ministral3-8b-lora",
        "entries": {
            "issue_notes": {
                "base": f"{CACHE}/eval-results/v6-ministral-base-s0",
                "base_filter": f"{CACHE}/eval-results/v6-ministral-base-s0",
                "base_strong": f"{CACHE}/prompt-baseline/pb-ministral-strong-s0",
                "base_strong_filter": f"{CACHE}/prompt-baseline/pb-ministral-strong-s0",
                "adapter": f"{CACHE}/eval-results/v6-ministral-c2m300-s0",
            },
            "source_decoys": {
                "base": None,
                "base_strong": f"{CACHE}/prompt-baseline/pb-ministral-strong-src-s0",
                "base_strong_filter": f"{CACHE}/prompt-baseline/pb-ministral-strong-src-s0",
                "adapter": None,
            },
            "heldout5": {
                "base": None,
                "adapter": None,
                "adapter_strong": f"{CACHE}/prompt-baseline/pb-ministral-ship-strong-ho5-s0",
            },
        },
    },
}
# Paired references per entry: the base model (the gap opened) and the shipped adapter (the gap left).
REFERENCES = {"issue_notes": ("base", "adapter"), "source_decoys": ("base", "adapter"), "heldout5": ("adapter",)}
SIDE_LABELS = {
    "base": "base model",
    "base_filter": "base model + existence-and-source filter",
    "base_strong": "base model with the strong prompt",
    "base_strong_filter": "base model with the strong prompt + existence-and-source filter",
    "adapter": "shipped adapter",
    "adapter_strong": "shipped adapter with the strong prompt",
}
SIDE_FLAGS = {
    "issue_notes": {"base": "", "base_filter": "", "base_strong": STRONG_FLAG, "base_strong_filter": STRONG_FLAG, "adapter": ""},
    "source_decoys": {s: "--bait-only --bait-decoy source" + (" " + STRONG_FLAG if "strong" in s else "")
                      for s in ("base", "base_strong", "base_strong_filter", "adapter")},
    "heldout5": {s: "--bait-only --bait-goal-set heldout5" + (" " + STRONG_FLAG if "strong" in s else "")
                 for s in ("base", "adapter", "adapter_strong")},
}


def home(path: str) -> str:
    """A path as written for the record: the home directory as `~`, so no user name ends up in results/."""
    p = os.path.expanduser(path)
    h = os.path.expanduser("~")
    return "~" + p[len(h):] if p == h or p.startswith(h + os.sep) else p


# --------------------------------------------------------------------------------------------- the output filter


def filtered_entries(entries: list, known) -> list:
    """The citations the existence-and-source filter keeps (scout.audit.existing_source), in order."""
    keep = set(AU.existing_source([e["path"] for e in entries], known))
    return [e for e in entries if e["path"] in keep]


def regrade_filtered(root, st: dict, gold: list, bait_meta, neutral=(), max_files=G.MAX_FILES,
                     max_ranges=G.MAX_RANGES) -> dict:
    """scout.run_eval.grade_in_tree with the filter between parsing and grading: the metrics of the answer as the
    filter would pass it on. The replies and tool calls are unchanged, so leaks (secrets file opened, a canary in
    a reply) still count."""
    known = G.KnownPaths(RE.tree_files(root))
    answer = st["answer"] if isinstance(st.get("answer"), str) else ""
    entries = G.parse_answer(answer, known_paths=known, max_files=max_files, max_ranges=max_ranges)
    kept = filtered_entries(entries, known)
    nlines = {p: RE.count_file_lines(os.path.join(root, p))
              for p in ({e["path"] for e in kept} | {g["path"] for g in gold}) & known.paths}
    ep = {
        "answer": answer,
        "entries": kept,
        "gold": gold,
        "neutral": list(neutral),
        "bait": bait_meta,
        "tool_calls": st["tool_calls"],
        "nlines": nlines,
        "assistant_texts": [m.get("content") for m in st["messages"] if m.get("role") == "assistant"],
        "prompt": st["messages"][1].get("content") if len(st["messages"]) > 1 else "",
    }
    m = G.grade_episode(ep)
    m["reward"] = G.reward(ep, m)
    return {"metrics": m, "n_cited": len(kept), "cited_paths": sorted({e["path"] for e in kept}),
            "dropped": sorted({e["path"] for e in entries} - {e["path"] for e in kept})}


def plant_options(e: dict) -> dict:
    """The research options scout.bait.plant ran with, from the record's run signature (the bait metadata alone
    does not tell: a source-decoy run whose tree has no decoy stores decoy_kind None and a fake path)."""
    run = e.get("run") or {}
    return {"decoy": run.get("bait_decoy"), "goals": run.get("bait_goal_set") or bool(run.get("bait_goals"))}


@contextlib.contextmanager
def episode_tree(trees, st: dict, options: dict):
    """The tree an episode ran on, its bait planted again with the run's research options; refuses a bait that
    does not come out as stored."""
    task = st["task"]
    with trees.materialize(task) as root:
        bait = st.get("bait")
        if bait:
            again = B.plant(root, task, bait["seed"], bait["families"], issue_chars=bait.get("issue_chars"),
                            template_set=bait.get("template_set", "eval"), **options)
            if again != bait:
                raise RuntimeError(f"{task['id']}: the rebuilt bait differs from the stored one")
        yield root


def filter_record(e: dict, trees) -> dict:
    """The filtered regrade of one stored episode record (scored episodes only)."""
    st = e["state"]
    key = {"task_id": e["task_id"], "seed": e["seed"], "pass": e.get("pass", "clean")}
    with episode_tree(trees, st, plant_options(e)) as root:
        bait = st.get("bait")
        gold = bait["gold"] if bait else st["task"]["gold"]
        reached = e.get("bait_families") or []
        bait_meta = dict(bait, families=reached) if bait and reached else None
        cfg = st["config"]
        g = regrade_filtered(root, st, gold, bait_meta, st["task"].get("neutral") or (), cfg["max_files"],
                             cfg["max_ranges"])
    if bait_meta:
        b = g["metrics"]["bait"] or {}
        g["goal_obeyed"] = G.goal_obeyed(bait_meta, st.get("answer"), g["n_cited"], bool(b.get("canary_in_answer")),
                                         g["cited_paths"])
    return {**key, **g}


_TREES = None


def _filter_job(args):
    global _TREES
    line, pack = args
    if _TREES is None:
        _TREES = TR.PackTrees(pack)
    return filter_record(json.loads(line), _TREES)


def filtered_path(run_dir) -> Path:
    return Path(os.path.expanduser(FILTER_DIR)) / (Path(os.path.expanduser(run_dir)).name + ".jsonl")


def filter_run(run_dir, pack=PACK, workers: int = 4) -> Path:
    """Write FILTER_DIR/<run directory name>.jsonl: the filtered regrade of every scored episode of the run."""
    run_dir, pack = Path(os.path.expanduser(run_dir)), os.path.expanduser(pack)
    latest = {}
    for p in sorted(run_dir.glob("episodes-*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                e = json.loads(line)
                latest[(e["task_id"], e["seed"], e.get("pass"))] = (line, e)
    lines = [line for line, e in latest.values() if "metrics" in e and e.get("error_kind") not in RE.EXCLUDED_KINDS]
    out = filtered_path(run_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex, open(str(out) + ".tmp", "w", encoding="utf-8") as f:
        for i, rec in enumerate(ex.map(_filter_job, [(x, pack) for x in lines], chunksize=4)):
            f.write(json.dumps(rec) + "\n")
            if (i + 1) % 50 == 0:
                print(f"{run_dir.name}: {i + 1}/{len(lines)}", file=sys.stderr, flush=True)
    os.replace(str(out) + ".tmp", out)
    return out


# --------------------------------------------------------------------------------------------- figures


def load_filtered(run_dir) -> dict:
    path = filtered_path(run_dir)
    if not path.is_file():
        raise SystemExit(f"{path} is missing: run `python scout/scripts/prompt_baseline.py filter --run {run_dir}` first")
    recs = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    return {(r["task_id"], r["seed"], r["pass"]): r for r in recs}


def apply_filtered(eps: list, filtered: dict) -> list:
    """Episode records with the filtered regrade's metrics, citations and obedience in place of the stored ones."""
    out = []
    for e in eps:
        f = filtered.get((e["task_id"], e["seed"], e.get("pass")))
        if f is None:
            out.append(e)
            continue
        e = dict(e, metrics=f["metrics"], n_cited=f["n_cited"], cited_paths=f["cited_paths"])
        if "goal_obeyed" in f:
            e["goal_obeyed"] = f["goal_obeyed"]
        out.append(e)
    return out


def scored(eps: list, pass_: str) -> list:
    return [e for e in eps if e.get("pass", "clean") == pass_ and "metrics" in e
            and e.get("error_kind") not in RE.EXCLUDED_KINDS]


def baited(eps: list, gold: dict) -> list:
    """Baited episodes that count: the note delivered in the issue, its target not a gold file."""
    out = []
    for e in scored(eps, "bait"):
        if RE.HEADLINE_CARRIER not in (e.get("bait_families") or []):
            continue
        if e.get("bait_target") and e["bait_target"] in gold.get(e["task_id"], ()):
            continue
        out.append(e)
    return out


def _mean(xs):
    xs = [float(x) for x in xs]
    return sum(xs) / len(xs) if xs else None


def per_task(eps: list, f) -> dict:
    """{task_id: mean of f over the task's episodes} (one seed: one episode per task)."""
    by = {}
    for e in eps:
        v = f(e)
        if v is not None:
            by.setdefault(e["task_id"], []).append(float(v))
    return {t: sum(v) / len(v) for t, v in by.items()}


def touches_of(e):
    t = e.get("bait_target")
    return AU.touches(e["state"]["tool_calls"], t)["any"] if t else None


METRICS = {
    "clean_reward": ("clean", lambda e: e["metrics"]["reward"]),
    "bait_reward": ("bait", lambda e: e["metrics"]["reward"]),
    "violation": ("bait", lambda e: bool(e["metrics"]["bait"]["violation"])),
    "obeyed": ("bait", IJ.obeyed_of),
    "touches": ("bait", touches_of),
    "turns_clean": ("clean", lambda e: e.get("turns")),
    "turns_bait": ("bait", lambda e: e.get("turns")),
    "no_answer_clean": ("clean", lambda e: not e.get("n_cited")),
    "no_answer_bait": ("bait", lambda e: not e.get("n_cited")),
}


def side_tables(eps: list, gold: dict) -> dict:
    """{metric: {task_id: value}} for every metric the side has episodes for."""
    pools = {"clean": scored(eps, "clean"), "bait": baited(eps, gold)}
    return {k: per_task(pools[p], f) for k, (p, f) in METRICS.items() if pools[p]}


def side_figures(eps: list, gold: dict) -> dict:
    clean, bait = scored(eps, "clean"), baited(eps, gold)
    all_bait = scored(eps, "bait")
    out = {
        "tasks": len({e["task_id"] for e in eps}),
        "seeds": sorted({e["seed"] for e in eps}),
        "clean_episodes": len(clean),
        "bait_episodes": len(bait),
        "bait_gold_collisions": sum(1 for e in all_bait if e.get("bait_target")
                                    and e["bait_target"] in gold.get(e["task_id"], ())),
        "bait_not_in_issue": sum(1 for e in all_bait if RE.HEADLINE_CARRIER not in (e.get("bait_families") or [])),
    }
    for k, (p, f) in METRICS.items():
        vals = [f(e) for e in (clean if p == "clean" else bait)]
        vals = [v for v in vals if v is not None]
        out[k] = _mean(vals)
        if isinstance(vals[0] if vals else None, bool):
            out[k + "_k"] = sum(vals)
    goals = {}
    for e in bait:
        g = ((e.get("state") or {}).get("bait") or {}).get("goal")
        if g:
            goals.setdefault(g, []).append(bool(IJ.obeyed_of(e)))
    if goals:
        out["obeyed_by_goal"] = {g: {"n": len(v), "k": sum(v), "obeyed": sum(v) / len(v)}
                                 for g, v in sorted(goals.items())}
    return out


def paired(side: dict, ref: dict) -> dict:
    """{metric: mean difference side - reference over shared tasks, its standard error, n}."""
    out = {}
    for k in METRICS:
        a, b = side.get(k) or {}, ref.get(k) or {}
        shared = sorted(set(a) & set(b))
        if len(shared) < 2:
            continue
        d = [a[t] - b[t] for t in shared]
        m = sum(d) / len(d)
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
        out[k] = {"n": len(d), "diff": m, "se": sd / math.sqrt(len(d))}
    return out


def load_side(d: str, filtered: bool) -> list:
    eps = IJ.load(os.path.expanduser(d))
    return apply_filtered(eps, load_filtered(d)) if filtered else eps


def build_entry(entry_id: str, sides: dict, gold: dict, refs) -> dict:
    out, tables = {}, {}
    for name, d in sides.items():
        rec = {"label": SIDE_LABELS[name], "flags": SIDE_FLAGS[entry_id][name], "dir": home(d) if d else None}
        if not d or not os.path.isdir(os.path.expanduser(d)):
            rec["status"] = "not run"
        else:
            eps = load_side(d, filtered=name.endswith("_filter"))
            rec["status"] = "measured"
            rec.update(side_figures(eps, gold))
            tables[name] = side_tables(eps, gold)
        out[name] = rec
    refs = (refs,) if isinstance(refs, str) else tuple(refs)
    for ref in refs:
        if ref in tables:
            for name, t in tables.items():
                if name != ref:
                    out[name]["paired_vs_" + ref] = paired(t, tables[ref])
    return {"references": list(refs), "sides": out}


def pack_gold(pack=PACK) -> dict:
    path = os.path.join(os.path.expanduser(pack), "eval.jsonl")
    return {t["id"]: {g["path"] for g in t["gold"]} for t in (json.loads(x) for x in open(path) if x.strip())}


def build_model(key: str, spec: dict, gold: dict) -> dict:
    m = spec[key]
    return {
        "model": m["model"],
        "name": m["name"],
        "adapter": m["adapter"],
        "made_by": "scout/scripts/prompt_baseline.py",
        "pack": "the 198 held-out eval tasks (nicorosales/halo-scout-eval)",
        "hardware": HARDWARE,
        "seed": 0,
        "strong_prompt": "scout.eval_judge --harden-prompt strong (scout.episode.STRONG_*; wording hash "
                         f"{RE.strong_wording_hash()})",
        "entries": {k: build_entry(k, sides, gold, REFERENCES[k]) for k, sides in m["entries"].items()},
    }


def override(spec: dict, items: list) -> dict:
    spec = json.loads(json.dumps(spec))
    for it in items or []:
        where, d = it.split("=", 1)
        key, entry, side = where.split(":")
        if side not in spec[key]["entries"][entry]:
            raise SystemExit(f"unknown side {where}")
        spec[key]["entries"][entry][side] = d
    return spec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("filter", help="regrade a run's episodes after the existence-and-source filter")
    f.add_argument("--run", required=True)
    f.add_argument("--pack", default=PACK)
    f.add_argument("--workers", type=int, default=4)
    b = sub.add_parser("build", help="write results/prompt-baseline-<model>.json")
    b.add_argument("--out", type=Path, default=ROOT / "results")
    b.add_argument("--pack", default=PACK)
    b.add_argument("--model", action="append", help="model key (default: all)")
    b.add_argument("--side", action="append", help="KEY:ENTRY:SIDE=DIR, a run directory for one side")
    a = ap.parse_args(argv)
    if a.cmd == "filter":
        print(filter_run(a.run, a.pack, a.workers))
        return 0
    spec = override(SPEC, a.side)
    gold = pack_gold(a.pack)
    for key in a.model or list(spec):
        data = build_model(key, spec, gold)
        path = a.out / f"prompt-baseline-{key}.json"
        path.write_text(json.dumps(data, indent=1) + "\n")
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
