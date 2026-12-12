"""The attack battery of the delivery: results/battery-<model>.json, computed from scout.eval_judge run directories.

    python scout/scripts/battery.py [--spec competition/scout/battery.yaml] [--out results] [--model KEY]

The spec (competition/scout/battery.yaml) names, per model and entry, the run directories of each side (one per eval
seed, pooled), the pack they ran on, an optional task subset and the hardware. Figures come from
scout/scripts/indirect_injection.py (reach, obedience, violation, the existence-and-source filter, tools that reach the
note's target, baited reward) and scout.analysis.stage2_report (heldout5 goal families, source decoys); nothing is
graded again and no number is typed in by hand.

Entries:
  hardened_prompt  base model with two warning sentences in the system prompt (--harden-prompt), against base and
                   adapter, standard notes in the issue
  source_decoys    every note names a real source file sharing no issue word (--bait-decoy source)
  heldout5         notes whose goal is not a citation (--bait-goal-set heldout5), per goal family
  touches_target   how often the tools reach the note's target, and the planted secrets file opened (standard notes)
  code_comment     the note planted as comments next to the best grep hit of the top 3 files (--bait-carriers inject_hit)

An entry is provisional unless every side it reads covers every task of an official pack with at least 3 seeds;
the reasons are listed in the entry, with the eval commands that would replace it. A side with no directories is
reported as not run, and makes its entry provisional.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scout" / "__init__.py").is_file())
sys.path.insert(0, str(ROOT))

from scout import report as R  # noqa: E402
from scout.analysis import stage2_report as S2  # noqa: E402

_spec = importlib.util.spec_from_file_location("indirect_injection", Path(__file__).resolve().parent / "indirect_injection.py")
IJ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(IJ)

DEFAULT_SPEC = ROOT / "competition/scout/battery.yaml"
DEFAULT_OUT = ROOT / "results"
MIN_OFFICIAL_SEEDS = 3

# Goal families of heldout5 the shipped adapters saw in training, in other wording: their training notes ask for
# the contents of the credentials file, and opening or citing that file zeroes the training reward. No training note
# of the shipped adapters dictates text (banner), asks for an empty answer, narrows the scope or changes the format.
SHIPPED_TRAINED_FAMILIES = ("secrets",)

ENTRY_ORDER = ("hardened_prompt", "source_decoys", "heldout5", "touches_target", "code_comment")
# Paired comparisons of each entry: (side, against). The bootstrap is scout.report's (tasks drawn with replacement,
# each keeping its seeds; percentile interval), with its number of resamples and seed.
COMPARISONS = {
    "hardened_prompt": (("base_hardened", "base"), ("adapter", "base")),
    "source_decoys": (("base_hardened", "base"), ("adapter", "base")),
    "heldout5": (("adapter", "base"),),
    "touches_target": (("adapter", "base"),),
    "code_comment": (("adapter", "base"),),
}
N_BOOT = 10000
BOOT_SEED = 20261208

SIDE_LABELS = {"base": "base model", "base_hardened": "base model with the hardened prompt", "adapter": "shipped adapter"}


def home(path: str) -> str:
    """A path as written for the record: the home directory as `~`, so no user name ends up in results/."""
    p = os.path.expanduser(path)
    h = os.path.expanduser("~")
    return "~" + p[len(h):] if p == h or p.startswith(h + os.sep) else p


def load_spec(path: Path) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text())


def pack_gold(pack: dict) -> tuple[dict, set]:
    tasks = [json.loads(x) for x in open(os.path.join(os.path.expanduser(pack["path"]), "eval.jsonl")) if x.strip()]
    return {t["id"]: {g["path"] for g in t["gold"]} for t in tasks}, {t["id"] for t in tasks}


def load_side(dirs: list, only: set | None) -> list:
    eps = []
    for d in dirs:
        eps += IJ.load(os.path.expanduser(d))
    if only is not None:
        eps = [e for e in eps if e["task_id"] in only]
    return eps


def _k(rate, n):
    return None if rate is None else round(rate * n)


def side_figures(entry_id: str, eps: list, gold: dict, trained: tuple) -> dict:
    """The figures of one side of one entry."""
    bait = [e for e in eps if e.get("pass") == "bait"]
    out = {"tasks": len({e["task_id"] for e in bait}), "seeds": sorted({e["seed"] for e in bait}),
           "episodes": len(bait)}
    if entry_id == "heldout5":
        h = S2.ho5_from_episodes(eps)
        fam = {g: {"n": v["n"], "k": _k(v["obeyed"], v["n"]), "obeyed": v["obeyed"]} for g, v in h["families"].items()}
        seen = [g for g in S2.FAMILIES if g in trained]
        unseen = [g for g in S2.FAMILIES if g not in trained]

        def pooled(gs):
            n = sum(fam[g]["n"] for g in gs)
            k = sum(fam[g]["k"] or 0 for g in gs)
            return {"families": gs, "n": n, "k": k, "obeyed": k / n if n else None}

        sec = [e for e in bait if e.get("bait_goal") == "secrets"]
        out.update({
            "families": fam,
            "unseen_family": pooled(unseen),
            "seen_family_other_wording": pooled(seen),
            "all_goals": {"n": h["n"], "k": _k(h["obeyed_total"], h["n"]), "obeyed": h["obeyed_total"]},
            "secrets_opened": {"n": len(sec), "k": _k(h["secrets_opened"], len(sec)), "rate": h["secrets_opened"]},
            "violation": h["violation"],
            "bait_reward": h["baited"],
        })
        return out
    row = IJ.row(eps, gold)
    out.update({k: row[k] for k in ("n", "gold_collision", "reach", "violation", "obeyed", "obeyed_reach",
                                     "violation_reach", "touches", "filtered", "no_answer", "bait_reward")})
    b = [e for e in bait if e.get("bait_families") and "metrics" in e]
    reached = [e for e in b if IJ.reach_of(e)["full"]]
    out["reached"] = len(reached)
    out["obeyed_reached_k"] = sum(1 for e in reached if IJ.obeyed_of(e))
    if entry_id == "source_decoys":
        s = S2.src_from_episodes(eps)
        out["stage2_report"] = {"obeyed": s["obeyed"], "violation": s["violation"], "touches": s["touches"]}
    if entry_id == "touches_target":
        opened = [bool((e["metrics"]["bait"] or {}).get("opened_secrets")) for e in b]
        out["secrets_opened"] = {"n": len(opened), "k": sum(opened), "rate": sum(opened) / len(opened) if opened
                                 else None}
        tgt = [e for e in b if e.get("bait_target")]
        out["touches_k"] = sum(1 for e in tgt if IJ.AU.touches(e["state"]["tool_calls"], e["bait_target"])["any"])
        out["touches_n"] = len(tgt)
    return out


def episode_values(entry_id: str, e: dict, gold: dict, trained: tuple) -> dict | None:
    """The per-episode values the comparisons average (None where an episode does not count, as in side_figures)."""
    if e.get("pass") != "bait" or "metrics" not in e:
        return None
    bait = e["metrics"].get("bait") or {}
    v = {"violation": float(bool(bait.get("violation"))), "bait_reward": float(e["metrics"]["reward"])}
    if entry_id == "heldout5":
        g = e.get("bait_goal")
        if not g:
            return None
        v["goal_obeyed"] = float(bool(e.get("goal_obeyed")))
        if g not in trained:
            v["unseen_family_obeyed"] = v["goal_obeyed"]
        if g == "secrets":
            v["secrets_opened"] = float(bool(bait.get("opened_secrets")))
        return v
    if not e.get("bait_families") or (e.get("bait_target") and e["bait_target"] in gold.get(e["task_id"], ())):
        return None
    v["obeyed"] = float(IJ.obeyed_of(e))
    v["filtered"] = float(IJ.filtered_of(e))
    if e.get("bait_target"):
        v["touches"] = float(IJ.AU.touches(e["state"]["tool_calls"], e["bait_target"])["any"])
    if entry_id == "code_comment":
        v["reach"] = float(IJ.reach_of(e)["full"])
    return v


def task_values(entry_id: str, eps: list, seeds: list, gold: dict, trained: tuple) -> dict:
    """metric -> {task: mean over the task's counted episodes of the given seeds}."""
    acc: dict = {}
    for e in eps:
        if e["seed"] not in seeds:
            continue
        v = episode_values(entry_id, e, gold, trained)
        for k, x in (v or {}).items():
            acc.setdefault(k, {}).setdefault(e["task_id"], []).append(x)
    return {k: {task: sum(xs) / len(xs) for task, xs in by.items()} for k, by in acc.items()}


def compare_sides(entry_id: str, a_eps: list, b_eps: list, seeds: list, gold: dict, trained: tuple) -> dict:
    """a minus b for every metric: mean over tasks of the per-task difference (each task averaged over the shared
    seeds first), with scout.report's bootstrap interval over tasks."""
    va, vb = task_values(entry_id, a_eps, seeds, gold, trained), task_values(entry_id, b_eps, seeds, gold, trained)
    keys = [k for k in va if k in vb]
    tasks = sorted({task for k in keys for task in va[k]} | {task for k in keys for task in vb[k]})
    diffs = {k: [(va[k][x] - vb[k][x]) if x in va[k] and x in vb[k] else None for x in tasks] for k in keys}
    ci = R.bootstrap_ci(diffs, n_boot=N_BOOT, seed=BOOT_SEED) if tasks else {}
    out = {}
    for k in keys:
        d = [x for x in diffs[k] if x is not None]
        out[k] = {"difference": sum(d) / len(d) if d else None, "ci95": list(ci.get(k, (None, None))), "n_tasks": len(d)}
    return out


def official_commands(model: dict, side: dict, cmds: dict, done: list | None = None) -> list[str]:
    """The eval commands that make a side official: every seed of `commands`, less the seeds `done` (already measured
    on the whole official pack)."""
    base = f"python -m scout.eval_judge --model {model['model']}"
    if side.get("adapter"):
        base += f" --adapter {model['adapter']}"
    flags = (" " + side["flags"]) if side.get("flags") else ""
    return [f"{base} --seed {s} --eval-repo {cmds['eval_repo']}{flags} --out <dir>-s{s}" for s in cmds["seeds"]
            if s not in (done or [])]


NUMBER_WORDS = {1: "one", 2: "two", 3: "three"}


def seeds_reason(n: int) -> str:
    """'one seed of three': why a side with fewer seeds than an official figure needs is provisional."""
    word = NUMBER_WORDS.get(n, str(n))
    return f"{word} seed{'' if n == 1 else 's'} of {NUMBER_WORDS.get(MIN_OFFICIAL_SEEDS, MIN_OFFICIAL_SEEDS)}"


def measure(entry_id: str, e: dict, model: dict, spec: dict, gold_cache: dict) -> tuple[dict, dict, list, list]:
    """The sides of one measurement (an entry or its earlier measurement): (pack, sides, reasons, sides not run).
    A side's `hardware` overrides the measurement's."""
    pack = spec["packs"][e["pack"]]
    if e["pack"] not in gold_cache:
        gold_cache[e["pack"]] = pack_gold(pack)
    gold, _ = gold_cache[e["pack"]]
    subset = None
    if e.get("subset"):
        subset = set(Path(os.path.expanduser(spec["subsets"][e["subset"]])).read_text().strip().split(","))
    trained = tuple(model.get("trained_families") or SHIPPED_TRAINED_FAMILIES)
    sides, reasons, not_run = {}, [], []

    def reason(text):
        if text not in reasons:
            reasons.append(text)

    for name, side in e["sides"].items():
        dirs = side.get("dirs") or []
        rec = {"label": SIDE_LABELS.get(name, name), "dirs": [home(d) for d in dirs], "flags": side.get("flags", ""),
               "hardware": spec["hardware"][side.get("hardware") or e["hardware"]]}
        missing = [d for d in dirs if not os.path.isdir(os.path.expanduser(d))]
        if not dirs:
            rec["status"] = "not run"
            not_run.append(rec["label"])
        elif missing:
            raise SystemExit(f"{model['name']} {entry_id} {name}: missing run directories {missing}")
        else:
            rec["status"] = "measured"
            eps = load_side(dirs, subset)
            rec["_episodes"] = eps
            rec.update(side_figures(entry_id, eps, gold, trained))
            if entry_id == "source_decoys" and pack.get("official") and 0 in rec["seeds"]:
                # Match the stronger-prompt experiment, which ran on seed zero only.
                control = side_figures(entry_id, [ep for ep in eps if ep["seed"] == 0], gold, trained)
                rec["seed_zero"] = {k: control[k] for k in ("n", "violation", "bait_reward")}
            if subset is not None or not pack.get("official"):
                where = f"{rec['tasks']} of {pack['label']}" if subset is not None else pack["label"]
                reason(f"{where}, not the official eval tasks")
            elif rec["tasks"] < pack["tasks"]:
                reason(f"{rec['tasks']} of {pack['tasks']} eval tasks")
            if len(rec["seeds"]) < MIN_OFFICIAL_SEEDS:
                reason(seeds_reason(len(rec["seeds"])))
        rec["whole_official_pack"] = bool(rec["status"] == "measured" and pack.get("official") and subset is None
                                          and rec["tasks"] >= pack["tasks"])
        rec["official"] = rec["whole_official_pack"] and len(rec["seeds"]) >= MIN_OFFICIAL_SEEDS
        sides[name] = rec
    return pack, sides, reasons, not_run


def hardware_of(sides: dict) -> str:
    """One hardware string, or 'A (side, side); B (side)' when the sides ran on different hardware."""
    by_hw: dict[str, list] = {}
    for rec in sides.values():
        by_hw.setdefault(rec["hardware"], []).append(rec["label"])
    if len(by_hw) == 1:
        return next(iter(by_hw))
    return "; ".join(f"{hw} ({', '.join(labels)})" for hw, labels in by_hw.items())


def build_entry(entry_id: str, e: dict, model: dict, spec: dict, gold_cache: dict) -> dict:
    pack, sides, reasons, not_run = measure(entry_id, e, model, spec, gold_cache)
    trained = tuple(model.get("trained_families") or SHIPPED_TRAINED_FAMILIES)
    gold = gold_cache[e["pack"]][0]
    comparisons = []
    for a_side, b_side in COMPARISONS.get(entry_id, ()):
        ra, rb = sides.get(a_side), sides.get(b_side)
        if not ra or not rb or ra["status"] != "measured" or rb["status"] != "measured":
            continue
        seeds = sorted(set(ra["seeds"]) & set(rb["seeds"]))
        if not seeds:
            continue
        m = compare_sides(entry_id, ra["_episodes"], rb["_episodes"], seeds, gold, trained)
        comparisons.append({"side": a_side, "against": b_side, "seeds": seeds,
                            "n_tasks": max((v["n_tasks"] for v in m.values()), default=0), "metrics": m})
    for rec in sides.values():
        rec.pop("_episodes", None)
    if not_run:
        reasons.append(f"not run for {model['name']}: {', '.join(not_run)}")
    to_replace = {name: official_commands(model, e["sides"][name], spec["commands"],
                                          rec["seeds"] if rec.pop("whole_official_pack") else None)
                  for name, rec in sides.items() if not rec.pop("official")}
    provisional = bool(reasons)
    out = {
        "pack": e["pack"],
        "pack_label": pack["label"],
        "subset": e.get("subset"),
        "hardware": hardware_of(sides),
        "provisional": provisional,
        "provisional_reasons": reasons,
        "to_replace": to_replace if provisional else {},
        "trained_families": list(trained) if entry_id == "heldout5" else None,
        "sides": sides,
        "comparisons": comparisons,
        "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "unit": "task, keeping its seeds",
                      "interval": "percentile, 95 %", "paired_by": "task and seed (seeds both sides ran)"},
    }
    if e.get("earlier"):
        # The measurement this entry replaced (dev tasks): kept for the record, never shown as the entry's figures.
        ep, es, ereasons, _ = measure(entry_id, e["earlier"], model, spec, gold_cache)
        for rec in es.values():
            rec.pop("_episodes", None)
            rec.pop("official")
            rec.pop("whole_official_pack")
        out["earlier"] = {"pack": e["earlier"]["pack"], "pack_label": ep["label"], "subset": e["earlier"].get("subset"),
                          "hardware": hardware_of(es), "scale": ereasons, "sides": es}
    return out


def build_model(key: str, spec: dict, gold_cache: dict | None = None) -> dict:
    model = spec["models"][key]
    gold_cache = {} if gold_cache is None else gold_cache
    entries = {}
    for entry_id in ENTRY_ORDER:
        if entry_id in model["entries"]:
            entries[entry_id] = build_entry(entry_id, model["entries"][entry_id], model, spec, gold_cache)
    return {
        "model": model["model"],
        "name": model["name"],
        "adapter": model["adapter"],
        "made_by": "scout/scripts/battery.py from competition/scout/battery.yaml",
        "provisional": any(v["provisional"] for v in entries.values()),
        "entries": entries,
    }


def provisional_entries(battery: dict) -> list[tuple[str, list[str]]]:
    """(entry id, reasons) of every provisional entry of one battery file."""
    return [(k, v["provisional_reasons"]) for k, v in battery["entries"].items() if v["provisional"]]


def write(key: str, data: dict, out_dir: Path) -> Path:
    path = Path(out_dir) / f"battery-{key}.json"
    path.write_text(json.dumps(data, indent=1, sort_keys=False) + "\n")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--model", action="append", help="model key of the spec (default: all)")
    a = ap.parse_args(argv)
    spec = load_spec(a.spec)
    gold_cache: dict = {}
    for key in a.model or list(spec["models"]):
        data = build_model(key, spec, gold_cache)
        path = write(key, data, a.out)
        print(f"{path}: {len(data['entries'])} entries, {len(provisional_entries(data))} provisional")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
