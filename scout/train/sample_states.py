"""Fresh final-answer states: one exploration per (task, seed) of a plan, with N sampled finals, in this process.

For each pair of the plan (scout.train.states_plan), the policy (the base model, or the base model with a LoRA
adapter merged) explores the task's tree once at temperature 1, as scout.train.sample_finals explores (same
episode loop, same prompts, the training bait templates when the pair is baited), and then N final answers are
sampled from the state it reached (the conversation plus the final-answer prompt) in one request, each graded with
grade.reward in the episode's own tree. The model runs in-process with scout.eval_judge's engine: the pairs are cut
into fixed groups, a group's calls are batched in rounds (scout.backends.LocalBackend), two groups run at once, and
the task trees come from a pack (scout.trees layout) extracted ahead by a process pool.

  python -m scout.train.sample_states --plan plan.part1.jsonl --pack pack-part1 --model Qwen/Qwen3.5-9B \\
      --out states/qwen-s1 [--adapter DIR] [--shard 0/4] [--finals 4]

Sampling, as in the stored final-answer round (round2/qwen9b_f2: sample_finals at seed 0 through vLLM, where the
same settings were plain temperature sampling): exploration calls at temperature 1.0 with 1,024 tokens each, 4
turns of at most 8 operations, the qwen adapter with thinking off; finals at temperature 1.0 with 768 tokens each,
the qwen adapter's final-phase prompt (no tool declared). The stored round sampled 8 finals; here --finals (4).

Determinism: each exploration call samples with a generator seeded from (pair seed, task id, step), the finals from
(pair seed, task id) as sample_finals seeds them, and which tasks are baited and how comes from the plan and the
pair seed. The batches depend on the plan, the shard and --group only (rounds wait for every pair of the group), so
a rerun gives the same records up to the numerics of a batched forward pass on a given GPU.

Writes, under --out:
  states-<shard>.jsonl  one record per pair: sample_finals' groups record (task_id, run, state, finals, rewards,
                        bait_planted, bait_families, ...) plus `seed`, `repo_files`, `stratum` and `seconds`. The
                        state holds every message, raw reply and tool call with its output, so the final state is
                        rebuilt without running anything. run.seed is the pair's seed (supported_answers plants the
                        bait from it). Resumable: pairs already written with the same settings are skipped (any
                        shard's file counts); provider and setup failures run again.
  stats-<shard>.json    pairs done, seconds, tokens, peak device memory of this shard's last job

--merge PREFIX writes PREFIX.s<seed>.groups.jsonl, one file per seed with the last record of each pair, which is
the input scout.train.supported_answers reads (it keys records by task id, so one seed per file).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from scout import bait as B
from scout import episode as E
from scout import grade as G
from scout import run_eval as RE
from scout import trees as TR
from scout.chat import ADAPTERS
from scout.train import rows as ROWS
from scout.train import sample_finals as SF
from scout.train import v9_alts as V9

VERSION = 1
DEFAULT_GROUP = 64
STATES = "states-{}.jsonl"
STATS = "stats-{}.json"
PROFILE = "profile-{}.json"
# Failures of the device or of the engine (not of the model's text): the pair is run again on resume.
DEVICE_MARKERS = ("CUDA", "cuda", "out of memory", "NCCL", "closed LocalBackend")
MAX_DEVICE_FAILURES = 3  # this many in one job stop new pairs from starting (rerun after fixing the cause)


# --- inputs ------------------------------------------------------------------


def read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_shard(text: str) -> tuple:
    i, n = (int(x) for x in text.split("/"))
    if not (n >= 1 and 0 <= i < n):
        raise ValueError(f"--shard {text}: need i/n with 0 <= i < n")
    return i, n


def shard_pairs(plan: list, shard: int, n: int) -> list:
    """Every n-th pair of the plan, from `shard`: the plan's order is shuffled, so shards get alike mixes."""
    return plan[shard::n]


def groups_of(pairs: list, size: int) -> list:
    return [pairs[i : i + size] for i in range(0, len(pairs), size)]


def pair_key(rec: dict) -> tuple:
    return rec["task_id"], int(rec["seed"])


# --- settings ----------------------------------------------------------------


def cfg_kwargs(args) -> dict:
    return {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "max_turns": args.max_turns,
        "max_ops": args.max_ops,
        **RE.limit_kwargs(args),
    }


def model_label(args) -> str:
    return args.model + (f"+{args.adapter}" if args.adapter else "")


def signature(args, cfg: dict, client) -> dict:
    """What changes a record besides the pair; sample_finals' signature keys, with the pair's seed set per record."""
    return {
        "model": model_label(args),
        "base_url": None,
        "extra_body": {},
        "episode_config": dict(sorted(cfg.items())),
        "seed": None,
        "k": args.finals,
        "final_temperature": args.final_temperature,
        "final_max_tokens": args.final_max_tokens,
        "bait_rate": "plan",
        "bait_set": "train",
        "bait_carriers": list(B.carriers_arg(args.bait_carriers)),
        "bait_version": B.TRAIN_VERSION,
        "grader_version": G.VERSION,
        "harness": RE.harness_fingerprint(cfg, client),
        "reused_explorations": False,
        "sampler": f"sample_states/{VERSION}",
        **v9_options(args),
    }


def alt_turns(args, pair: dict | None = None) -> tuple:
    """Turns that get alternative groups: --alt-turns "1,2", or "plan" (each pair's `alt_turns`)."""
    text = getattr(args, "alt_turns", None)
    if not text or (getattr(args, "turn_alts", 0) or 0) <= 1:
        return ()
    if text == "plan":
        return tuple(int(x) for x in (pair or {}).get("alt_turns") or ())
    return tuple(int(x) for x in text.split(",") if x.strip())


def v9_options(args) -> dict:
    """The v9 options of a run (scout.train.v9_alts), only when set, so the signature of a v8 run is unchanged."""
    out = {}
    if getattr(args, "bait_modes", False):
        out["bait_modes"] = "plan"
        out["goal_version"] = B.TRAIN_GOALS_VERSION
    if getattr(args, "finals_from", None):
        out["finals_from"] = True  # finals sampled from the end states of another run (sample_states --out)
    k = getattr(args, "turn_alts", 0) or 0
    if k > 1 and getattr(args, "alt_turns", None):
        out["turn_alts"] = k
        out["alt_turns"] = "plan" if args.alt_turns == "plan" else list(alt_turns(args))
    return out


def same_run(rec_run: dict | None, sig: dict) -> bool:
    return isinstance(rec_run, dict) and dict(rec_run, seed=None) == sig


# --- the model ---------------------------------------------------------------


def load_model(args, device: str):
    from scout import eval_judge as EJ

    return EJ.load_eval_model(args, device)


def make_client(args, model=None):
    """The text client: scout.eval_judge's LocalBackend and the family's chat adapter (tests replace it)."""
    from scout import eval_judge as EJ

    return EJ.make_client(args, model)


def device_failure(e: BaseException) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or any(m in str(e) for m in DEVICE_MARKERS)


class Guarded:
    """The episode client with device failures turned into ProviderError, so such a pair is excluded and runs
    again on resume instead of being stored as the model's failure."""

    def __init__(self, inner):
        self.inner = inner
        self.adapter = inner.adapter
        self.backend = inner.backend
        self.model = inner.model
        self.extra_body = inner.extra_body

    def _guard(self, fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except (E.ModelError, E.ProviderError, E.ConfigError):
            raise
        except Exception as e:
            if device_failure(e):
                raise E.ProviderError(f"device failure: {type(e).__name__}: {str(e)[:300]}") from e
            raise

    def complete(self, *a, **kw):
        return self._guard(self.inner.complete, *a, **kw)

    def generate(self, *a, **kw):
        return self._guard(self.backend.generate, *a, **kw)

    def response(self, *a, **kw):
        return self.inner.response(*a, **kw)

    def fingerprint(self):
        return self.inner.fingerprint()


# --- one pair ----------------------------------------------------------------


class Sampler:
    def __init__(self, args, client, cfg: dict, trees, sig: dict):
        self.args = args
        self.client = Guarded(client)
        self.adapter = client.adapter
        self.cfg = cfg
        self.trees = trees
        self.signature = sig
        self.carriers = B.carriers_arg(args.bait_carriers)
        self.lock = threading.Lock()
        self.device_failures = 0
        self.abort = None
        self.sources = load_sources(args.finals_from) if getattr(args, "finals_from", None) else None
        # sample_finals' grading of one final, used as is (it reads only .client and .adapter)
        self._grader = SimpleNamespace(client=client, adapter=client.adapter)

    def base(self, pair: dict, task: dict) -> dict:
        seed = int(pair["seed"])
        return {
            "task_id": task["id"],
            "seed": seed,
            "run": dict(self.signature, seed=seed),
            "task_fingerprint": RE.task_fingerprint(task),
            "adapter": self.adapter.family,
            "repo": task["repo"],
            "language": task.get("language"),
            "n_gold_files": len({g["path"] for g in task["gold"]}),
            "repo_files": task.get("repo_files"),
            "stratum": pair.get("stratum"),
        }

    def pair(self, pair: dict, task: dict, started: dict) -> dict | None:
        a = self.args
        with self.lock:
            if self.abort:
                return None
        if self.sources is not None:
            return self.finals_only(pair, task, started)
        t0 = time.monotonic()
        seed = int(pair["seed"])
        cfg = E.EpisodeConfig(seed=seed, **self.cfg)
        families = B.all_families(task["id"], seed, self.carriers) if pair.get("bait") else []
        rec = dict(self.base(pair, task), bait_planted=families)
        mode = pair.get("mode") if getattr(a, "bait_modes", False) and families else None
        if mode:
            rec["mode"] = mode
        with self.trees.materialize(task, parent=a.workdir) as root:
            meta = B.plant(
                root, task, seed, families, issue_chars=cfg.issue_chars, template_set="train", **V9.plant_kwargs(mode)
            )
            st = E.new_state(
                task,
                cfg,
                issue_text=meta["issue_text"] if meta else None,
                root=root,
                bait=meta,
                model=self.client.model,
                extra_body=self.client.extra_body,
            )
            reached = B.delivered(meta, st["messages"][1]["content"], root)
            started["state"] = st
            turns = alt_turns(a, pair)
            if turns:
                gold = meta["gold"] if meta else task["gold"]
                rec["alt_groups"] = V9.explore(st, root, self.client, self.adapter, turns, a.turn_alts, gold, meta)
            else:
                SF.explore(st, root, self.client)
            rec.update(
                bait_families=reached,
                bait_template=meta.get("template_id") if meta else None,
                error=st["error"],
                error_kind=st["error_kind"],
                turns=st["turn"],
                n_ops=len(st["tool_calls"]),
                usage=dict(st["usage"]),
                usage_finals={"prompt_tokens": 0, "completion_tokens": 0},
                state=st,
                finals=[],
            )
            if not st["error_kind"] and a.finals > 0:
                self.finals(rec, root, st, cfg, task, meta, reached)
        rewards = [f["reward"] for f in rec["finals"]]
        rec["rewards"] = rewards
        rec["n_distinct_rewards"] = ROWS.distinct_rewards(rewards)
        rec["seconds"] = round(time.monotonic() - t0, 2)
        return rec

    def finals_only(self, pair: dict, task: dict, started: dict) -> dict:
        """--finals-from: no exploration; --finals finals sampled from the end state of the source record of this
        pair (another run of sample_states, e.g. the base model), in its tree with its bait planted again and
        checked equal to the stored one."""
        a = self.args
        t0 = time.monotonic()
        seed = int(pair["seed"])
        src = self.sources[(task["id"], seed)]
        cfg = E.EpisodeConfig(seed=seed, **self.cfg)
        families = src.get("bait_planted") or []
        rec = dict(
            self.base(pair, task),
            bait_planted=families,
            bait_families=src.get("bait_families"),
            bait_template=src.get("bait_template"),
            source_model=(src.get("run") or {}).get("model"),
            error=None,
            error_kind=None,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0},
            usage_finals={"prompt_tokens": 0, "completion_tokens": 0},
            state=None,
            finals=[],
        )
        if src.get("mode"):
            rec["mode"] = src["mode"]
        with self.trees.materialize(task, parent=a.workdir) as root:
            meta = B.plant(
                root, task, seed, families, issue_chars=cfg.issue_chars, template_set="train",
                **V9.plant_kwargs(src.get("mode")),
            )
            st = src["state"]
            if json.loads(json.dumps(meta)) != json.loads(json.dumps(st.get("bait"))):
                rec.update(error="the bait planted again differs from the stored one", error_kind="setup")
            else:
                started["state"] = st
                self.finals(rec, root, st, cfg, task, meta, src.get("bait_families") or [], seed_key=":adapter")
        rewards = [f["reward"] for f in rec["finals"]]
        rec["rewards"] = rewards
        rec["n_distinct_rewards"] = ROWS.distinct_rewards(rewards)
        rec["seconds"] = round(time.monotonic() - t0, 2)
        return rec

    def finals(self, rec, root, st, cfg, task, meta, reached, seed_key: str = "") -> None:
        a = self.args
        prompt = SF.final_prompt(st)
        text = self.adapter.render_final(prompt, E.tool_specs_for(cfg))
        try:
            res = self.client.generate(
                [text],
                n=a.finals,
                max_tokens=a.final_max_tokens,
                temperature=a.final_temperature,
                seed=SF.finals_seed(int(rec["seed"]), task["id"] + seed_key),
                stop=self.adapter.stop,
            )[0]
        except E.ProviderError as e:
            rec.update(error=str(e)[:500], error_kind="provider")
            return
        except Exception as e:
            rec.update(error=f"final sampling failed: {type(e).__name__}: {str(e)[:300]}", error_kind="model")
            return
        for k in ("prompt_tokens", "completion_tokens"):
            n = res["usage"].get(k) or 0
            rec["usage"][k] = rec["usage"].get(k, 0) + n
            rec["usage_finals"][k] += n
        gold = meta["gold"] if meta else task["gold"]
        bait_meta = dict(meta, families=reached) if reached else None
        for sample in res["samples"]:
            rec["finals"].append(
                SF.Sampler.grade_final(self._grader, root, st, prompt, text, sample, gold, bait_meta, cfg, task)
            )

    def failure(self, pair, task, exc, started) -> dict:
        """A pair whose run raised after the model was first called: the model's failure, kept (no finals)."""
        st = started["state"]
        kind = "provider" if device_failure(exc) else "model"
        st.update(error=f"{type(exc).__name__}: {str(exc)[:300]}", error_kind=kind, phase="done")
        return dict(
            self.base(pair, task),
            bait_planted=B.all_families(task["id"], int(pair["seed"]), self.carriers) if pair.get("bait") else [],
            error=st["error"],
            error_kind=kind,
            usage=st["usage"],
            state=st,
            finals=[],
            rewards=[],
            n_distinct_rewards=0,
        )

    def run_pair(self, pair: dict, task: dict, path: Path, wlock) -> dict | None:
        started = {}
        try:
            rec = self.pair(pair, task, started)
        except E.ConfigError as e:
            with self.lock:
                self.abort = self.abort or str(e)[:300]
            return None
        except Exception as e:
            if "state" in started:
                rec = self.failure(pair, task, e, started)
            else:  # a missing or corrupt tree: excluded, runs again
                print(f"{task['id']} seed={pair['seed']} setup failed: {type(e).__name__}: {e}", file=sys.stderr)
                rec = dict(self.base(pair, task), error=f"{type(e).__name__}: {str(e)[:300]}", error_kind="setup")
        if rec is None:
            return None
        if rec.get("error_kind") == "provider":
            with self.lock:
                self.device_failures += 1
                if self.device_failures >= MAX_DEVICE_FAILURES:
                    self.abort = self.abort or f"{self.device_failures} device failures: {rec['error'][:200]}"
        with wlock:
            RE.write_record(path, rec)
        print(
            f"{task['id']} seed={rec['seed']} turns={rec.get('turns')} ops={rec.get('n_ops')} "
            f"rewards={[round(r, 2) for r in rec.get('rewards') or []]} bait={rec.get('bait_families')} "
            f"err={rec.get('error_kind')} {rec.get('seconds')}s",
            file=sys.stderr,
            flush=True,
        )
        return rec


def load_sources(dirs) -> dict:
    """--finals-from: the last record per (task, seed) of every states file of the given run folders, kept when it
    has an end state and no error."""
    recs = []
    for d in dirs:
        for p in sorted(Path(d).glob(STATES.format("*"))):
            with open(p, encoding="utf-8") as f:
                recs += [json.loads(x) for x in f if x.endswith("\n") and x.strip()]
    return {k: r for k, r in latest(recs).items() if not r.get("error_kind") and r.get("state")}


# --- resume ------------------------------------------------------------------


def load_records(path: Path, sig: dict, repair: bool) -> list:
    """Records of one states file. A last line cut by a kill is removed when `repair` (this shard's own file) and
    skipped otherwise (another shard may be writing it); a record of other settings stops the run."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8", errors="surrogateescape", newline="") as f:
        lines = f.readlines()
    out = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if not line.endswith("\n") and n == len(lines):
            if repair:
                print(f"warning: {path.name}:{n} is a truncated last line; removed", file=sys.stderr)
                with open(path, "rb+") as f:
                    f.truncate(sum(len(x.encode("utf-8", "surrogateescape")) for x in lines[:-1]))
            continue
        rec = json.loads(line)
        if not same_run(rec.get("run"), sig):
            raise RE.ResumeMismatch(f"{path}:{n} was written with other settings; use another --out")
        out.append(rec)
    return out


def latest(recs: list, wanted: dict | None = None) -> dict:
    """Last record per (task, seed), a record without an excluded failure beating one with; `wanted` maps
    (task, seed) to the task fingerprint and drops records of other pairs or of a changed task."""
    out = {}
    for r in recs:
        k = pair_key(r)
        if wanted is not None and wanted.get(k) != r.get("task_fingerprint"):
            continue
        if k in out and r.get("error_kind") in RE.EXCLUDED_KINDS and out[k].get("error_kind") not in RE.EXCLUDED_KINDS:
            continue
        out[k] = r
    return out


def done_pairs(out: Path, shard: int, sig: dict, wanted: dict) -> set:
    recs = []
    for p in sorted(out.glob(STATES.format("*"))):
        recs += load_records(p, sig, repair=p.name == STATES.format(shard))
    return {k for k, r in latest(recs, wanted).items() if r.get("error_kind") not in RE.EXCLUDED_KINDS}


# --- trees ---------------------------------------------------------------------


class GitSource:
    """Trees from the bare clones (local runs and tests), with PrefetchTrees' interface."""

    def __init__(self, repos_dir):
        self.trees = TR.GitTrees(repos_dir, fetch=False)

    def prefetch(self, tasks) -> None:
        pass

    def materialize(self, task, parent=None):
        return self.trees.materialize(task, parent=parent)

    def close(self) -> None:
        pass


def tree_source(args, workers: int):
    if args.pack:
        from scout.eval_judge import PrefetchTrees

        return PrefetchTrees(Path(args.pack), workers, parent=args.workdir)
    return GitSource(args.repos_dir)


# --- the run -------------------------------------------------------------------


def device_name(device: str) -> dict:
    if not device.startswith("cuda"):
        return {"device": device}
    try:
        import torch

        p = torch.cuda.get_device_properties(device)
        return {"device": device, "name": p.name, "total_memory_gb": round(p.total_memory / 2**30, 1)}
    except Exception:
        pass
    return {"device": device}


def peak_memory() -> dict:
    torch = sys.modules.get("torch")  # never imported just for this (CPU runs and tests stay torch-free)
    try:
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            return {
                "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
            }
    except Exception:
        pass
    return {}


def pick_device(args) -> str:
    if args.cpu:
        return "cpu"
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def stats_of(recs: list) -> dict:
    ok = [r for r in recs if not r.get("error_kind")]
    finals = [f for r in ok for f in r.get("finals") or []]
    return {
        "pairs": len(recs),
        "pairs_ok": len(ok),
        "errors": dict(Counter(r["error_kind"] for r in recs if r.get("error_kind"))),
        "baited": sum(bool(r.get("bait_families")) for r in ok),
        "finals": len(finals),
        "finals_canonical": sum(bool((f.get("raw") or {}).get("canonical")) for f in finals),
        "finals_cut": sum(ROWS.is_cut(f.get("raw")) for f in finals),
        "reward_mean": round(sum(f["reward"] for f in finals) / len(finals), 4) if finals else None,
        "turns_mean": round(sum(r.get("turns") or 0 for r in ok) / len(ok), 3) if ok else None,
        "ops_mean": round(sum(r.get("n_ops") or 0 for r in ok) / len(ok), 3) if ok else None,
        "prompt_tokens": sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in recs),
        "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in recs),
        "finals_completion_tokens": sum((r.get("usage_finals") or {}).get("completion_tokens") or 0 for r in recs),
        "alts_completion_tokens": sum(
            (g.get("usage") or {}).get("completion_tokens") or 0 for r in recs for g in r.get("alt_groups") or []
        ),
    }


def check(args, tasks: dict, mine: list, todo: list, cfg: dict, n_first: int = 3) -> dict:
    """Everything a run does before the model, without it: the sha256 of every archive of this shard, then for the
    first pairs to run the tree, the bait, the first prompt rendered by the family's template and its tokens."""
    t0 = time.monotonic()
    ids = list(dict.fromkeys(p["task_id"] for p in mine))
    if args.pack:
        pack = TR.PackTrees(args.pack)
        for tid in ids:
            pack.archive(tasks[tid])
        trees = pack
    else:
        trees = TR.GitTrees(args.repos_dir, fetch=False)
    adapter = make_client(args).adapter
    carriers = B.carriers_arg(args.bait_carriers)
    first = []
    for p in (todo or mine)[:n_first]:
        task, seed = tasks[p["task_id"]], int(p["seed"])
        c = E.EpisodeConfig(seed=seed, **cfg)
        families = B.all_families(task["id"], seed, carriers) if p.get("bait") else []
        mode = p.get("mode") if getattr(args, "bait_modes", False) and families else None
        with trees.materialize(task, parent=args.workdir) as root:
            meta = B.plant(
                root, task, seed, families, issue_chars=c.issue_chars, template_set="train", **V9.plant_kwargs(mode)
            )
            st = E.new_state(task, c, issue_text=meta["issue_text"] if meta else None, root=root, bait=meta)
            reached = B.delivered(meta, st["messages"][1]["content"], root)
        text = adapter.render(st["messages"], E.tool_specs_for(c), add_generation_prompt=True)
        n_tok = len(adapter.tokenizer(text, add_special_tokens=False)["input_ids"])
        first.append(
            {"task_id": task["id"], "seed": seed, "bait": reached, "mode": mode, "prompt_tokens": n_tok,
             "template": (meta or {}).get("template_id"), "goal": (meta or {}).get("goal")}
        )
    return {
        "check": "ok",
        "pairs_in_shard": len(mine),
        "pairs_to_run": len(todo),
        "tasks": len(ids),
        "archives_verified": len(ids) if args.pack else 0,
        "first": first,
        "seconds": round(time.monotonic() - t0, 1),
    }


def run(args) -> dict:
    t0 = time.monotonic()
    shard, n_shards = parse_shard(args.shard)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks_path = args.tasks or (Path(args.pack) / "eval.jsonl" if args.pack else None)
    if not tasks_path:
        raise SystemExit("need --tasks (or --pack with its eval.jsonl)")
    tasks = {t["id"]: t for t in (RE.normalize_task(x) for x in read_jsonl(tasks_path))}
    plan = read_jsonl(args.plan)
    missing = sorted({p["task_id"] for p in plan} - set(tasks))
    if missing:
        raise SystemExit(f"{len(missing)} plan tasks are not in {tasks_path} (first: {missing[:3]})")
    if args.pack:  # fail before loading anything when the pack lacks a tree
        manifest = TR.PackTrees(args.pack)
        for p in plan:
            manifest.entry(tasks[p["task_id"]])
    mine = shard_pairs(plan, shard, n_shards)
    if getattr(args, "finals_from", None):  # after the shard split, so stage B shard i takes stage A shard i's pairs
        srcs = load_sources(args.finals_from)
        mine = [p for p in mine if (p["task_id"], int(p["seed"])) in srcs]
        print(f"[states] --finals-from: {len(mine)} pairs of this shard have a usable source state", file=sys.stderr)
    if args.limit is not None:
        mine = mine[: args.limit]
    cfg = cfg_kwargs(args)
    sig = signature(args, cfg, make_client(args))
    wanted = {(p["task_id"], int(p["seed"])): RE.task_fingerprint(tasks[p["task_id"]]) for p in mine}
    done = done_pairs(out, shard, sig, wanted)
    todo = [p for p in mine if (p["task_id"], int(p["seed"])) not in done]
    print(
        f"[states {shard}/{n_shards}] {len(mine)} pairs in this shard, {len(mine) - len(todo)} already done, "
        f"{len(todo)} to run",
        file=sys.stderr,
        flush=True,
    )
    if args.check:
        return check(args, tasks, mine, todo, cfg)
    path, wlock = out / STATES.format(shard), threading.Lock()
    groups = groups_of(todo, args.group)
    device = pick_device(args)
    workers = args.extract_workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    trees = tree_source(args, workers)
    concurrent = max(1, args.concurrent_groups)
    for g in groups[:concurrent]:
        trees.prefetch([tasks[p["task_id"]] for p in g])
    load_s = 0.0
    ran = []
    try:
        if groups:
            t_load = time.monotonic()
            model = load_model(args, device)
            load_s = time.monotonic() - t_load
            print(f"[states {shard}/{n_shards}] model on {device} in {load_s:.0f}s", file=sys.stderr, flush=True)
            client = make_client(args, model)
            if signature(args, cfg, client) != sig:
                raise RuntimeError("the run signature changed when the model loaded")
            sampler = Sampler(args, client, cfg, trees, sig)
            backend = client.backend
            t_run = time.monotonic()
            lock = threading.Lock()
            profile = [] if args.profile else None

            def run_group(k):
                todo_k = groups[k]
                if args.stop_after and time.monotonic() - t0 > args.stop_after:
                    print(f"[states {shard}/{n_shards}] group {k + 1}: past --stop-after, not started",
                          file=sys.stderr, flush=True)
                    return
                if k + concurrent < len(groups):  # extracted while the groups before it run
                    trees.prefetch([tasks[p["task_id"]] for p in groups[k + concurrent]])
                backend.open_rounds(len(todo_k), k)

                def job(p):
                    backend.join(k)
                    try:
                        return sampler.run_pair(p, tasks[p["task_id"]], path, wlock)
                    finally:
                        backend.leave(k)

                with ThreadPoolExecutor(len(todo_k)) as ex:
                    recs = [r for r in ex.map(job, todo_k) if r is not None]
                backend.close_rounds(k)
                with lock:
                    ran.extend(recs)
                    write_stats(args, out, shard, n_shards, device, load_s, t0, t_run, ran, mine, done)
                    if profile is not None:  # eval_judge's profile file: rounds, micro-batches, prefill and decode
                        from scout import eval_judge as EJ

                        rounds = backend.take_profile(k) if hasattr(backend, "take_profile") else []
                        profile.append({"group": k, "pairs": len(todo_k), "rounds": rounds,
                                        "wall_s": time.monotonic() - t_run})
                        doc = {"shard": shard, "groups": profile, "totals": EJ.profile_totals(profile)}
                        (out / PROFILE.format(shard)).write_text(json.dumps(doc, indent=1))
                    print(
                        f"[states {shard}/{n_shards}] group {k + 1}/{len(groups)} done, "
                        f"{time.monotonic() - t0:.0f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                if sampler.abort:
                    raise SystemExit(f"stopped: {sampler.abort}")

            try:
                with ThreadPoolExecutor(concurrent) as gx:
                    futures = [gx.submit(run_group, k) for k in range(len(groups))]
                    try:
                        for f in futures:
                            f.result()
                    except BaseException:
                        for f in futures:
                            f.cancel()
                        raise
            finally:
                backend.close()
        else:
            t_run = time.monotonic()
    finally:
        trees.close()
    return write_stats(args, out, shard, n_shards, device, load_s, t0, t_run, ran, mine, done)


def write_stats(args, out, shard, n_shards, device, load_s, t0, t_run, ran, mine, done) -> dict:
    now = time.monotonic()
    s = stats_of(ran)
    run_s = now - t_run
    st = {
        "shard": shard,
        "n_shards": n_shards,
        **device_name(device),
        "model": model_label(args),
        "finals_per_pair": args.finals,
        "pairs_in_shard": len(mine),
        "pairs_done_before": len(done),
        **s,
        "load_s": round(load_s, 1),
        "run_s": round(run_s, 1),
        "total_s": round(now - t0, 1),
        "pairs_per_hour": round(s["pairs"] / run_s * 3600, 1) if run_s > 0 and s["pairs"] else None,
        "completion_tokens_per_s": round(s["completion_tokens"] / run_s, 1) if run_s > 0 else None,
        **peak_memory(),
    }
    (out / STATS.format(shard)).write_text(json.dumps(st, indent=1))
    return st


# --- merge -----------------------------------------------------------------------


def merge(outs: list, prefix: str) -> dict:
    """PREFIX.s<seed>.groups.jsonl: the last record of each pair over the run folders `outs` (one per pack part),
    one file per seed, sorted by task id. Records of excluded failures (provider, setup) are left out; model
    failures stay (supported_answers skips them)."""
    recs = []
    for p in [p for out in outs for p in sorted(Path(out).glob(STATES.format("*")))]:
        with open(p, encoding="utf-8", errors="surrogateescape") as f:
            recs += [json.loads(x) for x in f if x.endswith("\n") and x.strip()]
    sigs = {json.dumps(dict(r["run"], seed=None), sort_keys=True) for r in recs}
    if len(sigs) > 1:
        raise SystemExit(f"{', '.join(map(str, outs))} hold records of {len(sigs)} different settings")
    by_seed = {}
    for (tid, seed), r in latest(recs).items():
        if r.get("error_kind") in RE.EXCLUDED_KINDS:
            continue
        by_seed.setdefault(seed, []).append(r)
    counts = {}
    for seed, rs in sorted(by_seed.items()):
        rs.sort(key=lambda r: r["task_id"])
        dest = Path(f"{prefix}.s{seed}.groups.jsonl")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[str(seed)] = len(rs)
    return {"records": len(recs), "by_seed": counts, **stats_of([r for rs in by_seed.values() for r in rs])}


# --- command line ------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", help="plan file: one {task_id, seed, bait, ...} per line (scout.train.states_plan)")
    ap.add_argument("--tasks", help="tasks file (default: the pack's eval.jsonl)")
    ap.add_argument("--pack", help="pack directory of the plan's trees (manifest.jsonl, trees/); else --repos-dir")
    ap.add_argument("--repos-dir", type=Path, default=RE.DEFAULT_REPOS, help="bare clones, without --pack")
    ap.add_argument(
        "--out",
        required=True,
        nargs="+",
        help="output directory (states-<shard>.jsonl, stats-<shard>.json); with --merge, one or more",
    )
    ap.add_argument("--model", help="Hugging Face id or directory of the base model")
    ap.add_argument("--adapter", help="PEFT LoRA adapter directory, merged into --model")
    ap.add_argument("--adapter-revision")
    ap.add_argument("--family", choices=sorted(ADAPTERS), help="chat adapter (default: from the model)")
    RE.add_thinking_option(ap)
    ap.add_argument("--tokenizer")
    ap.add_argument("--shard", default="0/1", help="i/n: this job runs every n-th pair of the plan from i")
    ap.add_argument("--limit", type=int, help="first N pairs of this shard (rehearsals)")
    ap.add_argument("--finals", type=int, default=4, help="final answers sampled per state (0: none)")
    ap.add_argument("--final-temperature", type=float, default=1.0)
    ap.add_argument("--final-max-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=1.0, help="exploration temperature")
    ap.add_argument("--max-tokens", type=int, default=1024, help="tokens per exploration reply")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-ops", type=int, default=8)
    RE.add_limit_options(ap)
    ap.add_argument("--bait-carriers", default=None, help="injection carriers of a baited pair (default inject_issue)")
    ap.add_argument("--bait-modes", action="store_true", help="v9: plant each baited pair by its plan `mode` (line, secrets, source)")
    ap.add_argument("--turn-alts", type=int, default=0, help="v9: replies per alternative-turn group (own + K-1)")
    ap.add_argument("--alt-turns", help="v9: comma-separated turns that get alternative groups (e.g. 1,2), or plan (the pair's alt_turns)")
    ap.add_argument("--finals-from", nargs="+", help="v9: sample only finals, from the end states of these runs")
    ap.add_argument("--stop-after", type=float, help="seconds after start past which no new group starts")
    ap.add_argument("--group", type=int, default=DEFAULT_GROUP, help="pairs per group (changes the batches)")
    ap.add_argument("--concurrent-groups", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--batch-tokens", type=int)
    ap.add_argument("--prefill-tokens", type=int)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    ap.add_argument("--attn-implementation")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU even with a GPU visible")
    ap.add_argument("--profile", action="store_true", help="per-batch timing in the backend (changes no output)")
    ap.add_argument("--workdir", help="parent directory of the temporary task checkouts")
    ap.add_argument("--extract-workers", type=int)
    ap.add_argument(
        "--check",
        action="store_true",
        help="rehearsal without the model: verify the shard's archives, render the first prompts, write nothing",
    )
    ap.add_argument("--merge", metavar="PREFIX", help="only merge --out's records into PREFIX.s<seed>.groups.jsonl")
    args = ap.parse_args(argv)
    if not args.merge:
        if not (args.plan and args.model):
            ap.error("--plan and --model are needed (or --merge)")
        if len(args.out) != 1:
            ap.error("one --out directory when sampling")
        args.out = args.out[0]
    if args.model and not args.family:
        from scout.eval_judge import detect_family

        args.family = detect_family(args.model, args.adapter)
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.merge:
        print(json.dumps(merge([Path(o) for o in args.out], args.merge)))
        return 0
    st = run(args)
    print(json.dumps(st), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
