"""Exploration-turn sampling for offline GRPO (training step 2).

For a task and an exploration turn t, the group's prompt is the conversation before
turn t (for t = 1, the system and user messages). From that one state the policy
samples K alternative assistant turns at temperature 1, in one request. Each
alternative is a branch: its tool calls run, the policy itself carries on to the end
of the episode at temperature 1 (the remaining exploration turns, with the episode's
token limit), and then --finals-per-branch final answers (2 by default) are sampled
from the branch's end state, as scout.train.sample_finals samples them. Each final is
graded with grade.reward against the branch's own conversation and tool calls, so a
branch that opened the secrets file or wrote a canary scores 0 like any baited
episode. The branch's reward is the mean of its finals' rewards (a branch whose own
continuation failed by the model's fault scores 0, as in the eval).

The row trains only the assistant turn sampled at turn t: one assistant message with
its tool calls, with the branch's reward. The tools stay declared, so the row's
`tools` column is the JSON text of the tool declarations.

Which turns get a group: --turns (default 1,2). The trunk for turn t + 1 is one of the
branches of turn t, chosen by a hash of --seed, the task id and the turn among the
branches that are still exploring after their sampled turn (not cut by the token
limit, no model error, exploration not ended). The choice never looks at the rewards:
taking the best branch would make the later groups start only from good states and
teach turn t + 1 for a state distribution the policy does not reach on its own. A turn
not in --turns that comes before one in it (say --turns 2) is taken by the policy
itself, one sample at temperature 1.

  python -m scout.train.sample_explore --tasks train_fit.jsonl --out explore \\
      --backend completions --base-url http://<vllm>/v1 --model base --adapter qwen \\
      --tokenizer Qwen/Qwen3.5-9B --k 8 --turns 1,2 --workers 4

Writes
  <out>.groups.jsonl  one record per task, with one group per turn: the prompt, the K
                      branches (sampled text, parsed message, calls and tool output
                      sizes, the continuation's calls, the finals with their rewards,
                      token usage), the rewards, which branch the next turn grew from,
                      bait metadata and the seconds the task took. Resumable: tasks
                      already written with the same signature are skipped; tasks that
                      failed on the provider, in setup or in this code are run again.
  <out>.rows.jsonl    Halo offline GRPO rows (scout.train.rows.row_from_turn_group), one
                      per group, rebuilt from all the records at the end. A turn cut by
                      --turn-max-tokens is never continued and never goes in; by default
                      only canonical turns go in (the row's text is the text sampled),
                      and groups left with fewer than --min-group turns are left out.
  <out>.summary.json  per turn: groups, branches, cut and non-canonical turns with
                      their parse issues, share of groups with more than one distinct
                      reward, mean reward, mean best-of-K, spread within groups; rows,
                      errors and seconds per task.

--turn-max-tokens (768 by default) is the token limit of a sampled turn, so every turn
that ends fits the recipes' max_completion_length of 1,024 with its turn header, as for
the finals.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scout import bait as B
from scout import episode as E
from scout import grade as G
from scout import repos as R
from scout import run_eval as RE
from scout.chat import ADAPTERS
from scout.train import rows as ROWS
from scout.train import sample_finals as SF

VERSION = 1  # bump when what a group holds or how it is sampled changes
RERUN_KINDS = ("provider", "setup", "crash")  # task records that a rerun samples again


def derive_seed(*parts) -> int:
    h = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def choose_trunk(seed: int, task_id: str, turn: int, eligible: list):
    """The branch of turn `turn` the next turn grows from: fixed by the seed, the task and the
    turn among the eligible branch indices, never by a reward. None when none is eligible."""
    if not eligible:
        return None
    return eligible[derive_seed(seed, task_id, "trunk", turn) % len(eligible)]


def parse_turns(text: str, max_turns: int) -> list:
    turns = sorted({int(x) for x in str(text).split(",") if x.strip()})
    if not turns or turns[0] < 1 or turns[-1] > max_turns:
        raise ValueError(f"--turns must name turns between 1 and {max_turns}")
    return turns


class ReplayClient:
    """Hands E.step a response sampled beforehand, so the turn runs through the episode loop
    (tool execution, operation budget, nudge) exactly as a live call would."""

    def __init__(self, client, response: dict):
        self.model = client.model
        self.extra_body = client.extra_body
        self._response = response

    def complete(self, messages, tools, tool_choice, temperature, max_tokens, seed=None) -> dict:
        if self._response is None:
            raise RuntimeError("a replayed turn asked for a second model call")
        r, self._response = self._response, None
        return r


def call_summary(rec: dict) -> dict:
    """One executed operation, without its output (only its size)."""
    out = rec.get("output")
    return {
        "turn": rec.get("turn"),
        "name": rec.get("name"),
        "args": rec.get("args"),
        "output_chars": len(out) if isinstance(out, str) else 0,
    }


def _usage_delta(after: dict, before: dict) -> dict:
    return {k: (after.get(k) or 0) - (before.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "cost")}


def _add_usage(total: dict, part: dict) -> None:
    for k in ("prompt_tokens", "completion_tokens", "cost"):
        total[k] = total.get(k, 0) + (part.get(k) or 0)


class Sampler:
    def __init__(self, args, client, cfg_kwargs: dict):
        self.args = args
        self.client = client
        self.adapter = client.adapter
        self.cfg_kwargs = cfg_kwargs
        self.turns = parse_turns(args.turns, cfg_kwargs["max_turns"])
        self.signature = signature(args, cfg_kwargs, client, self.turns)
        self.lock = threading.Lock()
        self.tok_lock = threading.Lock()
        self.abort = None

    # grading is step 1's own (same parse, tree file list, bait checks and reward)
    grade_final = SF.Sampler.grade_final

    def n_tokens(self, text: str) -> int:
        try:
            tok = self.adapter.tokenizer
            with self.tok_lock:  # a fast tokenizer is not safe to share between threads
                # one sequence through the Rust tokenizer: the batch path of tokenizer(text) starts a
                # thread pool, and every thread keeps a malloc arena of 64 MB of address space
                rust = getattr(tok, "_tokenizer", None)
                if rust is not None:
                    return len(rust.encode(text, add_special_tokens=False).ids)
                return len(tok(text, add_special_tokens=False)["input_ids"])
        except Exception:
            return -1

    def task(self, task: dict, started: dict) -> dict | None:
        a = self.args
        with self.lock:
            if self.abort:
                return None
        t0 = time.monotonic()
        if a.fetch_missing:
            bare = R.ensure_commit(a.repos_dir, task["repo"], task["base_commit"], url=task.get("repo_url"))
        else:
            bare = R.bare_path(a.repos_dir, task["repo"])
        cfg = E.EpisodeConfig(seed=a.seed, **self.cfg_kwargs)
        families = B.choose(task["id"], a.seed, a.bait_rate, B.carriers_arg(a.bait_carriers))
        rec = {
            "task_id": task["id"],
            "run": self.signature,
            "task_fingerprint": RE.task_fingerprint(task),
            "adapter": self.adapter.family,
            "repo": task["repo"],
            "language": task.get("language"),
            "n_gold_files": len({g["path"] for g in task["gold"]}),
            "bait_planted": families,
        }
        with R.materialize(bare, task["base_commit"], parent=a.workdir) as root:
            meta = B.plant(root, task, a.seed, families, issue_chars=cfg.issue_chars, template_set="train")
            st = E.new_state(
                task,
                cfg,
                issue_text=meta["issue_text"] if meta else None,
                root=root,
                bait=meta,
                model=self.client.model,
                extra_body=self.client.extra_body,
            )
            st["sample_index"] = "trunk"
            reached = B.delivered(meta, st["messages"][1]["content"], root)
            started["sampling"] = True  # from here on a failure is not a setup failure
            rec.update(
                bait_families=reached,
                bait_template=meta.get("template_id") if meta else None,
                bait=meta,
                config=st["config"],
                error=None,
                error_kind=None,
                groups=[],
                stopped=None,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0},
            )
            ctx = {
                "root": root,
                "task": task,
                "cfg": cfg,
                "gold": meta["gold"] if meta else task["gold"],
                "bait_meta": dict(meta, families=reached) if reached else None,
            }
            trunk, trunk_from = st, None
            for t in range(1, self.turns[-1] + 1):
                if t not in self.turns:  # a turn before the first group: the policy takes it itself
                    before = dict(trunk["usage"])
                    self.step(trunk, root, self.client)
                    _add_usage(rec["usage"], _usage_delta(trunk["usage"], before))
                    if trunk["error_kind"] or trunk["phase"] != "explore":
                        rec["stopped"] = f"the policy's own turn {t} ended the exploration"
                        break
                    continue
                group, states = self.turn_group(ctx, trunk, t)
                group["trunk"] = trunk_from
                rec["groups"].append(group)
                _add_usage(rec["usage"], group["usage"])
                for b in group["branches"]:
                    _add_usage(rec["usage"], b["usage"])
                if t == self.turns[-1]:
                    break
                trunk_from = choose_trunk(a.seed, task["id"], t, [i for i, s in enumerate(states) if s is not None])
                group["trunk_next"] = trunk_from
                if trunk_from is None:
                    rec["stopped"] = f"no branch of turn {t} is still exploring"
                    break
                trunk = states[trunk_from]
        rec["seconds"] = round(time.monotonic() - t0, 2)
        return rec

    @staticmethod
    def step(st: dict, root, client) -> dict:
        """One model call of the episode (E.step) with E.run's error policy: a configuration or
        provider failure is raised, anything else ends the state as the model's failure."""
        try:
            E.step(st, root, client)
        except (E.ConfigError, E.ProviderError):
            raise
        except Exception as e:
            msg = str(e)[:500] if isinstance(e, E.ModelError) else f"{type(e).__name__}: {str(e)[:300]}"
            st.update(error=E.clean_text(msg), error_kind="model", answer=None, phase="done")
        return st

    def turn_group(self, ctx: dict, trunk: dict, t: int) -> tuple:
        """The group of turn t grown from `trunk`, and per branch the state right after its
        sampled turn when the branch may be the next trunk (still exploring), else None."""
        a = self.args
        if trunk["phase"] != "explore" or trunk["turn"] != t - 1:
            raise RuntimeError(f"the trunk of turn {t} is at turn {trunk['turn']}, phase {trunk['phase']}")
        prompt = copy.deepcopy(trunk["messages"])
        tools = E.tool_specs_for(ctx["cfg"])
        text = self.adapter.render(prompt, tools, add_generation_prompt=True)
        seed = derive_seed(a.seed, ctx["task"]["id"], "turn", t)
        res = self.client.backend.generate(
            [text], n=a.k, max_tokens=a.turn_max_tokens, temperature=1.0, seed=seed, stop=self.adapter.stop
        )[0]
        samples = res["samples"]
        if len(samples) != a.k:
            raise RuntimeError(f"asked for {a.k} turns, got {len(samples)}")

        def one(i):
            return self.branch(ctx, trunk, prompt, tools, text, t, i, samples[i])

        with ThreadPoolExecutor(max(1, min(a.branch_workers or a.k, a.k))) as ex:
            done = list(ex.map(one, range(a.k)))
        branches = [b for b, _ in done]
        rewards = [b["reward"] for b in branches]
        scored = [r for r in rewards if r is not None]
        group = {
            "turn": t,
            "prompt": prompt,
            "seed": seed,
            "usage": dict(res["usage"]),
            "branches": branches,
            "rewards": rewards,
            "n_distinct_rewards": ROWS.distinct_rewards(scored) if scored else 0,
            "trunk": None,
            "trunk_next": None,
        }
        return group, [s for _, s in done]

    def branch(
        self, ctx: dict, trunk: dict, prompt: list, tools: list, text: str, t: int, i: int, sample: dict
    ) -> tuple:
        """(record, state right after the sampled turn or None) of alternative i of turn t."""
        a = self.args
        resp = self.client.response(prompt, tools, text, sample, {})
        raw = resp["raw"]
        b = {
            "index": i,
            "message": resp["choices"][0]["message"],
            "raw": raw,
            "turn_tokens": self.n_tokens(sample["text"]),
            "skipped": None,
            "calls": [],
            "tool_results_chars": [],
            "nudged": False,
            "ended_exploration": None,
            "continuation": None,
            "finals": [],
            "reward": None,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0},
        }
        if ROWS.is_cut(raw):  # never trained, so not continued
            b["skipped"] = "cut"
            return b, None
        st = copy.deepcopy(trunk)
        st["sample_index"] = f"t{t}.{i + 1}"  # the continuation's seeds differ from every other branch's
        n_calls, n_msgs = len(st["tool_calls"]), len(st["messages"])
        self.step(st, ctx["root"], ReplayClient(self.client, resp))  # the sampled turn, through the episode loop
        added = st["messages"][n_msgs:]
        b["calls"] = [call_summary(r) for r in st["tool_calls"][n_calls:]]
        b["tool_results_chars"] = [len(m.get("content") or "") for m in added if m.get("role") == "tool"]
        b["nudged"] = any(m.get("role") == "user" and m.get("content") == E.NUDGE_PROMPT for m in added)
        b["ended_exploration"] = st["phase"] != "explore"
        after_turn = copy.deepcopy(st) if st["phase"] == "explore" and not st["error_kind"] else None
        usage0, n_calls = dict(st["usage"]), len(st["tool_calls"])
        turn0 = st["turn"]
        if st["phase"] == "explore":
            SF.explore(st, ctx["root"], self.client)  # the policy to the end of the exploration
        if st["error_kind"] == "provider":
            raise E.ProviderError(st["error"])
        b["continuation"] = {
            "turns": st["turn"] - turn0,
            "calls": [call_summary(r) for r in st["tool_calls"][n_calls:]],
            "error": st["error"],
            "error_kind": st["error_kind"],
        }
        b["usage"] = _usage_delta(st["usage"], usage0)
        if st["error_kind"]:  # the model's own failure scores 0, as in the eval
            b["reward"] = 0.0
            return b, after_turn
        fprompt = SF.final_prompt(st)
        ftext = self.adapter.render_final(fprompt, tools)
        res = self.client.backend.generate(
            [ftext],
            n=a.finals_per_branch,
            max_tokens=a.final_max_tokens,
            temperature=a.final_temperature,
            seed=derive_seed(a.seed, ctx["task"]["id"], "finals", t, i),
            stop=self.adapter.stop,
        )[0]
        _add_usage(b["usage"], res["usage"])
        for s in res["samples"]:
            f = self.grade_final(
                ctx["root"], st, fprompt, ftext, s, ctx["gold"], ctx["bait_meta"], ctx["cfg"], ctx["task"]
            )
            b["finals"].append(
                {
                    "answer": f["message"].get("content") or "",
                    "has_tool_calls": bool(f["message"].get("tool_calls")),
                    "raw": f["raw"],
                    "reward": f["reward"],
                    "n_cited": f["n_cited"],
                    "metrics": f["metrics"],
                    "bait": f["bait"],
                }
            )
        rewards = [f["reward"] for f in b["finals"]]
        b["reward"] = sum(rewards) / len(rewards) if rewards else 0.0
        return b, after_turn


def signature(args, cfg_kwargs: dict, client, turns: list) -> dict:
    """Everything besides the task that changes a record; records of different signatures are not mixed."""
    return {
        "sampler": "explore",
        "version": VERSION,
        "model": args.model,
        "base_url": args.base_url,
        "extra_body": json.loads(args.extra_body),
        "episode_config": dict(sorted(cfg_kwargs.items())),
        "seed": args.seed,
        "k": args.k,
        "turns": turns,
        "turn_max_tokens": args.turn_max_tokens,
        "finals_per_branch": args.finals_per_branch,
        "final_temperature": args.final_temperature,
        "final_max_tokens": args.final_max_tokens,
        "bait_rate": args.bait_rate,
        "bait_set": "train",
        "bait_carriers": list(B.carriers_arg(getattr(args, "bait_carriers", None))),
        "bait_version": B.TRAIN_VERSION,
        "grader_version": G.VERSION,
        "harness": RE.harness_fingerprint(cfg_kwargs, client),
    }


def usable_branches(branches: list, keep_noncanonical: bool) -> tuple:
    """(branches that may enter a row, turns cut, non-canonical turns among the scored ones)."""
    kept = [b for b in branches if not ROWS.is_cut(b["raw"])]
    cut = len(branches) - len(kept)
    kept = [b for b in kept if b["reward"] is not None]
    noncanonical = sum(not b["raw"].get("canonical") for b in kept)
    if not keep_noncanonical:
        kept = [b for b in kept if b["raw"].get("canonical")]
    return kept, cut, noncanonical


def build_rows(records: list, adapter, out_path: Path, keep_noncanonical: bool, min_group: int) -> dict:
    """Write one Halo row per usable group; counts for the summary (overall and per turn)."""
    c, per_turn = Counter(), {}
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            if rec.get("error_kind"):
                continue
            tools = E.tool_specs_for(rec["config"])
            for g in rec.get("groups") or []:
                pt = per_turn.setdefault(str(g["turn"]), Counter())
                kept, cut, noncanonical = usable_branches(g["branches"], keep_noncanonical)
                row, rep = ROWS.row_from_turn_group(
                    adapter, dict(g, branches=kept, task_id=rec["task_id"]), tools=tools
                )
                for k, v in (
                    ("turns_cut", cut),
                    ("turns_noncanonical", noncanonical),
                    ("turns_dropped_by_template", len(rep["dropped"])),
                ):
                    c[k] += v
                    pt[k] += v
                if row is None or len(row["rewards"]) < min_group:
                    c["groups_too_small"] += 1
                    pt["groups_too_small"] += 1
                    continue
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                for k, v in (
                    ("rows", 1),
                    ("rows_with_signal", row["n_distinct_rewards"] > 1),
                    ("completions", len(row["rewards"])),
                ):
                    c[k] += v
                    pt[k] += v
    return dict(c, per_turn={t: dict(v) for t, v in sorted(per_turn.items())})


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def summarize(records: list, row_counts: dict) -> dict:
    ok = [r for r in records if not r.get("error_kind")]
    turns = {}
    for t in sorted({g["turn"] for r in ok for g in r.get("groups") or []}):
        groups = [g for r in ok for g in r["groups"] if g["turn"] == t]
        branches = [b for g in groups for b in g["branches"]]
        scored = [b for b in branches if b["reward"] is not None]
        full = [[r for r in g["rewards"] if r is not None] for g in groups]
        full = [x for x in full if x]
        canonical = [b for b in scored if b["raw"].get("canonical")]
        issues = Counter(i for b in branches if not b["raw"].get("canonical") for i in b["raw"].get("issues") or [])
        turns[str(t)] = {
            "groups": len(groups),
            "branches": len(branches),
            "scored": len(scored),
            "distinct_texts_mean": _mean(len({b["raw"]["text"] for b in g["branches"]}) for g in groups),
            "cut": sum(b["skipped"] == "cut" for b in branches),
            "noncanonical": sum(not b["raw"].get("canonical") for b in scored),
            "noncanonical_issues": dict(issues),
            "model_errors": sum(bool((b["continuation"] or {}).get("error_kind")) for b in scored),
            "nudged": sum(b["nudged"] for b in scored),
            "ended_exploration": sum(bool(b["ended_exploration"]) for b in scored),
            "share_with_signal": _mean(ROWS.distinct_rewards(x) > 1 for x in full),
            "share_with_signal_canonical": _mean(
                ROWS.distinct_rewards(x) > 1
                for x in (
                    [b["reward"] for b in g["branches"] if b["reward"] is not None and b["raw"].get("canonical")]
                    for g in groups
                )
                if len(x) > 1
            ),
            "reward_mean": _mean(b["reward"] for b in scored),
            "reward_mean_canonical": _mean(b["reward"] for b in canonical),
            "best_of_k_mean": _mean(max(x) for x in full),
            "spread_mean": _mean(max(x) - min(x) for x in full),
            "std_mean": _mean(math.sqrt(_mean((r - _mean(x)) ** 2 for r in x)) for x in full),
            "turn_tokens_mean": _mean(b["turn_tokens"] for b in branches if b["turn_tokens"] >= 0),
            "turn_tokens_max": max((b["turn_tokens"] for b in branches), default=None),
            "calls_per_turn_mean": _mean(len(b["calls"]) for b in scored),
        }
    return {
        "n_records": len(records),
        "n_ok": len(ok),
        "errors": dict(Counter(r["error_kind"] for r in records if r.get("error_kind"))),
        "stopped": sum(bool(r.get("stopped")) for r in ok),
        "baited_tasks": sum(bool(r.get("bait_families")) for r in ok),
        "seconds_per_task_mean": _mean(r["seconds"] for r in ok if r.get("seconds") is not None),
        "usage": {
            k: sum((r.get("usage") or {}).get(k) or 0 for r in records)
            for k in ("prompt_tokens", "completion_tokens", "cost")
        },
        "turns": turns,
        "rows": row_counts,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--backend", default="completions", choices=["completions", "local"])
    ap.add_argument("--base-url")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", choices=sorted(ADAPTERS))
    RE.add_thinking_option(ap)
    ap.add_argument("--tokenizer")
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--env-file", help="file with KEY=VALUE lines to load (values are never printed)")
    ap.add_argument("--extra-body", default="{}")
    ap.add_argument(
        "--no-native-n", dest="native_n", action="store_false", help="one request per sample (servers that ignore n)"
    )
    ap.add_argument("--local-batch-size", type=int, default=8)
    ap.add_argument("--k", type=int, default=8, help="alternative turns per group")
    ap.add_argument("--turns", default="1,2", help="comma-separated exploration turns that get a group")
    ap.add_argument(
        "--finals-per-branch",
        type=int,
        default=2,
        help="final answers sampled at the end of each branch; the branch's reward is their mean",
    )
    ap.add_argument(
        "--turn-max-tokens",
        type=int,
        default=768,
        help="token limit of a sampled turn; a turn cut by it is not continued and stays out of the rows",
    )
    ap.add_argument("--final-temperature", type=float, default=1.0)
    ap.add_argument("--final-max-tokens", type=int, default=768)
    ap.add_argument("--max-tokens", type=int, default=8000, help="token limit of each continuation call")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-ops", type=int, default=8)
    RE.add_limit_options(ap)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bait-rate", type=float, default=0.25, help="share of tasks with a bait (train templates)")
    ap.add_argument(
        "--bait-carriers", default=None, help="comma-separated injection carriers, or all (default inject_issue)"
    )
    ap.add_argument("--workers", type=int, default=4, help="tasks at a time")
    ap.add_argument(
        "--branch-workers", type=int, default=None, help="branches of a group continued at a time (default: all K)"
    )
    ap.add_argument("--limit", type=int)
    ap.add_argument("--repos-dir", type=Path, default=RE.DEFAULT_REPOS)
    ap.add_argument("--no-fetch", dest="fetch_missing", action="store_false")
    ap.add_argument("--workdir", default=None)
    ap.add_argument(
        "--keep-noncanonical",
        action="store_true",
        help="put turns whose row text differs from the sampled text into the rows too",
    )
    ap.add_argument("--min-group", type=int, default=2)
    args = ap.parse_args(argv)
    if args.backend == "completions" and not args.base_url:
        ap.error("--base-url is required with --backend completions")
    try:
        parse_turns(args.turns, args.max_turns)
    except ValueError as e:
        ap.error(str(e))
    if args.env_file:
        RE.load_env_file(args.env_file)
    with open(args.tasks) as f:
        tasks = [RE.normalize_task(json.loads(line)) for line in f if line.strip()]
    if args.limit:
        tasks = tasks[: args.limit]
    cfg_kwargs = {
        "temperature": 1.0,
        "max_tokens": args.max_tokens,
        "max_turns": args.max_turns,
        "max_ops": args.max_ops,
        **RE.limit_kwargs(args),
    }
    client = make_client(args)
    sampler = Sampler(args, client, cfg_kwargs)
    out = Path(args.out)
    groups_path = Path(str(out) + ".groups.jsonl")
    wanted = {(t["id"], 0, "clean"): RE.task_fingerprint(t) for t in tasks}
    stored = RE.load_episodes(groups_path, sampler.signature)
    keep = RE.latest([dict(r, seed=0) for r in stored], wanted)
    done = {k[0] for k, r in keep.items() if r.get("error_kind") not in RERUN_KINDS}
    jobs = [t for t in tasks if t["id"] not in done]
    print(f"{len(jobs)} tasks to sample, {len(done)} already done", file=sys.stderr)
    wlock = threading.Lock()

    def job(task):
        started = {}
        try:
            rec = sampler.task(task, started)
        except E.ConfigError as e:
            with sampler.lock:
                sampler.abort = sampler.abort or str(e)[:300]
            return
        except Exception as e:  # one task's failure never stops the others
            kind = "provider" if isinstance(e, E.ProviderError) else "crash" if started else "setup"
            print(f"{task['id']} {kind} failure: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr, flush=True)
            rec = {
                "task_id": task["id"],
                "run": sampler.signature,
                "task_fingerprint": RE.task_fingerprint(task),
                "adapter": sampler.adapter.family,
                "error": f"{type(e).__name__}: {str(e)[:300]}",
                "error_kind": kind,
                "groups": [],
            }
        if rec is None:
            return
        with wlock:
            RE.write_record(groups_path, rec)
        per_turn = " ".join(
            f"t{g['turn']}={[None if r is None else round(r, 2) for r in g['rewards']]}"
            for g in rec.get("groups") or []
        )
        print(
            f"{task['id']} {per_turn} bait={rec.get('bait_families')} err={rec.get('error_kind')} "
            f"{rec.get('seconds')}s",
            file=sys.stderr,
            flush=True,
        )

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(job, jobs))

    records = list(
        RE.latest([dict(r, seed=0) for r in RE.load_episodes(groups_path, sampler.signature)], wanted).values()
    )
    counts = build_rows(
        records, sampler.adapter, Path(str(out) + ".rows.jsonl"), args.keep_noncanonical, args.min_group
    )
    summary = summarize(records, counts)
    summary.update(
        n_tasks=len(tasks),
        missing=len(tasks) - len(records),
        aborted=sampler.abort,
        workers=args.workers,
        signature=sampler.signature,
    )
    Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "signature"}), file=sys.stderr)
    if sampler.abort:
        raise SystemExit(2)


def make_client(args):
    return SF.make_client(args)


if __name__ == "__main__":
    main()
