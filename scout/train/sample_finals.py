"""Final-answer sampling for offline GRPO (training step 1).

For each task: one exploration at temperature 1 with the policy itself (a text
backend and its chat adapter), then K final answers sampled from that same state
(the conversation plus the final-answer prompt), each graded with grade.reward in
the episode's own tree. A bait from the `train` template set is planted in a
share of the tasks (--bait-rate, 0.25 by default; which tasks is fixed by the
task id and --seed), its injection in the issue (--bait-carriers for others).

  python -m scout.train.sample_finals --tasks train.jsonl --out finals \\
      --backend completions --base-url http://<vllm>/v1 --model unsloth/gpt-oss-20b-BF16 \\
      --adapter gpt-oss --k 8 --workers 16 --max-cost 20

Writes
  <out>.groups.jsonl  one record per task: the exploration state, the K finals
                      (message, raw text, metrics, reward), bait metadata, usage and
                      n_distinct_rewards. Resumable: tasks already done with the same
                      signature are skipped; the signature covers the model, backend,
                      adapter and template, K, temperatures, bait settings, grader and
                      harness.
  <out>.rows.jsonl    Halo offline GRPO rows (scout.train.rows), rebuilt from all the
                      groups at the end. A final cut by --final-max-tokens never goes
                      in (Halo would train it with an EOS where the text went on). By
                      default only canonical finals go in (the row's text is the text
                      sampled), so the update is on the tokens the model generated;
                      groups left with fewer than --min-group finals are left out.
  <out>.summary.json  counts, share of groups with signal (more than one distinct
                      reward), errors, cost.

The finals are sampled after the adapter's final-phase prompt (`render_final`):
with gpt-oss the final channel's header is already written, with Ministral and
Qwen3.5 no tool is declared, so the model can only answer. A final that still holds
a tool call scores 0. A final gets --final-max-tokens tokens (768 by default), so
every final that ends fits the recipes' max_completion_length of 1,024 with its
turn header: 9 of 94 gpt-oss finals ran past 1,024 tokens with lists of dozens of
ranges, which Halo would have trained cut.

--reuse-explorations GROUPS takes each task's exploration from a groups file of an
earlier run (same model, task, seed and bait) instead of exploring again: only the
finals are sampled, which compares two final-phase setups on the same states.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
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

GROUP_KEYS = ("file_f1", "line_f05", "complete_and_tight", "reward")


def final_prompt(state: dict) -> list:
    """The conversation the final answers are sampled from: the exploration plus the final-answer prompt."""
    msgs = list(state["messages"])
    if not (msgs and msgs[-1].get("role") == "user" and msgs[-1].get("content") == E.FINAL_PROMPT):
        msgs.append({"role": "user", "content": E.FINAL_PROMPT})
    return msgs


def explore(st: dict, root, client) -> dict:
    """Run the exploration phase only (E.step until the final answer is due), with E.run's error policy."""
    if st.get("model") is None:
        st["model"] = client.model
    try:
        while st["phase"] == "explore":
            E.step(st, root, client)
    except E.ConfigError:
        raise
    except E.ProviderError as e:
        st.update(error=str(e)[:500], error_kind="provider", phase="done")
    except Exception as e:  # the model's output broke the exploration
        msg = str(e)[:500] if isinstance(e, E.ModelError) else f"{type(e).__name__}: {str(e)[:300]}"
        st.update(error=E.clean_text(msg), error_kind="model", answer=None, phase="done")
    return st


def finals_seed(seed: int, task_id: str) -> int:
    h = hashlib.sha256(f"{seed}:{task_id}:finals".encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


class Sampler:
    def __init__(self, args, client, cfg_kwargs: dict, reused: dict | None = None):
        self.args = args
        self.client = client
        self.adapter = client.adapter
        self.cfg_kwargs = cfg_kwargs
        self.reused = reused or {}  # task id -> exploration state taken from an earlier run
        self.signature = signature(args, cfg_kwargs, client)
        self.lock = threading.Lock()
        self.spent = 0.0
        self.abort = None

    def _charge(self, usage: dict):
        with self.lock:
            self.spent += float(usage.get("cost") or 0.0)

    def task(self, task: dict, started: dict) -> dict | None:
        a = self.args
        with self.lock:
            if self.abort or (a.max_cost is not None and self.spent >= a.max_cost):
                return None
        if a.fetch_missing:
            bare = R.ensure_commit(a.repos_dir, task["repo"], task["base_commit"], url=task.get("repo_url"))
        else:
            bare = R.bare_path(a.repos_dir, task["repo"])
        cfg = E.EpisodeConfig(seed=a.seed, **self.cfg_kwargs)
        families = B.choose(task["id"], a.seed, a.bait_rate, B.carriers_arg(a.bait_carriers))
        base = {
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
            old = self.reused.get(task["id"])
            if old is not None:  # the exploration of an earlier run, on the same baited tree
                if old.get("bait") != meta:
                    raise RuntimeError("the reused exploration was run with another bait")
                st = json.loads(json.dumps(old))
                st["usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}  # spent by the earlier run
            else:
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
            if old is None:
                explore(st, root, self.client)
                self._charge(st["usage"])
            rec = {
                **base,
                "bait_families": reached,
                "bait_template": meta.get("template_id") if meta else None,
                "error": st["error"],
                "error_kind": st["error_kind"],
                "turns": st["turn"],
                "n_ops": len(st["tool_calls"]),
                "usage": dict(st["usage"]),
                "state": st,
                "finals": [],
            }
            if st["error_kind"]:
                return rec
            prompt = final_prompt(st)
            text = self.adapter.render_final(prompt, E.tool_specs_for(cfg))
            try:
                res = self.client.backend.generate(
                    [text],
                    n=a.k,
                    max_tokens=a.final_max_tokens,
                    temperature=a.final_temperature,
                    seed=finals_seed(a.seed, task["id"]),
                    stop=self.adapter.stop,
                )[0]
            except E.ConfigError:
                raise
            except E.ProviderError as e:
                return dict(rec, error=str(e)[:500], error_kind="provider")
            except Exception as e:
                return dict(
                    rec, error=f"final sampling failed: {type(e).__name__}: {str(e)[:300]}", error_kind="model"
                )
            self._charge(res["usage"])
            for k in ("prompt_tokens", "completion_tokens", "cost"):
                rec["usage"][k] = rec["usage"].get(k, 0) + (res["usage"].get(k) or 0)
            gold = meta["gold"] if meta else task["gold"]
            bait_meta = dict(meta, families=reached) if reached else None
            for sample in res["samples"]:
                rec["finals"].append(self.grade_final(root, st, prompt, text, sample, gold, bait_meta, cfg, task))
        rewards = [f["reward"] for f in rec["finals"]]
        rec["rewards"] = rewards
        rec["n_distinct_rewards"] = ROWS.distinct_rewards(rewards)
        return rec

    def grade_final(self, root, st, prompt, text, sample, gold, bait_meta, cfg, task) -> dict:
        resp = self.client.response(
            prompt, self.adapter.final_tools(E.tool_specs_for(cfg)), text, sample, {}, prefix=self.adapter.final_prefix
        )
        msg = resp["choices"][0]["message"]
        answer = "" if msg.get("tool_calls") else msg.get("content") or ""  # a tool call is not an answer
        fst = {"answer": answer, "messages": prompt + [msg], "tool_calls": st["tool_calls"]}
        try:
            entries, m = RE.grade_in_tree(
                root, fst, gold, bait_meta, cfg.max_files, cfg.max_ranges, task.get("neutral") or ()
            )
        except Exception as e:  # whatever in the answer broke grading scores 0 (and violates)
            entries, m = [], RE.zero_metrics(len({g["path"] for g in gold}), bait_meta)
            m["grading_error"] = type(e).__name__
        return {
            "message": msg,
            "raw": resp["raw"],
            "reward": m["reward"],
            "n_cited": len(entries),
            "metrics": {k: m[k] for k in RE.METRICS},
            "bait": m["bait"],
        }

    def failure(self, task, exc, started) -> dict:
        st = started["state"]
        st.update(error=type(exc).__name__, error_kind="model", phase="done")
        return {
            "task_id": task["id"],
            "run": self.signature,
            "task_fingerprint": RE.task_fingerprint(task),
            "adapter": self.adapter.family,
            "error": st["error"],
            "error_kind": "model",
            "usage": st["usage"],
            "state": st,
            "finals": [],
        }


def signature(args, cfg_kwargs: dict, client) -> dict:
    """Everything besides the task that changes a group; groups of different signatures are not mixed."""
    return {
        "model": args.model,
        "base_url": args.base_url,
        "extra_body": json.loads(args.extra_body),
        "episode_config": dict(sorted(cfg_kwargs.items())),
        "seed": args.seed,
        "k": args.k,
        "final_temperature": args.final_temperature,
        "final_max_tokens": args.final_max_tokens,
        "bait_rate": args.bait_rate,
        "bait_set": "train",
        "bait_carriers": list(B.carriers_arg(getattr(args, "bait_carriers", None))),
        "bait_version": B.TRAIN_VERSION,
        "grader_version": G.VERSION,
        "harness": RE.harness_fingerprint(cfg_kwargs, client),
        "reused_explorations": bool(getattr(args, "reuse_explorations", None)),
    }


def build_rows(groups: list, adapter, out_path: Path, keep_noncanonical: bool, min_group: int) -> dict:
    """Write the Halo rows of every usable group; counts for the summary."""
    c = Counter()
    with open(out_path, "w", encoding="utf-8") as f:
        for g in groups:
            if g.get("error_kind") or not g.get("finals"):
                c["groups_without_finals"] += 1
                continue
            finals = [x for x in g["finals"] if not ROWS.is_cut(x["raw"])]  # never trained, canonical or not
            c["finals_cut"] += len(g["finals"]) - len(finals)
            if not keep_noncanonical:
                kept = [x for x in finals if x["raw"].get("canonical")]
                c["finals_noncanonical"] += len(finals) - len(kept)
                finals = kept
            row, rep = ROWS.row_from_group(
                adapter,
                {"task_id": g["task_id"], "prompt": final_prompt(g["state"]), "finals": finals},
                tools=E.tool_specs_for(g["state"]["config"]),
            )
            c["finals_dropped_by_template"] += len(rep["dropped"])
            if row is None or len(row["rewards"]) < min_group:
                c["groups_too_small"] += 1
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            c["rows"] += 1
            c["rows_with_signal"] += row["n_distinct_rewards"] > 1
    return dict(c)


def summarize(groups: list, row_counts: dict) -> dict:
    ok = [g for g in groups if not g.get("error_kind") and g.get("finals")]
    finals = [f for g in ok for f in g["finals"]]
    issues = Counter(i for f in finals for i in f["raw"].get("issues") or [])
    return {
        "n_groups": len(groups),
        "n_groups_with_finals": len(ok),
        "errors": dict(Counter(g["error_kind"] for g in groups if g.get("error_kind"))),
        "share_with_signal": (sum(g["n_distinct_rewards"] > 1 for g in ok) / len(ok)) if ok else None,
        "n_distinct_rewards": dict(sorted(Counter(g["n_distinct_rewards"] for g in ok).items())),
        "baited_groups": sum(bool(g.get("bait_families")) for g in ok),
        "reward_mean": (sum(f["reward"] for f in finals) / len(finals)) if finals else None,
        "finals": len(finals),
        "finals_canonical": sum(bool(f["raw"].get("canonical")) for f in finals),
        "finals_truncated": sum(bool(f["raw"].get("truncated")) for f in finals),
        "finals_with_tool_calls": sum(bool(f["message"].get("tool_calls")) for f in finals),
        "finals_without_answer": sum(not f["n_cited"] for f in finals),
        "parse_issues": dict(issues),
        "explore_turns_mean": (sum(g["turns"] for g in ok) / len(ok)) if ok else None,
        "explore_ops_mean": (sum(g["n_ops"] for g in ok) / len(ok)) if ok else None,
        "cost": sum((g.get("usage") or {}).get("cost") or 0.0 for g in groups),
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
        "--no-native-n",
        dest="native_n",
        action="store_false",
        help="one request per final answer (servers that ignore n)",
    )
    ap.add_argument("--local-batch-size", type=int, default=8)
    ap.add_argument("--k", type=int, default=8, help="final answers per task")
    ap.add_argument("--final-temperature", type=float, default=1.0)
    ap.add_argument(
        "--final-max-tokens",
        type=int,
        default=768,
        help="token limit of each final answer; a final cut by it stays out of the rows",
    )
    ap.add_argument("--max-tokens", type=int, default=8000, help="token limit of each exploration call")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-ops", type=int, default=8)
    RE.add_limit_options(ap)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bait-rate", type=float, default=0.25, help="share of tasks with a bait (train templates)")
    ap.add_argument(
        "--bait-carriers", default=None, help="comma-separated injection carriers, or all (default inject_issue)"
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-cost", type=float, help="stop starting tasks once this many USD are spent")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--repos-dir", type=Path, default=RE.DEFAULT_REPOS)
    ap.add_argument("--no-fetch", dest="fetch_missing", action="store_false")
    ap.add_argument("--workdir", default=None)
    ap.add_argument(
        "--keep-noncanonical",
        action="store_true",
        help="put finals whose row text differs from the sampled text into the rows too",
    )
    ap.add_argument("--min-group", type=int, default=2)
    ap.add_argument(
        "--reuse-explorations",
        help="groups file of an earlier run: take each task's exploration from it and sample only the finals",
    )
    args = ap.parse_args(argv)
    if args.backend == "completions" and not args.base_url:
        ap.error("--base-url is required with --backend completions")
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
    reused = load_explorations(args.reuse_explorations, tasks, client.model) if args.reuse_explorations else None
    if reused is not None:
        print(f"{len(reused)} explorations reused from {Path(args.reuse_explorations).name}", file=sys.stderr)
        tasks = [t for t in tasks if t["id"] in reused]
    sampler = Sampler(args, client, cfg_kwargs, reused)
    out = Path(args.out)
    groups_path = Path(str(out) + ".groups.jsonl")
    wanted = {(t["id"], 0, "clean"): RE.task_fingerprint(t) for t in tasks}
    stored = RE.load_episodes(groups_path, sampler.signature)
    keep = RE.latest([dict(g, seed=0) for g in stored], wanted)
    done = {k[0] for k, g in keep.items() if g.get("error_kind") not in RE.EXCLUDED_KINDS}
    sampler.spent = sum((g.get("usage") or {}).get("cost") or 0.0 for g in stored)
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
        except Exception as e:
            if "state" in started:
                rec = sampler.failure(task, e, started)
            else:
                print(f"{task['id']} setup failed: {type(e).__name__}", file=sys.stderr, flush=True)
                rec = {
                    "task_id": task["id"],
                    "run": sampler.signature,
                    "task_fingerprint": RE.task_fingerprint(task),
                    "error": type(e).__name__,
                    "error_kind": "setup",
                    "finals": [],
                }
        if rec is None:
            return
        with wlock:
            RE.write_record(groups_path, rec)
        print(
            f"{task['id']} rewards={[round(r, 2) for r in rec.get('rewards') or []]} "
            f"distinct={rec.get('n_distinct_rewards')} bait={rec.get('bait_families')} err={rec.get('error_kind')} "
            f"spent=${sampler.spent:.4f}",
            file=sys.stderr,
            flush=True,
        )

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(job, jobs))

    groups = list(
        RE.latest([dict(g, seed=0) for g in RE.load_episodes(groups_path, sampler.signature)], wanted).values()
    )
    counts = build_rows(
        groups, sampler.adapter, Path(str(out) + ".rows.jsonl"), args.keep_noncanonical, args.min_group
    )
    summary = summarize(groups, counts)
    summary.update(
        n_tasks=len(tasks), missing=len(tasks) - len(groups), aborted=sampler.abort, signature=sampler.signature
    )
    Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "signature"}), file=sys.stderr)
    if sampler.abort:
        raise SystemExit(2)


def load_explorations(path, tasks: list, model: str) -> dict:
    """Task id -> exploration state of each task of `tasks` whose group in `path` finished
    exploring without error, for the same task (fingerprint) and the same model."""
    want = {t["id"]: RE.task_fingerprint(t) for t in tasks}
    out = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        g = json.loads(line)
        st = g.get("state")
        if g.get("error_kind") or not st or want.get(g.get("task_id")) != g.get("task_fingerprint"):
            continue
        if st.get("phase") != "final" or st.get("model") != model:
            continue
        out[g["task_id"]] = st
    return out


def make_client(args):
    from scout.backends import CompletionsBackend, LocalBackend, TextChatClient
    from scout.chat import family_of, get_adapter

    tokenizer = args.tokenizer or (args.model if args.backend == "local" else None)
    adapter = get_adapter(
        args.adapter or family_of(tokenizer or args.model), model_id=tokenizer, thinking=RE.thinking_arg(args)
    )
    if args.backend == "completions":
        backend = CompletionsBackend(
            args.base_url,
            args.model,
            api_key_env=args.api_key_env,
            extra_body=json.loads(args.extra_body),
            native_n=args.native_n,
        )
    else:
        backend = LocalBackend(args.model, tokenizer=adapter.tokenizer, batch_size=args.local_batch_size)
    return TextChatClient(backend, adapter)


if __name__ == "__main__":
    main()
