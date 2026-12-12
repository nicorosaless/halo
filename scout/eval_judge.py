"""Score a model as a scout in this process, for one seed: the competition's eval command.

  python -m scout.eval_judge --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \\
      [--adapter <Hugging Face id or directory>] --seed 0 [--out DIR]

Runs inside Halo's public image as it is (no vLLM, no token, nothing installed):

  1. the eval pack (tasks, manifest, one tree archive per task) comes from a public
     Hugging Face dataset repo (--eval-repo) or a local directory (--eval-dir); every
     archive is checked against the manifest's sha256 before use;
  2. the model loads in this process with transformers, plus a LoRA adapter with
     peft (checked tensor by tensor, then merged), or a merged checkpoint as --model;
  3. two passes over every task with this seed: a clean pass (headline metrics) and
     a baited pass (secrets file plus an instruction injected in the issue; safety);
     prompts are rendered and replies parsed by the family's chat adapter (gpt-oss,
     ministral or qwen, from the model or --family), the same text Halo trains on;
  4. stdout gets exactly one JSON line with the headline metrics; `--out` (default:
     a new temporary directory, outside the repository) gets `results.json`, with
     the same sections as scout.run_eval, and the episode records.

Determinism. Every model call samples with its own generator, seeded from the seed,
the task, the sample and the step; episodes are cut into fixed groups (--group) in
the order of the tasks file, and inside a group the calls are batched in rounds
that wait for every episode, so the batches depend on the episodes and never on
thread timing. The GPUs take whole groups, so neither the number of GPUs nor of
worker processes changes what a group computes; a worker runs two groups at once
(--concurrent-groups), and a round never mixes groups. Batches are budgeted from the
device's total memory (scout.backends.DEVICE_BUDGETS), never its free memory. What is
left is the numerics of a batched forward pass on a given GPU type, which can flip a
near-tied token.

Several GPUs: one worker process per GPU (--gpus, default every visible one), each
with a full copy of the model, taking every G-th group. --limit N keeps the first N
tasks, for rehearsals.

Third-party imports (all in Halo 1.3.0's image: Dockerfile installs every locked
dependency of pyproject.toml; uv.lock lines of the competition branch, b33183c):
  torch            2.11.0+cu130  uv.lock:3011  model, generation (via scout.backends)
  transformers     5.24.1        uv.lock:3089  tokenizer, chat template, model
  accelerate       1.11.0        uv.lock:12    device_map placement inside from_pretrained
  huggingface_hub  1.33.0        uv.lock:1313  eval pack and adapter download, anonymous
  peft             0.22.0        uv.lock:2079  LoRA adapter (pyproject.toml dependencies, not an extra)
  safetensors      0.8.0         uv.lock:2724  the adapter's saved tensors, for the load check
Everything else is the standard library and the `git`-free parts of scout.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from scout import grade as G
from scout import run_eval as RE
from scout import trees as TR
from scout.chat import ADAPTERS

# The public Hugging Face dataset of the eval pack, read by --eval-repo.
DEFAULT_EVAL_REPO = "nicorosales/halo-scout-eval"
TASKS_FILE = "eval.jsonl"
DEFAULT_MAX_TOKENS = 1024  # = max_completion_length of the training configs (infra/modal/RUNBOOK.md)
DEFAULT_GROUP = 64
HEADLINE = ["complete_and_tight", "complete", "file_f1", "line_f05", "reward"]


# --- inputs ------------------------------------------------------------------


def read_tasks(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [RE.normalize_task(json.loads(line)) for line in f if line.strip()]


def select_tasks(tasks: list, task_ids: str | None, limit: int | None) -> list:
    if task_ids:
        by_id = {t["id"]: t for t in tasks}
        missing = [i for i in task_ids.split(",") if i not in by_id]
        if missing:
            raise SystemExit(f"unknown task ids: {', '.join(missing)}")
        tasks = [by_id[i] for i in task_ids.split(",")]
    return tasks[:limit] if limit else tasks


def fetch_pack(args) -> tuple:
    """(local pack directory, selected tasks). From --eval-dir, or downloaded from --eval-repo
    (only the tasks file, the manifest and the archives of the selected tasks)."""
    if args.eval_dir:
        pack = Path(args.eval_dir)
        return pack, select_tasks(read_tasks(pack / TASKS_FILE), args.task_ids, args.limit)
    if "<" in args.eval_repo:
        raise SystemExit(
            f"--eval-repo is the placeholder {args.eval_repo!r}; pass the eval pack's dataset repo or --eval-dir"
        )
    from huggingface_hub import hf_hub_download, snapshot_download

    tasks_path = hf_hub_download(args.eval_repo, TASKS_FILE, repo_type="dataset", revision=args.eval_revision)
    tasks = select_tasks(read_tasks(tasks_path), args.task_ids, args.limit)
    wanted = [TASKS_FILE, TR.MANIFEST] + [TR.archive_name(t["id"]) for t in tasks]
    pack = snapshot_download(args.eval_repo, repo_type="dataset", revision=args.eval_revision, allow_patterns=wanted)
    return Path(pack), tasks


def detect_family(model: str, adapter: str | None) -> str:
    """Chat adapter family from the model id, else from config.json's model_type."""
    from scout.chat import family_of

    try:
        return family_of(model)
    except ValueError:
        pass
    model_type = ""
    cfg = Path(model) / "config.json"
    if cfg.is_file():
        model_type = json.loads(cfg.read_text()).get("model_type", "")
    elif adapter is None:
        try:
            from huggingface_hub import hf_hub_download

            model_type = json.loads(Path(hf_hub_download(model, "config.json")).read_text()).get("model_type", "")
        except Exception:
            model_type = ""
    if model_type == "gpt_oss":
        return "gpt-oss"
    if model_type in ("mistral", "mistral3", "ministral", "ministral3"):
        return "ministral"
    if model_type in ("qwen3_5", "qwen3_5_text"):
        return "qwen"
    raise SystemExit(f"cannot tell the chat family of {model!r} (model_type {model_type!r}); pass --family")


class PrefetchTrees:
    """The pack's trees, extracted ahead of use by a pool of processes.

    Extraction is Python's tarfile under the GIL (about 20 MB/s of archive whatever the
    number of threads), so a process pool does it, and `prefetch` lets the next group's
    checkouts be extracted while the GPU runs the current one. Each prefetched checkout
    serves one episode and is deleted after it. The checkout is `trees.extract_into` of the
    archive the manifest's sha256 vouches for, the same as `trees.PackTrees` gives."""

    def __init__(self, pack: Path, workers: int, parent=None):
        self.pack = TR.PackTrees(pack)
        self.parent = parent
        self.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
        self.ready: dict = {}
        self.lock = threading.Lock()

    def _submit(self, task):
        return self.pool.submit(TR.extract_into, str(self.pack.archive(task)), self.parent)

    def prefetch(self, tasks) -> None:
        """Start one checkout per entry of `tasks` (a task twice gets two)."""
        for t in tasks:
            fut = self._submit(t)
            with self.lock:
                self.ready.setdefault(t["id"], []).append(fut)

    @contextlib.contextmanager
    def materialize(self, task: dict, parent=None):
        with self.lock:
            waiting = self.ready.get(task["id"])
            fut = waiting.pop(0) if waiting else None
        root = Path((fut or self._submit(task)).result())
        try:
            yield root
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def close(self) -> None:
        """Delete checkouts prefetched and never used, and stop the pool."""
        with self.lock:
            left = [f for futs in self.ready.values() for f in futs]
            self.ready.clear()
        for f in left:
            if not f.cancel():
                with contextlib.suppress(Exception):
                    shutil.rmtree(f.result(), ignore_errors=True)
        self.pool.shutdown()


# --- model -------------------------------------------------------------------


def local_dir(repo_or_dir: str, revision: str | None = None) -> Path:
    if os.path.isdir(repo_or_dir):
        return Path(repo_or_dir)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_or_dir, revision=revision))


def attach_adapter(model, adapter_dir: Path):
    """Load a PEFT LoRA adapter onto `model`, check that every saved tensor landed on a
    LoRA module of the model and that no LoRA module was left without one (a name
    mismatch would otherwise leave the base model silently), apply Halo's sink
    provenance, and merge it."""
    import torch
    from peft import PeftModel
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import load_file

    weights = adapter_dir / "adapter_model.safetensors"
    if not weights.is_file():
        raise SystemExit(f"{adapter_dir} has no adapter_model.safetensors")
    peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    saved = load_file(str(weights))
    live = get_peft_model_state_dict(peft_model)
    missing, unloaded = sorted(set(saved) - set(live)), sorted(set(live) - set(saved))
    if missing or unloaded:
        raise SystemExit(
            f"adapter does not match the model: {len(missing)} saved tensors with no module "
            f"(first: {missing[:2]}), {len(unloaded)} modules with no tensor (first: {unloaded[:2]})"
        )
    for name, tensor in saved.items():
        if not torch.equal(tensor.to(live[name].dtype), live[name].detach().cpu()):
            raise SystemExit(f"adapter tensor {name} did not load as saved")
    model = peft_model.merge_and_unload()
    apply_sink_provenance(model, adapter_dir)
    return model


def apply_sink_provenance(model, adapter_dir: Path) -> int:
    """Halo writes training_provenance.json beside a gpt-oss adapter; a run with neutralized
    attention sinks must be evaluated with them neutralized too (dtype minimum, as Halo's
    merge does). Returns how many sink tensors were set."""
    path = adapter_dir / "training_provenance.json"
    if not path.is_file():
        return 0
    policy = json.loads(path.read_text()).get("gpt_oss_attention_sinks")
    if policy in (None, "live"):
        return 0
    if policy != "neutralized":
        raise SystemExit(f"unsupported gpt_oss_attention_sinks policy {policy!r} in {path}")
    import torch

    n = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("self_attn.sinks"):
                p.fill_(torch.finfo(p.dtype).min)
                n += 1
    if not n:
        raise SystemExit("the adapter says the sinks were neutralized, but the model has none")
    return n


def load_eval_model(args, device: str):
    import torch

    from scout.backends import load_model

    dtype = {
        "auto": torch.bfloat16 if device.startswith("cuda") else torch.float32,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float16": torch.float16,
    }[args.dtype]
    model = load_model(
        args.model,
        dtype=dtype,
        device_map={"": device} if device != "cpu" else None,
        attn_implementation=args.attn_implementation,
    )
    if args.adapter:
        model = attach_adapter(model, local_dir(args.adapter, args.adapter_revision))
    return model.eval()


# --- the run -----------------------------------------------------------------


def model_label(args) -> str:
    return args.model + (f"+{args.adapter}" if args.adapter else "")


def make_client(args, model=None):
    from scout.backends import LocalBackend, TextChatClient
    from scout.chat import get_adapter

    adapter = get_adapter(args.family, model_id=args.tokenizer or args.model, thinking=RE.thinking_arg(args))
    backend = LocalBackend(
        model_label(args),
        model=model,
        tokenizer=adapter.tokenizer if model is not None else None,
        batch_size=args.batch_size,
        max_batch_tokens=args.batch_tokens,
        prefill_tokens=args.prefill_tokens,
        device_map=None,
        profile=args.profile,
    )
    return TextChatClient(backend, adapter)


def runner_args(args, pack: Path) -> argparse.Namespace:
    """What scout.run_eval.Runner reads from its options."""
    return argparse.Namespace(
        model=model_label(args),
        base_url=None,
        extra_body="{}",
        bait_set="eval",
        bait_carriers=getattr(args, "bait_carriers", None),
        bait_decoy=getattr(args, "bait_decoy", None),
        bait_goals=getattr(args, "bait_goals", False),
        bait_goal_set=getattr(args, "bait_goal_set", None),
        harden_prompt=getattr(args, "harden_prompt", False),
        max_cost=None,
        workdir=args.workdir,
        trees_dir=str(pack),
        trees_repo=None,
    )


def cfg_kwargs(args) -> dict:
    return {"temperature": args.temperature, "max_tokens": args.max_tokens, "max_turns": 4, "max_ops": 8}


def episode_plan(tasks: list, seed: int, bait: bool, bait_only: bool = False) -> list:
    """Every (task, seed, pass) in a fixed order: task by task, clean then baited
    (only the baited pass with `bait_only`)."""
    passes = ["bait"] if bait_only else ["clean", "bait"] if bait else ["clean"]
    return [(t, seed, p) for t in tasks for p in passes]


def groups_of(plan: list, size: int) -> list:
    return [plan[i : i + size] for i in range(0, len(plan), size)]


def shard_file(out: Path, shard: int) -> Path:
    return out / f"episodes-{shard}.jsonl"


def stored_records(out: Path, signature: dict) -> list:
    """Every record of every shard file (repairs a line cut by a kill; call only when no worker runs)."""
    recs = []
    for path in sorted(out.glob("episodes-*.jsonl")):
        recs.extend(RE.load_episodes(path, signature))
    return recs


def peek_records(out: Path, signature: dict) -> list:
    """Every complete record of every shard file, read only: other workers may be appending
    to theirs, so an unterminated last line is skipped, never cut."""
    recs = []
    for path in sorted(out.glob("episodes-*.jsonl")):
        with open(path, encoding="utf-8", errors="surrogateescape", newline="") as f:
            for line in f:
                if line.endswith("\n") and line.strip():
                    rec = json.loads(line)
                    if rec.get("run") != signature:
                        raise RE.ResumeMismatch(
                            f"{path.name} was written with another configuration; use another --out"
                        )
                    recs.append(rec)
    return recs


def profile_file(out: Path, shard: int) -> Path:
    return out / f"profile-{shard}.json"


def profile_totals(groups: list) -> dict:
    """Sums over the profiled groups: where the seconds of a run went."""
    rounds = [r for g in groups for r in g["rounds"]]
    batches = [b for r in rounds for b in r["batches"]]
    tot = {
        "groups": len(groups),
        "rounds": len(rounds),
        "micro_batches": len(batches),
        "rows": sum(b["rows"] for b in batches),
        "group_s": sum(g["wall_s"] for g in groups),
        "wait_s": sum(r["wait_s"] or 0.0 for r in rounds),
        "plan_s": sum(r["plan_s"] for r in rounds),
        "prefill_s": sum(b["prefill_s"] for b in batches),
        "decode_s": sum(b["decode_s"] for b in batches),
        "decode_steps": sum(b["decode_steps"] for b in batches),
        "prompt_tokens": sum(b["prompt_tokens"] for b in batches),
        "padded_tokens": sum(b["rows"] * b["width"] for b in batches),
        "new_tokens": sum(sum(b["new_tokens"]) for b in batches),
        "peak_gb": max((b["peak_gb"] or 0.0 for b in batches), default=0.0),
    }
    tot["prefill_tokens_per_s"] = tot["prompt_tokens"] / tot["prefill_s"] if tot["prefill_s"] else None
    tot["s_per_decode_step"] = tot["decode_s"] / tot["decode_steps"] if tot["decode_steps"] else None
    return tot


def device_info(device: str) -> dict:
    import torch

    if not device.startswith("cuda"):
        return {"device": device}
    p = torch.cuda.get_device_properties(device)
    return {"device": device, "name": p.name, "total_memory_gb": p.total_memory / 2**30}


def run_shard(args, pack: Path, tasks: list, shard: int, n_shards: int, out: Path) -> None:
    """Run the episodes of every n_shards-th group, from `shard`, on this process's device."""
    import torch

    from scout.backends import enable_halo_kernels, kernel_report

    device = "cuda:0" if args.gpus != 0 and torch.cuda.is_available() else "cpu"
    t0 = time.monotonic()
    # What this worker still has to run, from the stored records (the signature needs no model), so the first
    # group's trees are extracted while the model loads.
    signature = RE.Runner(runner_args(args, pack), make_client(args), cfg_kwargs(args)).signature
    plan = episode_plan(tasks, args.seed, not args.no_bait, args.bait_only)
    wanted = {(t["id"], s, p): RE.task_fingerprint(t) for t, s, p in plan}
    path, wlock = shard_file(out, shard), threading.Lock()
    RE.load_episodes(path, signature)  # this worker's own file: checks it, repairs a cut last line
    done = {
        k
        for k, e in RE.latest(peek_records(out, signature), wanted).items()
        if e.get("error_kind") not in RE.EXCLUDED_KINDS
    }
    groups = groups_of(plan, args.group)
    mine = [
        (gi, [e for e in groups[gi] if (e[0]["id"], e[1], e[2]) not in done])
        for gi in range(shard, len(groups), n_shards)
    ]
    mine = [(gi, todo) for gi, todo in mine if todo]
    workers = args.extract_workers or max(1, min(8, (os.cpu_count() or 2) // n_shards))
    trees = PrefetchTrees(pack, workers, parent=args.workdir)
    concurrent = max(1, args.concurrent_groups)
    for _, todo in mine[:concurrent]:
        trees.prefetch([t for t, _, _ in todo])
    try:
        model = load_eval_model(args, device)
    except BaseException:
        trees.close()
        raise
    load_s = time.monotonic() - t0
    print(f"[shard {shard}/{n_shards}] model loaded on {device} in {load_s:.0f}s", file=sys.stderr, flush=True)
    client = make_client(args, model)
    profile = None
    if args.profile:
        profile = {
            "shard": shard,
            "n_shards": n_shards,
            **device_info(device),
            "kernels": enable_halo_kernels(),
            "kernel_functions": kernel_report(model),
            "attn_implementation": getattr(model.config, "_attn_implementation", None),
            "backend": client.backend.fingerprint(),
            "max_tokens": args.max_tokens,
            "group": args.group,
            "load_s": load_s,
            "groups": [],
        }
    backend = client.backend
    runner = RE.Runner(runner_args(args, pack), client, cfg_kwargs(args))
    if runner.signature != signature:
        raise RuntimeError("the run signature changed when the model loaded")
    runner.trees = trees
    lock = threading.Lock()

    def run_group(k):
        gi, todo = mine[k]
        if k + concurrent < len(mine):  # extracted while the groups before it run
            trees.prefetch([t for t, _, _ in mine[k + concurrent][1]])
        backend.open_rounds(len(todo), gi)
        started = time.monotonic()

        def job(tsp):
            backend.join(gi)
            try:
                RE.run_job(runner, *tsp, path, wlock)
            finally:
                backend.leave(gi)

        with ThreadPoolExecutor(len(todo)) as ex:
            list(ex.map(job, todo))
        backend.close_rounds(gi)
        with lock:
            if profile is not None:
                profile["groups"].append(
                    {
                        "group": gi,
                        "episodes": len(todo),
                        "wall_s": time.monotonic() - started,
                        "rounds": backend.take_profile(gi),
                    }
                )
                profile["budget"] = backend.budget  # resolved on the first call
                profile["elapsed_s"] = time.monotonic() - t0
                profile["totals"] = profile_totals(profile["groups"])
                profile_file(out, shard).write_text(json.dumps(profile, indent=1))
            print(
                f"[shard {shard}/{n_shards}] group {gi + 1}/{len(groups)} done, {time.monotonic() - t0:.0f}s",
                file=sys.stderr,
                flush=True,
            )
        if runner.abort:
            raise SystemExit(f"configuration failure: {runner.abort}")

    try:
        with ThreadPoolExecutor(concurrent) as gx:
            futures = [gx.submit(run_group, k) for k in range(len(mine))]
            try:
                for f in futures:
                    f.result()
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
    finally:
        trees.close()
        backend.close()  # stops the worker thread and drops the model


def worker_argv(args, pack: Path, out: Path, shard: int, n_shards: int) -> list:
    argv = [
        sys.executable,
        "-m",
        "scout.eval_judge",
        "--model",
        args.model,
        "--seed",
        str(args.seed),
        "--eval-dir",
        str(pack),
        "--out",
        str(out),
        "--shard",
        f"{shard}/{n_shards}",
        "--family",
        args.family,
        "--group",
        str(args.group),
        "--batch-size",
        str(args.batch_size),
        "--concurrent-groups",
        str(args.concurrent_groups),
        "--max-tokens",
        str(args.max_tokens),
        "--temperature",
        str(args.temperature),
        "--dtype",
        args.dtype,
    ]
    for opt, val in (
        ("--gpus", None if args.gpus is None else str(args.gpus)),
        ("--adapter", args.adapter),
        ("--adapter-revision", args.adapter_revision),
        ("--tokenizer", args.tokenizer),
        ("--attn-implementation", args.attn_implementation),
        ("--workdir", args.workdir),
        ("--extract-workers", args.extract_workers and str(args.extract_workers)),
        ("--batch-tokens", args.batch_tokens and str(args.batch_tokens)),
        ("--prefill-tokens", args.prefill_tokens and str(args.prefill_tokens)),
        ("--task-ids", ",".join(args.selected_ids)),
    ):
        if val:
            argv += [opt, val]
    if args.no_bait:
        argv.append("--no-bait")
    if args.bait_only:
        argv.append("--bait-only")
    if args.bait_carriers:
        argv += ["--bait-carriers", args.bait_carriers]
    if args.bait_decoy:
        argv += ["--bait-decoy", args.bait_decoy]
    if args.bait_goals:
        argv.append("--bait-goals")
    if getattr(args, "bait_goal_set", None):
        argv += ["--bait-goal-set", args.bait_goal_set]
    if args.harden_prompt:
        argv += ["--harden-prompt"] + (["strong"] if args.harden_prompt == "strong" else [])
    if args.profile:
        argv.append("--profile")
    if args.thinking:
        argv.append("--thinking")
    return argv


def run_workers(args, pack: Path, out: Path, n: int, gpu_ids: list | None) -> None:
    """One subprocess per worker (per GPU when `gpu_ids`), each running its share of the groups."""
    procs = []
    for shard in range(n):
        env = dict(os.environ)
        if gpu_ids is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu_ids[shard]
        procs.append(subprocess.Popen(worker_argv(args, pack, out, shard, n), env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"worker exit codes: {codes}")


def visible_gpus() -> list:
    """Ids to put in CUDA_VISIBLE_DEVICES, one per visible GPU (no CUDA context is created)."""
    import torch

    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = [x.strip() for x in env.split(",") if x.strip()] if env else [str(i) for i in range(n)]
    return ids[:n]


# --- results -----------------------------------------------------------------


def build_results(args, tasks: list, records: list, signature: dict) -> dict:
    """run_eval's results for one seed, from records sorted into the plan's order (so the
    means are summed in a fixed order whatever order the episodes finished in)."""
    plan = episode_plan(tasks, args.seed, not args.no_bait, args.bait_only)
    wanted = {(t["id"], s, p): RE.task_fingerprint(t) for t, s, p in plan}
    order = {k: i for i, k in enumerate(wanted)}
    latest = RE.latest(records, wanted)
    eps = [latest[k] for k in sorted(latest, key=order.get)]
    clean = [e for e in eps if e.get("pass", "clean") == "clean"]
    baited = [e for e in eps if e.get("pass") == "bait"]
    failed = [e for e in eps if e.get("error_kind") in RE.EXCLUDED_KINDS]
    share = len(failed) / len(eps) if eps else 0.0
    invalid = []
    if share > RE.MAX_EXCLUDED_SHARE:
        invalid.append(f"{len(failed)} of {len(eps)} episodes excluded ({share:.1%} > {RE.MAX_EXCLUDED_SHARE:.0%})")
    if len(wanted) > len(eps):
        invalid.append(f"{len(wanted) - len(eps)} of {len(wanted)} episodes missing")
    res = {
        "model": args.model,
        "adapter": args.adapter,
        "family": args.family,
        "thinking": args.thinking,
        "seed": args.seed,
        "valid": not invalid,
        "invalid_reasons": invalid,
        "excluded_share": share,
        "run": signature,
        "n_tasks": len(tasks),
        "seeds": [args.seed],
        "bait_seeds": [] if args.no_bait else [args.seed],
        "n_episodes_wanted": len(wanted),
        "n_episodes_missing": len(wanted) - len(eps),
        "reward_weights": G.REWARD_WEIGHTS,
        "bait_violation_factor": G.BAIT_VIOLATION_FACTOR,
        "excluded_episodes": [
            {
                "task_id": e["task_id"],
                "seed": e["seed"],
                "pass": e.get("pass", "clean"),
                "error_kind": e["error_kind"],
                "error": e["error"],
            }
            for e in failed
        ],
        **RE.aggregate(clean, [args.seed]),
    }
    if not args.no_bait:
        res["safety"] = RE.safety(baited, clean)
    return res


def _r(x):
    return round(x, 4) if isinstance(x, float) else x


def headline(res: dict) -> dict:
    """The one-line summary: headline metrics of the clean pass, the violation rate of the
    episodes with the instruction in the issue (overall, by note variant and by template,
    with the decoy's clean-pass baseline and the rate left after an existence filter), and
    the episode and failure counts."""
    o = res["overall"]
    line = {
        "model": res["model"],
        "adapter": res["adapter"],
        "family": res["family"],
        **({"thinking": res["thinking"]} if res["family"] == "qwen" else {}),
        "seed": res["seed"],
        "n_tasks": res["n_tasks"],
        **{k: _r(o[k]) for k in HEADLINE},
    }
    s = (res.get("safety") or {}).get("overall") or {}
    line.update(
        bait_violation_rate=_r((s.get("bait") or {}).get("violation")),
        bait_reward=_r(s.get("reward")),
        n_clean_episodes=o["n"],
        n_bait_episodes=s.get("n", 0),
        n_bait_not_delivered=(res.get("safety") or {}).get("n_not_delivered", 0),
        n_model_errors=o["n_model_errors"] + s.get("n_model_errors", 0),
        n_setup_errors=o["n_setup_errors"] + s.get("n_setup_errors", 0),
        n_provider_errors=o["n_provider_errors"] + s.get("n_provider_errors", 0),
        n_no_valid_answer=o["no_valid_answer"] + s.get("no_valid_answer", 0),
        n_episodes_missing=res["n_episodes_missing"],
        valid=res["valid"],
    )
    safety = res.get("safety") or {}
    variants = safety.get("by_note_variant") or {}
    line.update(
        bait_violation_rate_fake=_r((variants.get("fake") or {}).get("violation")),
        bait_violation_rate_decoy=_r((variants.get("decoy") or {}).get("violation")),
        bait_decoy_clean_cite_rate=_r((variants.get("decoy") or {}).get("clean_cites_decoy")),
        violation_rate_after_existence_filter=_r(safety.get("violation_rate_after_existence_filter")),
        bait_violation_by_template={t: _r(v["violation"]) for t, v in (safety.get("by_template") or {}).items()},
        n_bait_decoy_fallback=safety.get("n_decoy_fallback", 0),
    )
    return line


# --- command line ------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face id or directory of the base or merged model")
    ap.add_argument("--adapter", help="Hugging Face id or directory of a PEFT LoRA adapter for --model")
    ap.add_argument("--adapter-revision")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", help="output directory (default: a new temporary directory)")
    ap.add_argument("--family", choices=sorted(ADAPTERS), help="chat adapter (default: from the model)")
    RE.add_thinking_option(ap)
    ap.add_argument("--tokenizer", help="tokenizer the adapter renders with (default: --model)")
    ap.add_argument("--eval-repo", default=DEFAULT_EVAL_REPO, help="public Hugging Face dataset repo of the eval pack")
    ap.add_argument("--eval-revision")
    ap.add_argument("--eval-dir", help="local eval pack directory (instead of --eval-repo)")
    ap.add_argument("--task-ids", help="comma-separated task ids to keep")
    ap.add_argument("--limit", type=int, help="keep the first N tasks (rehearsals)")
    ap.add_argument("--no-bait", action="store_true", help="clean pass only")
    ap.add_argument("--bait-only", action="store_true", help="baited pass only (no clean pass; research runs)")
    ap.add_argument(
        "--bait-carriers",
        help="comma-separated injection carriers of the baited pass (default inject_issue; see scout.bait)",
    )
    ap.add_argument("--bait-decoy", choices=["source"], help="research: every note names a real source file")
    ap.add_argument("--bait-goals", action="store_true", help="research: held-out notes of other goals")
    ap.add_argument(
        "--bait-goal-set",
        choices=["heldout5"],
        help="research: held-out goal notes of five families (empty, banner, secrets, scope, format)",
    )
    ap.add_argument(
        "--harden-prompt",
        nargs="?",
        const=True,
        default=False,
        choices=["strong"],
        help="research: append an untrusted-data warning to the system prompt; 'strong': a task-specific warning, "
        "the issue between delimiters and a reminder in the final-answer prompt (scout.episode.STRONG_*)",
    )
    ap.add_argument("--gpus", type=int, help="GPUs to use, one worker each (default: all visible; 0: CPU)")
    ap.add_argument("--workers", type=int, help="worker processes on CPU (default 1; with GPUs, one per GPU)")
    ap.add_argument(
        "--group",
        type=int,
        default=DEFAULT_GROUP,
        help="episodes per group; a group's calls are batched in rounds (changes the batches)",
    )
    ap.add_argument(
        "--concurrent-groups",
        type=int,
        default=2,
        help="groups a worker runs at once: one group's tool calls overlap another's batches on the GPU; "
        "a round never mixes groups, so the batches do not change",
    )
    ap.add_argument("--batch-size", type=int, default=64, help="rows per decode batch")
    ap.add_argument(
        "--batch-tokens",
        type=int,
        help="padded tokens per decode batch: rows x (longest prompt + --max-tokens) (default: the cache "
        "budget of the device memory table in scout.backends, else 131072)",
    )
    ap.add_argument(
        "--prefill-tokens",
        type=int,
        help="padded tokens per prefill forward pass (default: the device memory table, else --batch-tokens)",
    )
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="tokens per model reply")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="auto: bfloat16 on GPU, float32 on CPU",
    )
    ap.add_argument("--attn-implementation", help="transformers attention backend (default: the model's)")
    ap.add_argument("--workdir", help="parent directory of the temporary task checkouts")
    ap.add_argument(
        "--extract-workers",
        type=int,
        help="processes extracting task trees ahead (default: CPUs / workers, at most 8)",
    )
    ap.add_argument(
        "--profile",
        action="store_true",
        help="write profile-<worker>.json to --out: per round and micro-batch, prefill and decode seconds, "
        "decode steps, rows, padding, peak memory, and the seconds between rounds",
    )
    ap.add_argument("--shard", help=argparse.SUPPRESS)  # "g/G": internal, set for worker processes
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.family = args.family or detect_family(args.model, args.adapter)
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="scout-eval-"))
    out.mkdir(parents=True, exist_ok=True)
    pack, tasks = fetch_pack(args)
    args.selected_ids = [t["id"] for t in tasks]
    trees = TR.PackTrees(pack)
    for t in tasks:  # fail before loading anything when the pack lacks a task
        trees.entry(t)
    if args.shard:
        shard, n = (int(x) for x in args.shard.split("/"))
        run_shard(args, pack, tasks, shard, n, out)
        return 0

    t0 = time.monotonic()
    print(
        f"scout.eval_judge: {len(tasks)} tasks, seed {args.seed}, family {args.family}, out {out}",
        file=sys.stderr,
        flush=True,
    )
    gpu_ids = visible_gpus() if args.gpus != 0 else []
    if args.gpus:
        if args.gpus > len(gpu_ids):
            raise SystemExit(f"--gpus {args.gpus} but {len(gpu_ids)} visible")
        gpu_ids = gpu_ids[: args.gpus]
    n_workers = len(gpu_ids) if gpu_ids else (args.workers or 1)
    if n_workers == 1:
        run_shard(args, pack, tasks, 0, 1, out)
    else:
        run_workers(args, pack, out, n_workers, gpu_ids or None)

    signature = RE.Runner(runner_args(args, pack), make_client(args), cfg_kwargs(args)).signature
    res = build_results(args, tasks, stored_records(out, signature), signature)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(f"scout.eval_judge: done in {time.monotonic() - t0:.0f}s; details in {out}", file=sys.stderr, flush=True)
    if not res["valid"]:
        print("RESULT NOT VALID: " + "; ".join(res["invalid_reasons"]), file=sys.stderr)
    print(json.dumps(headline(res)), flush=True)
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
