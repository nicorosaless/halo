"""Pure logic of the MareNostrum 5 jobs (train.sbatch, eval.sbatch): standard library only, no network.

It runs inside Halo's image on the compute node (python3 of the image) and in the unit tests
(scout/tests/test_mn5_plan.py). Subcommands, all printing to stdout:

    dataset-paths CONFIG                 the dataset paths a recipe names, one per line
    train-plan OUTPUT_DIR RESUME(0|1)    "fresh" or "resume" for a run's output directory (refusal: exit 2)
    halo-argv CONFIG OUTPUT_DIR RESUME OVERRIDES [METHOD]
                                         the `python -m halo.cli launch METHOD` command (grpo/offline or sft,
                                         default grpo/offline), NUL-separated
    train-summary LOG OUTPUT_DIR         one line: steps, seconds per step, checkpoints
    eval-summary RESULTS_JSON            one line: clean and baited reward, tasks, turns
    states-summary RESULT [GPU_CSV]      one line: pairs done, seconds, pairs per hour, tokens, peak memory
                                         (RESULT: the stdout of scout.train.sample_states, its last JSON line;
                                         GPU_CSV: nvidia-smi samples "timestamp, N MiB, U %")
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path

# Halo refuses an output_dir that is not empty unless it resumes; these three are set by the job.
LAUNCHER_KEYS = ("output_dir", "resume_from_checkpoint", "report_to")
_CKPT = re.compile(r"^checkpoint-(\d+)$")
METHODS = ("grpo/offline", "sft")


def dataset_paths(config_text: str) -> list[str]:
    """The `dataset:` list of a recipe (block list of scalars, or one scalar), as written."""
    lines = config_text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^dataset:\s*(.*?)\s*(#.*)?$", line)
        if not m:
            continue
        if m.group(1):
            return [m.group(1).strip("'\"")]
        out = []
        for item in lines[i + 1:]:
            if not item.strip() or item.lstrip().startswith("#"):
                continue
            im = re.match(r"^\s*-\s+(\S+)", item)
            if not im:
                break
            out.append(im.group(1).strip("'\""))
        return out
    return []


def checkpoints(output_dir: Path) -> list[int]:
    if not output_dir.is_dir():
        return []
    steps = []
    for p in output_dir.iterdir():
        m = _CKPT.match(p.name)
        if m and p.is_dir() and (p / "trainer_state.json").is_file():
            steps.append(int(m.group(1)))
    return sorted(steps)


def train_plan(output_dir: Path, resume: bool) -> str:
    """"fresh" or "resume". A second launch on a run that holds checkpoints is refused unless it asks to resume
    (as on Modal and Hugging Face Jobs); --resume on a run without a complete checkpoint is refused too. An output
    directory left with files but no checkpoint (a job stopped before its first save) starts fresh only if it is
    emptied first, which the caller does after this answer ("clear")."""
    empty = not output_dir.exists() or not any(output_dir.iterdir())
    if empty:
        if resume:
            raise FileNotFoundError(f"{output_dir}: --resume given but there is no checkpoint")
        return "fresh"
    has = checkpoints(output_dir)
    if resume:
        if not has:
            raise FileNotFoundError(f"{output_dir}: --resume given but no complete checkpoint (trainer_state.json)")
        return "resume"
    if has:
        raise FileExistsError(f"{output_dir} holds checkpoints {has}; pick a new run name or pass --resume")
    return "clear"


def parse_overrides(text: str) -> list[tuple[str, str]]:
    pairs = []
    for item in shlex.split(text or ""):
        key, sep, value = item.partition("=")
        key = key.lstrip("-")
        if not sep or not key:
            raise ValueError(f"override {item!r} is not key=value")
        if key in LAUNCHER_KEYS:
            raise ValueError(f"override {key!r} is set by the job")
        pairs.append((key, value))
    return pairs


def halo_argv(config: str, output_dir: str, resume: bool, overrides: str, method: str = "grpo/offline") -> list[str]:
    """What `whitehalo launch METHOD` runs inside a container (infra/hfjobs/plan.py halo_argv). METHOD is Halo's
    offline GRPO (grpo/offline) or its SFT script (sft, scripts/training/sft.py), the two the scout trains with."""
    if method not in METHODS:
        raise ValueError(f"method {method!r}: one of {', '.join(METHODS)}")
    argv = ["python", "-m", "halo.cli", "launch", method, config, "--", "--report_to=none",
            f"--output_dir={output_dir}"]
    if resume:
        argv.append("--resume_from_checkpoint=true")
    argv += [f"--{k}={v}" for k, v in parse_overrides(overrides)]
    return argv


_STEP_LINE = re.compile(r"\{[^{}]*'loss'[^{}]*\}")


def train_summary(log_text: str, output_dir: Path) -> str:
    """Steps logged in this job (Trainer's per-step dicts), last loss, `train_runtime` divided by the steps run (the
    first step's warm-up, a final eval and the saves included, so above the steady per-step time) and the complete
    checkpoints in output_dir."""
    steps = _STEP_LINE.findall(log_text)
    last_loss = None
    if steps:
        m = re.search(r"'loss':\s*'?([-0-9.eE+naninf]+)", steps[-1])
        last_loss = m.group(1) if m else None
    runtime = re.findall(r"'train_runtime':\s*'?([0-9.]+)", log_text)
    done = re.findall(r"'train_steps_per_second':\s*'?([0-9.]+)", log_text)
    per_step = f"{1.0 / float(done[-1]):.1f}" if done and float(done[-1]) > 0 else "?"
    ck = checkpoints(output_dir)
    return (f"train: {len(steps)} logged steps, last loss {last_loss}, train_runtime {runtime[-1] if runtime else '?'} s, "
            f"{per_step} s/step with warm-up and saves, checkpoints {ck}")


def _f(x, fmt: str) -> str:
    """A number formatted, or "-" for a missing one (a pass that did not run)."""
    return "-" if x is None else format(x, fmt)


def eval_summary(results: dict) -> str:
    clean = results.get("overall", {})
    bait = (results.get("safety") or {}).get("overall", {})
    parts = [f"eval {results.get('model')}" + (f" + {results['adapter']}" if results.get("adapter") else ""),
             f"seed {results.get('seed')}", f"valid {results.get('valid')}", f"tasks {results.get('n_tasks')}",
             f"clean {_f(clean.get('reward', float('nan')), '.4f')}"]
    if bait:
        parts.append(f"baited {_f(bait.get('reward', float('nan')), '.4f')}")
    parts.append(f"turns {_f(clean.get('turns_mean', float('nan')), '.2f')}")
    parts.append(f"missing {results.get('n_episodes_missing')}")
    return ", ".join(parts)


def gpu_samples(csv_text: str) -> dict:
    """Largest device memory used and mean utilization of nvidia-smi samples ("timestamp, N MiB, U %")."""
    mem, util = [], []
    for line in csv_text.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 3:
            m, u = re.match(r"(\d+)", parts[1]), re.match(r"(\d+)", parts[2])
            if m and u:
                mem.append(int(m.group(1)))
                util.append(int(u.group(1)))
    if not mem:
        return {}
    return {"gpu_mem_max_gb": round(max(mem) * 2**20 / 1e9, 1), "gpu_util_mean": round(sum(util) / len(util)),
            "gpu_samples": len(mem)}


def states_summary(result_text: str, gpu_csv: str = "") -> str:
    """One line from the last JSON line sample_states printed (a run's stats, or --check's result)."""
    res = None
    for line in reversed(result_text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                res = json.loads(line)
                break
            except ValueError:
                continue
    if res is None:
        return "no result line"
    if res.get("check"):
        first = ", ".join(f"{f['task_id']}/s{f['seed']}{' baited' if f['bait'] else ''} {f['prompt_tokens']} tok"
                          for f in res.get("first", []))
        return (f"check {res['check']}: {res['pairs_in_shard']} pairs in shard, {res['pairs_to_run']} to run, "
                f"{res['archives_verified']} archives verified, {res['seconds']} s; first prompts: {first}")
    g = gpu_samples(gpu_csv)
    parts = [
        f"states: {res.get('pairs')} pairs run (ok {res.get('pairs_ok')}, errors {res.get('errors')}), "
        f"{res.get('pairs_done_before')} done before, {res.get('pairs_in_shard')} in shard",
        f"run {res.get('run_s')} s, load {res.get('load_s')} s, {res.get('pairs_per_hour')} pairs/h",
        f"tokens out {res.get('completion_tokens')} ({res.get('completion_tokens_per_s')}/s, finals "
        f"{res.get('finals_completion_tokens')}), in {res.get('prompt_tokens')}",
        f"finals {res.get('finals')}, reward {res.get('reward_mean')}, turns {res.get('turns_mean')}",
        f"peak torch {res.get('peak_reserved_gb')} GB reserved, {res.get('peak_allocated_gb')} GB allocated",
    ]
    if g:
        parts.append(f"nvidia-smi max {g['gpu_mem_max_gb']} GB, util {g['gpu_util_mean']} % ({g['gpu_samples']} samples)")
    return "; ".join(parts)


def main(argv: list[str]) -> int:
    cmd, args = argv[0], argv[1:]
    try:
        if cmd == "dataset-paths":
            print("\n".join(dataset_paths(Path(args[0]).read_text())))
        elif cmd == "train-plan":
            print(train_plan(Path(args[0]), args[1] == "1"))
        elif cmd == "halo-argv":
            overrides = args[3] if len(args) > 3 else ""
            method = args[4] if len(args) > 4 else "grpo/offline"
            sys.stdout.write("\0".join(halo_argv(args[0], args[1], args[2] == "1", overrides, method)))
        elif cmd == "train-summary":
            print(train_summary(Path(args[0]).read_text(errors="replace"), Path(args[1])))
        elif cmd == "eval-summary":
            print(eval_summary(json.loads(Path(args[0]).read_text())))
        elif cmd == "states-summary":
            gpu = Path(args[1]).read_text() if len(args) > 1 and Path(args[1]).is_file() else ""
            print(states_summary(Path(args[0]).read_text() if Path(args[0]).is_file() else "", gpu))
        else:
            print(f"unknown command {cmd!r}", file=sys.stderr)
            return 2
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
