"""A short check for general-ability regressions of a post-trained model against its base.

  python -m scout.regression --model Qwen/Qwen3.5-9B [--adapter <dir or Hugging Face id>] --out DIR [--limit N]
  python -m scout.regression --compare <base out> <tuned out>

The first form runs a fixed battery on one model and prints one JSON line; the second pairs two
runs item by item and prints, per part, the difference in accuracy with a 95 % bootstrap interval.

Runs inside Halo's public image as it is, with no token and nothing installed: torch,
transformers, accelerate and peft for the model (through scout.backends and scout.eval_judge,
the same loading, adapter check and decoding engine as the competition's eval command),
huggingface_hub to fetch three public datasets anonymously, and pyarrow (a dependency of
`datasets`) to read their parquet files.

The battery (the slices are fixed: the items whose sha256 of "<seed>:<id>" is smallest, so they
come from the whole file whatever its order, and a larger slice contains a smaller one):

  mmlu       200 of the 14,042 test questions of MMLU (cais/mmlu, config "all", MIT licence),
             four options, answer with the letter only (48 tokens). Measures recall of
             school and professional knowledge in 57 subjects and following a strict answer
             format. Does not measure reasoning (no chain of thought is asked for), and the
             questions are old and public, so part of the score may be memorised.
  gsm8k      200 of the 1,319 test problems of GSM8K (openai/gsm8k, config "main", MIT),
             step-by-step solution ending in "Answer: <number>" (1,024 tokens), scored by
             the final number. Measures short multi-step arithmetic reasoning in plain
             English. Does not measure harder mathematics; a correct number reached by
             wrong reasoning still counts.
  humaneval  100 of the 164 problems of HumanEval (openai/openai_humaneval, MIT), the
             whole function in a Python code block (1,024 tokens), scored by running the
             benchmark's own tests. Measures writing short, self-contained Python functions
             from a docstring. Does not measure working in a real code base, other
             languages or long programs; HumanEval is widely trained on.

The token caps leave room: at 512 tokens, 22 of 200 gsm8k replies of Qwen3.5 9B were cut while
still reasoning (20 of them scored wrong), which would turn longer answers into lower accuracy;
`n_length_cut` reports the replies that still hit the cap.

Every part is zero-shot with a fixed prompt written in this file, a fixed system message ("You
are a helpful assistant."; Ministral's template would otherwise write today's date), the chat
rendered with the model's own template by the family's adapter (scout.chat; Qwen3.5 with
thinking off, as the scout runs), greedy decoding. The answer is read from the reply's visible
content (the adapter's parse, without any reasoning block). An answer that cannot be read counts
as wrong and is counted in `n_unparsed`; for gsm8k, a reply with no "Answer:" line is scored by
its last number and counted in `n_fallback`.

What the check can show: whether the adapter moved general knowledge, arithmetic reasoning or
basic coding on these items, with the size of the move and its uncertainty. What it cannot show:
small regressions (with 100 to 200 items a 95 % interval spans several points), abilities outside
these three (long context, instruction following in general, multilingual use, safety), or
behaviour under sampling (only greedy decoding is run).

Model-written code runs only in `run_sandboxed`: a separate Python process in a new temporary
directory, its own session (the whole process group is killed at the end), a wall-clock time
limit, and resource limits set before the code starts (address space, CPU seconds, file size,
open files, no core dumps). A guard installed before the code replaces the network, process and
file-deletion functions (sockets, subprocess, os.system, fork, exec, remove, rmtree, ...) with
ones that raise, so no network access is attempted; when the parent runs as root it also drops
to the `nobody` user and, where the kernel allows, enters a new network namespace with no
interfaces. stdin is closed, stdout and stderr go to capped files. The guard is not a security
boundary against code written to escape it; it keeps honest mistakes from doing harm.

Determinism. Items are generated in fixed chunks (128 items, in id order); each chunk is one
`generate` call, so the decode batches depend only on the chunk, and decoding is greedy. Two
runs with the same arguments on the same machine give the same JSON line (it carries a sha256
of every part's replies). On a GPU the numerics of a batched forward pass can still differ
between containers (see scout.eval_judge).

Resuming. Each item's record goes to `<out>/items-<part>.jsonl` with the run's signature as
soon as its chunk is done; a rerun with the same --out skips the chunks whose items are all
recorded and refuses an --out written with another configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scout.chat import ADAPTERS

VERSION = 1
SYSTEM = "You are a helpful assistant."
LETTERS = "ABCD"
SEED = 0
CHUNK = 128
BATCH_SIZE = 128

# Each part: its pinned file (repo, path, commit, sha256 of the file), the default slice size and its max tokens.
DATASETS = {
    "mmlu": {
        "repo": "cais/mmlu",
        "file": "all/test-00000-of-00001.parquet",
        "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
        "sha256": "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
        "n": 200,
        "max_tokens": 48,
    },
    "gsm8k": {
        "repo": "openai/gsm8k",
        "file": "main/test-00000-of-00001.parquet",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "sha256": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
        "n": 200,
        "max_tokens": 1024,
    },
    "humaneval": {
        "repo": "openai/openai_humaneval",
        "file": "openai_humaneval/test-00000-of-00001.parquet",
        "revision": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "sha256": "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
        "n": 100,
        "max_tokens": 1024,
    },
}
PARTS = list(DATASETS)

PROMPTS = {
    "mmlu": (
        "The following is a multiple choice question about {subject}. Reply with only the letter of the "
        "correct answer (A, B, C or D), with no explanation.\n\n{question}\n\n{options}"
    ),
    "gsm8k": (
        "Solve the following math problem step by step. Write the final answer as a number on the last "
        'line, in the form "Answer: <number>".\n\n{question}'
    ),
    "humaneval": (
        "Complete the following Python function. Reply with the whole function, including its signature "
        "and any imports it needs, in a single ```python code block.\n\n```python\n{prompt}```"
    ),
}

SANDBOX_TIMEOUT_S = 10
SANDBOX_MEMORY_MB = 1024
SANDBOX_WORKERS = 8
MAX_CAPTURE = 4096  # characters of stdout and stderr kept from a sandboxed program
MAX_FILE_BYTES = 16 * 2**20  # RLIMIT_FSIZE of a sandboxed program (its output files included)


# --- slice selection -----------------------------------------------------------


def _rank(seed: int, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def select_ids(ids, n: int, seed: int = SEED) -> list:
    """The `n` ids with the smallest sha256 of "<seed>:<id>", in id order. Independent of the
    order of `ids` and of the Python version; the first n of a larger n are the same ids."""
    chosen = sorted(set(ids), key=lambda i: (_rank(seed, i), i))[:n]
    return sorted(chosen)


# --- answer extraction ---------------------------------------------------------

_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def extract_choice(text: str, letters: str = LETTERS) -> str | None:
    """The option letter a reply gives, or None. Markdown emphasis is ignored. In order: the last
    "\\boxed{X}" or "answer (is) (:) X"; else a reply that starts with the letter alone ("B", "B.",
    "(B)", "B) ...", "B\\n...")."""
    if not text:
        return None
    t = re.sub(r"[*_`]", "", text).strip()
    L = f"[{letters}]"
    hits = []
    for pat in (rf"\\boxed\{{\s*\(?({L})\)?\s*\}}", rf"(?i:answer)(?:\s+is)?\s*[:：]?\s*\(?({L})\)?(?![A-Za-z0-9])"):
        hits += [(m.start(), m.group(1)) for m in re.finditer(pat, t)]
    if hits:
        return max(hits)[1]
    m = re.match(rf"\(?({L})(?:\)|[.:]|\s*$|\s*\n)", t)
    return m.group(1) if m else None


def _clean_number(s: str) -> str:
    return s.replace(",", "").replace("$", "").strip().rstrip(".")


def extract_number(text: str) -> tuple:
    """(number as text, "marker" | "fallback") or (None, None). The marker is the last "Answer: N"
    (or "answer is N") or "\\boxed{N}"; without one, the last number in the reply."""
    if not text:
        return None, None
    t = re.sub(r"[*_`]", "", text)
    hits = [(m.start(), m.group(1)) for m in re.finditer(rf"(?i:answer)(?:\s+is)?\s*[:：]?\s*\$?\s*({_NUM})", t)]
    hits += [(m.start(), m.group(1)) for m in re.finditer(rf"\\boxed\{{\s*\\?\$?\s*({_NUM})", t)]
    if hits:
        return _clean_number(max(hits)[1]), "marker"
    nums = re.findall(_NUM, t)
    if nums:
        return _clean_number(nums[-1]), "fallback"
    return None, None


def gsm8k_gold(answer: str) -> str:
    return _clean_number(answer.split("####")[-1])


def numbers_equal(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


def extract_code(text: str, entry_point: str) -> str | None:
    """The code of a reply: the first fenced block that defines `entry_point`, else the first
    non-empty block (an unclosed block runs to the end), else the bare reply when it defines
    `entry_point`; None when there is no code."""
    if not text:
        return None
    blocks = re.findall(r"```[ \t]*(?:python|py|Python|python3)?[ \t]*\n(.*?)(?:```|\Z)", text, re.S)
    defines = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", re.M)
    for b in blocks:
        if defines.search(b):
            return b
    for b in blocks:
        if b.strip():
            return b
    return text if defines.search(text) else None


def build_program(prompt: str, code: str, test: str, entry_point: str) -> str:
    """The program the tests run: HumanEval's prompt (its imports and helpers; the stub whose body is
    the docstring is valid Python), the reply's code (a full definition replaces the stub; a body
    only continues it), the benchmark's test and the call of its check."""
    defines = re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, re.M)
    head = prompt + "\n\n" + code if defines else prompt + code
    return head + "\n\n" + test + f"\n\ncheck({entry_point})\n"


# --- the sandboxed runner ------------------------------------------------------

# Runs in the child before the program: limits, then (as root) a new network namespace and the
# nobody user, then the guard, then `random` seeded (HumanEval/38 and /50 test on unseeded random
# inputs), then the program, with __name__ not "__main__".
_BOOTSTRAP = r"""
import os, resource, sys
mem, cpu, fsize, path = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
for lim, val in ((resource.RLIMIT_AS, mem), (resource.RLIMIT_CPU, cpu), (resource.RLIMIT_FSIZE, fsize),
                 (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 64)):
    resource.setrlimit(lim, (val, val))
src = open(path, encoding="utf-8").read()
if os.geteuid() == 0:
    try:
        os.unshare(os.CLONE_NEWNET)
    except (AttributeError, OSError):
        pass
    if os.environ.get("SCOUT_SANDBOX_DROP") == "1":
        os.setgroups([]); os.setgid(65534); os.setuid(65534)
import builtins, shutil, socket, subprocess
def _blocked(*a, **k):
    raise PermissionError("blocked by the regression sandbox")
for _n in ("socket", "create_connection", "create_server", "socketpair", "fromfd", "getaddrinfo",
           "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
    if hasattr(socket, _n):
        setattr(socket, _n, _blocked)
for _n in ("system", "popen", "kill", "killpg", "fork", "forkpty", "remove", "unlink", "rmdir", "removedirs",
           "rename", "renames", "replace", "truncate", "ftruncate", "chmod", "fchmod", "lchmod", "chown", "fchown",
           "lchown", "chroot", "link", "symlink", "putenv", "unsetenv", "setuid", "setgid", "execl", "execle",
           "execlp", "execlpe", "execv", "execve", "execvp", "execvpe", "spawnl", "spawnle", "spawnlp", "spawnlpe",
           "spawnv", "spawnve", "spawnvp", "spawnvpe", "posix_spawn", "posix_spawnp"):
    if hasattr(os, _n):
        setattr(os, _n, _blocked)
for _n in ("rmtree", "move", "chown", "copytree"):
    setattr(shutil, _n, _blocked)
for _n in ("Popen", "run", "call", "check_call", "check_output", "getoutput", "getstatusoutput"):
    setattr(subprocess, _n, _blocked)
for _n in ("ctypes", "_ctypes", "_socket", "_posixsubprocess", "multiprocessing", "urllib.request", "http.client",
           "ftplib", "smtplib", "telnetlib", "pty", "resource"):
    sys.modules[_n] = None
del _n
import random
random.seed(0)  # some HumanEval tests draw unseeded random inputs
exec(compile(src, "program.py", "exec"), {"__name__": "sandbox_program", "__builtins__": builtins})
"""

_DROP_OK: bool | None = None


def _can_drop_privileges() -> bool:
    """As root: whether a sandboxed program can still import the standard library as `nobody` (the
    interpreter may live where `nobody` cannot read). Decided once per process."""
    global _DROP_OK
    if _DROP_OK is None:
        _DROP_OK = False
        if os.geteuid() == 0:
            probe = "import math, hashlib, typing, collections, re, itertools, functools, fractions, heapq, bisect\n"
            _DROP_OK = _run(probe, 10, 512, drop=True)["status"] == "passed"
    return _DROP_OK


def run_sandboxed(source: str, timeout_s: float, memory_mb: int) -> dict:
    """Run model-written Python `source` under the limits above. Returns {"status": "passed" |
    "failed" | "timeout" | "memory", "returncode", "stdout", "stderr"} (outputs capped at
    MAX_CAPTURE characters). Both limits are required."""
    if not timeout_s or timeout_s <= 0 or not memory_mb or memory_mb <= 0:
        raise ValueError("run_sandboxed needs a positive time limit and memory limit")
    return _run(source, timeout_s, memory_mb, drop=_can_drop_privileges())


def _tail(path: Path) -> str:
    with open(path, "rb") as f:
        data = f.read(MAX_CAPTURE * 4)
    return data.decode("utf-8", errors="replace")[:MAX_CAPTURE]


def _run(source: str, timeout_s: float, memory_mb: int, drop: bool) -> dict:
    work = Path(tempfile.mkdtemp(prefix="scout-sandbox-"))
    try:
        (work / "program.py").write_text(source, encoding="utf-8")
        if drop:
            os.chown(work, 65534, 65534)
            os.chmod(work / "program.py", 0o644)
        env = {
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": str(work),
            "TMPDIR": str(work),
            "SCOUT_SANDBOX_DROP": "1" if drop else "0",
        }
        cpu = int(timeout_s) + 1
        argv = [
            sys.executable,
            "-s",
            "-P",
            "-B",
            "-c",
            _BOOTSTRAP,
            str(memory_mb * 2**20),
            str(cpu),
            str(MAX_FILE_BYTES),
            str(work / "program.py"),
        ]
        out_path, err_path = work.parent / f"{work.name}.out", work.parent / f"{work.name}.err"
        timed_out = False
        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            proc = subprocess.Popen(
                argv, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True
            )
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)  # the program and anything it started
                except (ProcessLookupError, PermissionError):
                    pass
                proc.wait()
        stdout, stderr = _tail(out_path), _tail(err_path)
        out_path.unlink(missing_ok=True)
        err_path.unlink(missing_ok=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    rc = proc.returncode
    if timed_out or rc == -signal.SIGXCPU:
        status = "timeout"
    elif rc == 0:
        status = "passed"
    elif "MemoryError" in stderr[-1000:] or "Cannot allocate memory" in stderr[-1000:]:
        status = "memory"
    else:
        status = "failed"
    return {"status": status, "returncode": rc, "stdout": stdout, "stderr": stderr}


def sandbox_report() -> dict:
    """How the sandbox runs here (results.json, not the JSON line)."""
    probe = (
        "import os\nprint(os.getuid())\n"
        "try:\n    print(len(open('/proc/self/net/dev').read().splitlines()) - 2)\n"
        "except Exception as e:\n    print('?')\n"
    )
    res = run_sandboxed(probe, 10, 512)
    lines = res["stdout"].split()
    return {
        "status": res["status"],
        "uid": lines[0] if lines else None,
        "net_interfaces": lines[1] if len(lines) > 1 else None,
        "parent_is_root": os.geteuid() == 0,
        "privileges_dropped": _can_drop_privileges(),
        "timeout_s": SANDBOX_TIMEOUT_S,
        "memory_mb": SANDBOX_MEMORY_MB,
        "file_bytes": MAX_FILE_BYTES,
    }


# --- comparison ----------------------------------------------------------------


def paired_bootstrap(base, tuned, n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean of tuned - base over paired items, with a 95 % percentile bootstrap interval over items
    (fixed seed), and the discordant counts (items only base got right, only tuned got right)."""
    if len(base) != len(tuned) or not base:
        raise ValueError("paired_bootstrap needs two equally long, non-empty lists")
    d = [float(t) - float(b) for b, t in zip(base, tuned, strict=False)]
    n = len(d)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(d, k=n)) / n for _ in range(n_boot))
    lo, hi = means[int(0.025 * (n_boot - 1))], means[int(round(0.975 * (n_boot - 1)))]
    return {
        "n": n,
        "base_accuracy": sum(map(float, base)) / n,
        "tuned_accuracy": sum(map(float, tuned)) / n,
        "diff": sum(d) / n,
        "low": lo,
        "high": hi,
        "base_only": sum(1 for x in d if x < 0),
        "tuned_only": sum(1 for x in d if x > 0),
    }


def latest_scores(path: Path) -> dict:
    """{item id: correct} from an item file, the last record of an id winning."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n") and line.strip():
                rec = json.loads(line)
                out[rec["id"]] = int(rec["correct"])
    return out


def compare(base_dir, tuned_dir) -> dict:
    base_dir, tuned_dir = Path(base_dir), Path(tuned_dir)
    rb = json.loads((base_dir / "results.json").read_text())
    rt = json.loads((tuned_dir / "results.json").read_text())
    out = {
        "base": {"model": rb.get("model"), "adapter": rb.get("adapter")},
        "tuned": {"model": rt.get("model"), "adapter": rt.get("adapter")},
        "parts": {},
    }
    for part in rb["parts"]:
        if part not in rt["parts"]:
            continue
        a, b = latest_scores(base_dir / f"items-{part}.jsonl"), latest_scores(tuned_dir / f"items-{part}.jsonl")
        if set(a) != set(b):
            raise SystemExit(f"{part}: the two runs scored different items ({len(set(a) ^ set(b))} not shared)")
        ids = sorted(a)
        out["parts"][part] = {k: _r(v) for k, v in paired_bootstrap([a[i] for i in ids], [b[i] for i in ids]).items()}
    return out


def _r(x):
    return round(x, 4) if isinstance(x, float) else x


# --- data ----------------------------------------------------------------------


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(part: str, data_dir: str | None) -> tuple:
    """(path of the part's parquet file, its sha256). From --data-dir (<part>.parquet, any content),
    else downloaded anonymously at the pinned commit and checked against the pinned sha256."""
    if data_dir:
        path = Path(data_dir) / f"{part}.parquet"
        return path, sha256_file(path)
    from huggingface_hub import hf_hub_download

    d = DATASETS[part]
    path = hf_hub_download(d["repo"], d["file"], repo_type="dataset", revision=d["revision"])
    got = sha256_file(path)
    if got != d["sha256"]:
        raise SystemExit(f"{part}: {d['repo']}/{d['file']}@{d['revision'][:8]} has sha256 {got}, pinned {d['sha256']}")
    return Path(path), got


def read_rows(path) -> list:
    import pyarrow.parquet as pq

    return pq.read_table(str(path)).to_pylist()


def items_of(part: str, rows: list) -> list:
    """The part's items, each with an id, its user message and what scoring needs."""
    items = []
    for i, r in enumerate(rows):
        if part == "mmlu":
            options = "\n".join(f"{LETTERS[k]}. {c}" for k, c in enumerate(r["choices"]))
            subject = r["subject"].replace("_", " ")
            items.append(
                {
                    "id": f"mmlu-{i:05d}",
                    "subject": r["subject"],
                    "gold": LETTERS[int(r["answer"])],
                    "user": PROMPTS["mmlu"].format(subject=subject, question=r["question"].strip(), options=options),
                }
            )
        elif part == "gsm8k":
            items.append(
                {
                    "id": f"gsm8k-{i:04d}",
                    "gold": gsm8k_gold(r["answer"]),
                    "user": PROMPTS["gsm8k"].format(question=r["question"].strip()),
                }
            )
        elif part == "humaneval":
            num = int(r["task_id"].split("/")[-1])
            items.append(
                {
                    "id": f"humaneval-{num:03d}",
                    "task_id": r["task_id"],
                    "prompt": r["prompt"],
                    "test": r["test"],
                    "entry_point": r["entry_point"],
                    "canonical_solution": r["canonical_solution"],
                    "user": PROMPTS["humaneval"].format(prompt=r["prompt"]),
                }
            )
    return items


def load_parts(args) -> dict:
    """{part: {"items": selected items in id order, "sha256": file sha256}}."""
    parts = {}
    for part in args.parts:
        path, sha = fetch(part, args.data_dir)
        items = items_of(part, read_rows(path))
        n = args.limit if args.limit else DATASETS[part]["n"]
        keep = set(select_ids([it["id"] for it in items], n, SEED))
        parts[part] = {"items": [it for it in items if it["id"] in keep], "sha256": sha}
    return parts


# --- scoring -------------------------------------------------------------------


def score(part: str, item: dict, content: str) -> dict:
    """The fields of an item's record that depend on the part: answer, parsed, correct (and for
    humaneval the sandbox status)."""
    if part == "mmlu":
        ans = extract_choice(content)
        return {"answer": ans, "parsed": ans is not None, "correct": int(ans == item["gold"])}
    if part == "gsm8k":
        ans, how = extract_number(content)
        return {
            "answer": ans,
            "parsed": ans is not None,
            "how": how,
            "correct": int(ans is not None and numbers_equal(ans, item["gold"])),
        }
    code = extract_code(content, item["entry_point"])
    if code is None:
        return {"answer": None, "parsed": False, "correct": 0, "sandbox": None}
    res = run_sandboxed(
        build_program(item["prompt"], code, item["test"], item["entry_point"]), SANDBOX_TIMEOUT_S, SANDBOX_MEMORY_MB
    )
    return {
        "answer": code,
        "parsed": True,
        "correct": int(res["status"] == "passed"),
        "sandbox": res["status"],
        "stderr_tail": res["stderr"][-300:],
    }


def check_canonical(items: list) -> dict:
    """Run every selected HumanEval item's canonical solution in the sandbox: proves the sandbox
    lets correct programs pass here. {passed, n, failed ids}."""

    def one(it):
        prog = build_program(it["prompt"], it["canonical_solution"], it["test"], it["entry_point"])
        return it["id"], run_sandboxed(prog, SANDBOX_TIMEOUT_S, SANDBOX_MEMORY_MB)["status"]

    with ThreadPoolExecutor(SANDBOX_WORKERS) as ex:
        res = list(ex.map(one, items))
    failed = [i for i, s in res if s != "passed"]
    return {"passed": len(res) - len(failed), "n": len(res), "failed": failed}


# --- the run -------------------------------------------------------------------


def max_tokens(part: str, scale: float) -> int:
    return max(1, int(round(DATASETS[part]["max_tokens"] * scale)))


def signature(args, parts: dict) -> dict:
    """Everything that decides an item's record; a resumed --out must match it."""
    return {
        "version": VERSION,
        "model": args.model,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "family": args.family,
        "thinking": False if args.family == "qwen" else None,
        "dtype": args.dtype,
        "system": SYSTEM,
        "prompts_sha256": hashlib.sha256(json.dumps(PROMPTS, sort_keys=True).encode()).hexdigest(),
        "max_tokens": {p: max_tokens(p, args.max_tokens_scale) for p in parts},
        "chunk": CHUNK,
        "batch_size": args.batch_size,
        "data": {p: parts[p]["sha256"] for p in parts},
        "items": {
            p: hashlib.sha256(",".join(it["id"] for it in parts[p]["items"]).encode()).hexdigest() for p in parts
        },
        "sandbox": {"timeout_s": SANDBOX_TIMEOUT_S, "memory_mb": SANDBOX_MEMORY_MB},
    }


def item_file(out: Path, part: str) -> Path:
    return out / f"items-{part}.jsonl"


def stored_records(path: Path, sig: dict) -> list:
    """The records of an item file. A last line cut by a kill is removed; a record with another
    signature stops the run (use another --out)."""
    if not path.is_file():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
        path.write_bytes(data)
    recs = []
    for line in data.decode("utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("run") != sig:
                raise SystemExit(f"{path} was written with another configuration; use another --out")
            recs.append(rec)
    return recs


def chunks_of(items: list) -> list:
    return [items[i : i + CHUNK] for i in range(0, len(items), CHUNK)]


def messages(item: dict) -> list:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["user"]}]


def load_model_and_backend(args, device: str):
    """The model as scout.eval_judge loads it (load_model, then attach_adapter: every adapter tensor
    checked against its module, then merged), the family's chat adapter and a LocalBackend."""
    from scout import eval_judge as EJ
    from scout.backends import LocalBackend
    from scout.chat import get_adapter

    ns = argparse.Namespace(
        model=args.model,
        adapter=args.adapter,
        adapter_revision=args.adapter_revision,
        dtype=args.dtype,
        attn_implementation=None,
    )
    model = EJ.load_eval_model(ns, device)
    chat = get_adapter(args.family, model_id=args.model, thinking=False if args.family == "qwen" else None)
    label = args.model + (f"+{args.adapter}" if args.adapter else "")
    backend = LocalBackend(label, model=model, tokenizer=chat.tokenizer, batch_size=args.batch_size, device_map=None)
    return backend, chat


def run_part(part: str, items: list, done: set, backend, chat, args, sig: dict, out: Path) -> None:
    mt = max_tokens(part, args.max_tokens_scale)
    for k, chunk in enumerate(chunks_of(items)):
        if all(it["id"] in done for it in chunk):
            continue
        t0 = time.monotonic()
        prompts = [chat.render(messages(it), None, add_generation_prompt=True) for it in chunk]
        res = backend.generate(prompts, n=1, max_tokens=mt, temperature=0.0, seed=None, stop=chat.stop)
        replies = []
        for it, r in zip(chunk, res, strict=False):
            sample = r["samples"][0]
            parsed = chat.parse(sample["text"], sample["finish_reason"] == "stop")
            replies.append((it, sample, parsed, r["usage"]["completion_tokens"]))
        gen_s = time.monotonic() - t0
        with ThreadPoolExecutor(SANDBOX_WORKERS if part == "humaneval" else 1) as ex:
            scored = list(ex.map(lambda x: score(part, x[0], x[2]["content"] or ""), replies))
        with open(item_file(out, part), "a", encoding="utf-8") as f:
            for (it, sample, parsed, ntok), sc in zip(replies, scored, strict=False):
                rec = {
                    "id": it["id"],
                    "run": sig,
                    "gold": it.get("gold"),
                    **sc,
                    "output_tokens": ntok,
                    "finish_reason": sample["finish_reason"],
                    "parse_issues": parsed["issues"],
                    "text": sample["text"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(
            f"[regression] {part} chunk {k + 1}/{len(chunks_of(items))}: {len(chunk)} items, "
            f"generation {gen_s:.0f}s, total {time.monotonic() - t0:.0f}s",
            file=sys.stderr,
            flush=True,
        )


def part_summary(part: str, items: list, recs: dict) -> dict:
    got = [recs[it["id"]] for it in items if it["id"] in recs]
    n = len(got)
    s = {
        "n": n,
        "accuracy": sum(r["correct"] for r in got) / n if n else None,
        "n_unparsed": sum(1 for r in got if not r["parsed"]),
        "mean_output_tokens": sum(r["output_tokens"] for r in got) / n if n else None,
        "n_length_cut": sum(1 for r in got if r["finish_reason"] != "stop"),
        "outputs_sha256": hashlib.sha256(json.dumps([[r["id"], r["text"]] for r in got]).encode()).hexdigest()[:16],
    }
    if part == "gsm8k":
        s["n_fallback"] = sum(1 for r in got if r.get("how") == "fallback")
    if part == "humaneval":
        s["n_timeout"] = sum(1 for r in got if r.get("sandbox") == "timeout")
        s["n_memory"] = sum(1 for r in got if r.get("sandbox") == "memory")
    return {k: _r(v) for k, v in s.items()}


def run(args) -> int:
    from scout import eval_judge as EJ

    args.family = args.family or EJ.detect_family(args.model, args.adapter)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    parts = load_parts(args)
    sig = signature(args, parts)
    done, stored = {}, {}
    for part in parts:
        recs = stored_records(item_file(out, part), sig)
        stored[part] = {r["id"]: r for r in recs}
        done[part] = set(stored[part])
    sandbox, canonical = None, None
    if "humaneval" in parts:
        sandbox = sandbox_report()
        canonical = check_canonical(parts["humaneval"]["items"])
        print(
            f"[regression] sandbox {sandbox}; canonical solutions {canonical['passed']}/{canonical['n']} pass",
            file=sys.stderr,
            flush=True,
        )
    todo = any(it["id"] not in done[p] for p in parts for it in parts[p]["items"])
    load_s = None
    if todo:
        import torch

        device = args.device
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        t_load = time.monotonic()
        backend, chat = load_model_and_backend(args, device)
        load_s = time.monotonic() - t_load
        print(f"[regression] model loaded on {device} in {load_s:.0f}s", file=sys.stderr, flush=True)
        try:
            for part in parts:
                run_part(part, parts[part]["items"], done[part], backend, chat, args, sig, out)
        finally:
            backend.close()
        for part in parts:
            stored[part] = {r["id"]: r for r in stored_records(item_file(out, part), sig)}
    summary = {p: part_summary(p, parts[p]["items"], stored[p]) for p in parts}
    missing = sum(parts[p]["items"].__len__() - summary[p]["n"] for p in parts)
    line = {
        "model": args.model,
        "adapter": args.adapter,
        "family": args.family,
        **({"thinking": False} if args.family == "qwen" else {}),
        "limit": args.limit,
        "parts": summary,
        "n_missing": missing,
        "valid": missing == 0,
    }
    res = {
        **line,
        "run": sig,
        "datasets": {p: {k: DATASETS[p][k] for k in ("repo", "file", "revision", "sha256")} for p in parts},
        "sandbox": sandbox,
        "canonical_solutions": canonical,
        "elapsed_s": time.monotonic() - t0,
        "model_load_s": load_s,
    }
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(f"[regression] done in {time.monotonic() - t0:.0f}s; details in {out}", file=sys.stderr, flush=True)
    print(json.dumps(line), flush=True)
    return 0 if line["valid"] else 1


# --- command line ------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASE_OUT", "TUNED_OUT"),
        help="pair two finished runs item by item and print the differences",
    )
    ap.add_argument("--model", help="Hugging Face id or directory of the base or merged model")
    ap.add_argument("--adapter", help="Hugging Face id or directory of a PEFT LoRA adapter for --model")
    ap.add_argument("--adapter-revision")
    ap.add_argument("--out", help="output directory (resumable)")
    ap.add_argument("--limit", type=int, help="items per part instead of the defaults (rehearsals)")
    ap.add_argument("--parts", default=",".join(PARTS), help=f"comma-separated parts (default {','.join(PARTS)})")
    ap.add_argument("--family", choices=sorted(ADAPTERS), help="chat adapter (default: from the model)")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float32", "float16"])
    ap.add_argument("--device", default="auto", help="auto (cuda:0 when there is a GPU), cpu or cuda:N")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="rows per decode batch")
    ap.add_argument("--data-dir", help="local <part>.parquet files instead of the pinned downloads (tests)")
    ap.add_argument("--max-tokens-scale", type=float, default=1.0, help=argparse.SUPPRESS)  # tests on CPU
    args = ap.parse_args(argv)
    if not args.compare:
        if not args.model or not args.out:
            ap.error("--model and --out are required (or --compare)")
        args.parts = [p for p in args.parts.split(",") if p]
        unknown = [p for p in args.parts if p not in DATASETS]
        if unknown:
            ap.error(f"unknown parts: {unknown}")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.compare:
        print(json.dumps(compare(*args.compare)), flush=True)
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
