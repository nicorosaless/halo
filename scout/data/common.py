"""Shared helpers for the mining scripts (GitHub reads through `gh`, languages, paths)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

DATA_DIR = Path(os.environ.get("SCOUT_DATA_DIR", Path.home() / ".cache" / "halo-scout"))
REPOS_DIR = DATA_DIR / "repos"
RAW_DIR = DATA_DIR / "raw"
MAX_REPO_FILES = 15_000
MIN_GOLD, MAX_GOLD = 1, 6

EXT_LANG = {
    ".py": "python",
    ".pyi": "python",
    ".go": "go",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".vue": "javascript",
    ".svelte": "javascript",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    ".rb": "ruby",
    ".php": "php",
    ".cs": "csharp",
    ".fs": "fsharp",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".swift": "swift",
    ".dart": "dart",
    ".ex": "elixir",
    ".exs": "elixir",
    ".erl": "erlang",
    ".hrl": "erlang",
    ".lua": "lua",
    ".jl": "julia",
    ".clj": "clojure",
    ".cljs": "clojure",
    ".cljc": "clojure",
    ".ml": "ocaml",
    ".mli": "ocaml",
    ".r": "r",
    ".hs": "haskell",
    ".zig": "zig",
    ".nim": "nim",
    ".m": "objective-c",
    ".pl": "perl",
    ".pm": "perl",
}
LANG_ALIASES = {
    "py": "python",
    "js": "javascript",
    "ts": "typescript",
    "c#": "csharp",
    "f#": "fsharp",
    "c++": "cpp",
    "golang": "go",
}
BOT_RX = re.compile(
    r"(\[bot\]$|^(dependabot|renovate|github-actions|copilot|copilot-swe-agent|pre-commit-ci|"
    r"mergify|allcontributors|imgbot|snyk-bot)$)",
    re.I,
)


def norm_lang(name: str | None) -> str | None:
    if not name:
        return None
    n = name.strip().lower()
    return LANG_ALIASES.get(n, n)


def lang_from_paths(paths, fallback=None) -> str | None:
    counts: dict = {}
    for p in paths:
        lang = EXT_LANG.get(os.path.splitext(p)[1].lower())
        if lang:
            counts[lang] = counts.get(lang, 0) + 1
    if not counts:
        return norm_lang(fallback)
    best = max(sorted(counts), key=counts.get)
    fb = norm_lang(fallback)
    if best == "c" and fb in ("cpp", "c++", "objective-c"):  # .h headers are ambiguous
        return LANG_ALIASES.get(fb, fb)
    return best


def org_of(repo: str) -> str:
    return repo.split("/", 1)[0].lower()


def is_bot(login: str | None) -> bool:
    return bool(login) and bool(BOT_RX.search(login))


def gh_api(
    path: str,
    accept: str | None = None,
    method: str = "GET",
    fields: dict | None = None,
    raw: bool = False,
    retries: int = 6,
):
    """Read-only call to the GitHub API through the authenticated `gh` CLI (token never printed)."""
    cmd = ["gh", "api", "-X", method, path]
    if accept:
        cmd += ["-H", f"Accept: {accept}"]
    for k, v in (fields or {}).items():
        cmd += ["-f", f"{k}={v}"]
    delay = 10
    for attempt in range(retries):
        r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
        if r.returncode == 0:
            return r.stdout if raw else json.loads(r.stdout or "null")
        err = (r.stderr or "") + (r.stdout or "")[:300]
        if any(s in err for s in ("rate limit", "secondary", "abuse", "502", "503", "504", "timed out", "EOF")):
            time.sleep(delay)  # rate limiting inside a batch script, not an agent wait
            delay = min(delay * 2, 300)
            continue
        raise RuntimeError(f"gh api {path} failed: {err.strip()[:300]}")
    raise RuntimeError(f"gh api {path}: gave up after retries")


def gh_graphql(query: str, retries: int = 6) -> dict:
    delay = 10
    for attempt in range(retries):
        r = subprocess.run(
            ["gh", "api", "graphql", "-f", f"query={query}"], capture_output=True, encoding="utf-8", errors="replace"
        )
        out = r.stdout or ""
        try:
            data = json.loads(out) if out else {}
        except json.JSONDecodeError:
            data = {}
        if r.returncode == 0 and data.get("data") is not None:
            return data["data"]
        if data.get("data") is not None and data.get("errors"):
            # partial result (e.g. one aliased repo missing): keep what came back
            if all(e.get("type") in ("NOT_FOUND", "FORBIDDEN") for e in data["errors"]):
                return data["data"]
        err = (r.stderr or "") + out[:500]
        print(f"graphql retry in {delay}s: {err.strip()[:200]}", file=sys.stderr, flush=True)
        time.sleep(delay)
        delay = min(delay * 2, 300)
    raise RuntimeError(f"graphql failed: {err.strip()[:300]}")


def is_english(text: str, max_non_ascii: float = 0.1) -> bool:
    """Rough language gate: at most `max_non_ascii` of the letters are non-ASCII."""
    letters = [c for c in text or "" if c.isalpha()]
    if not letters:
        return False
    return sum(ord(c) > 127 for c in letters) / len(letters) <= max_non_ascii


def strip_issue_markup(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text or "", flags=re.S)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def gold_ok(gold: list) -> bool:
    """Between MIN_GOLD and MAX_GOLD gold files, at least one with lines (not only deletions)."""
    return MIN_GOLD <= len(gold) <= MAX_GOLD and any(not g.get("deleted") for g in gold)


def issue_names_gold(task: dict) -> tuple:
    """(names some gold file, names every gold file): the issue text contains the file's
    name (basename, or the path that ends with it) as a whole token."""
    text = task.get("issue_text") or ""
    named = []
    for g in task.get("gold") or []:
        base = g["path"].rsplit("/", 1)[-1]
        named.append(bool(re.search(r"(?<![A-Za-z0-9_.\-])" + re.escape(base) + r"(?![A-Za-z0-9_])", text)))
    return any(named), bool(named) and all(named)


def issue_names_gold_stem(task: dict) -> bool:
    """The issue text names some gold file's stem (basename without its extension, as in
    "NmeaClient" for NmeaClient.java) as a whole word, case-sensitive."""
    text = task.get("issue_text") or ""
    for g in task.get("gold") or []:
        stem = g["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if stem and re.search(r"(?<![A-Za-z0-9_])" + re.escape(stem) + r"(?![A-Za-z0-9_])", text):
            return True
    return False


def naming_fields(task: dict) -> dict:
    """issue_names_some_gold, issue_names_all_gold and issue_names_gold_stem of a task."""
    some, every = issue_names_gold(task)
    return {
        "issue_names_some_gold": some,
        "issue_names_all_gold": every,
        "issue_names_gold_stem": issue_names_gold_stem(task),
    }


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def train_pool_repos(raw_dir=RAW_DIR) -> set:
    """Every repo that appears in the public train datasets (used to keep eval disjoint)."""
    import pyarrow.parquet as pq

    repos = set()
    for f in sorted(Path(raw_dir).glob("*.parquet")):
        repos |= {r.lower() for r in pq.read_table(f, columns=["repo"]).column("repo").to_pylist() if r}
    return repos
