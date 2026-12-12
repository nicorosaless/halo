"""Local bare clones holding only the commits we need, and throwaway checkouts.

Layout: <repos_dir>/<owner>__<name>.git, filled with `git fetch --depth 1 <sha>`.
Needs the `git` binary; everything else is standard library.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


def _git(bare, *args, check=True, input=None, text=True):
    r = subprocess.run(["git", "--git-dir", str(bare), *args], capture_output=True, input=input, text=text)
    if check and r.returncode:
        err = r.stderr if text else r.stderr.decode("utf-8", "replace")
        raise RuntimeError(f"git {args[0]} failed: {err.strip()[-400:]}")
    return r.stdout


def bare_path(repos_dir, repo: str) -> Path:
    return Path(repos_dir) / (repo.replace("/", "__") + ".git")


def has_commit(bare, sha: str) -> bool:
    if not Path(bare).is_dir():
        return False
    r = subprocess.run(["git", "--git-dir", str(bare), "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True)
    return r.returncode == 0


@contextlib.contextmanager
def _repo_lock(bare: Path):
    """Exclusive lock per bare clone, across threads and processes (flock on a side file)."""
    bare.parent.mkdir(parents=True, exist_ok=True)
    with open(str(bare) + ".lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def ensure_commit(repos_dir, repo: str, sha: str, url: str | None = None, timeout: int = 900) -> Path:
    """Make sure `sha` is in the bare clone of `repo`; fetch it at depth 1 if missing."""
    bare = bare_path(repos_dir, repo)
    if has_commit(bare, sha):
        return bare
    with _repo_lock(bare):
        return _ensure_locked(bare, repo, sha, url, timeout)


def _ensure_locked(bare: Path, repo: str, sha: str, url: str | None, timeout: int) -> Path:
    if not bare.is_dir():
        bare.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True, capture_output=True)
        _git(bare, "config", "gc.auto", "0")
    if has_commit(bare, sha):
        return bare
    url = url or f"https://github.com/{repo}.git"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(
        ["git", "--git-dir", str(bare), "fetch", "-q", "--no-tags", "--depth", "1", url, sha],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    if r.returncode or not has_commit(bare, sha):
        raise RuntimeError(f"could not fetch {repo}@{sha[:12]}: {r.stderr.strip()[-300:]}")
    return bare


def list_files(bare, sha: str) -> list:
    out = _git(bare, "ls-tree", "-r", "-z", "--name-only", sha)
    return [p for p in out.split("\0") if p]


def count_lines(data: bytes) -> int:
    """Lines as git numbers them: a last line without a final newline still counts."""
    return data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)


def line_counts(bare, sha: str, paths) -> dict:
    """{path: number of lines} for the given paths that exist at `sha`."""
    return {p: n for p, (n, _) in blob_stats(bare, sha, paths).items()}


def blob_stats(bare, sha: str, paths) -> dict:
    """{path: (number of lines, bytes)} for the given paths that exist at `sha`."""
    paths = list(paths)
    if not paths:
        return {}
    req = "".join(f"{sha}:{p}\n" for p in paths).encode()
    out = _git(bare, "cat-file", "--batch", input=req, text=False)
    res, pos = {}, 0
    for p in paths:
        nl = out.index(b"\n", pos)
        header = out[pos:nl].split()
        pos = nl + 1
        if len(header) >= 2 and header[1] == b"missing":
            continue
        size = int(header[2])
        blob = out[pos : pos + size]
        pos += size + 1
        res[p] = (count_lines(blob), size)
    return res


def read_blob(bare, sha: str, path: str) -> str:
    return _git(bare, "show", f"{sha}:{path}")


def _safe_filter(member, dest):
    try:
        return tarfile.data_filter(member, dest)
    except tarfile.FilterError:
        return None  # drop links that point outside the tree, absolute paths, devices


# Highest-priority attributes: `git archive` must not drop export-ignore paths or rewrite export-subst files.
ARCHIVE_ATTRIBUTES = "* -export-ignore -export-subst\n"


def _full_archive_attributes(bare) -> None:
    info = Path(bare) / "info"
    path = info / "attributes"
    try:
        if path.read_text() == ARCHIVE_ATTRIBUTES:
            return
    except OSError:
        pass
    info.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="attributes.", suffix=".tmp", dir=info)  # unique per thread and process
    with os.fdopen(fd, "w") as f:
        f.write(ARCHIVE_ATTRIBUTES)
    os.replace(tmp, path)


@contextlib.contextmanager
def materialize(bare, sha: str, parent=None):
    """Extract the full tree of `sha` (everything git tracks, export-ignore included) into a
    fresh temp dir; delete it on exit, even on error."""
    root = Path(tempfile.mkdtemp(prefix="scout-", dir=parent))
    try:
        _full_archive_attributes(bare)
        p = subprocess.Popen(
            ["git", "--git-dir", str(bare), "archive", "--format=tar", sha],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
            tf.extractall(root, filter=_safe_filter)
        err = p.stderr.read().decode("utf-8", "replace")
        if p.wait():
            raise RuntimeError(f"git archive failed: {err.strip()[-300:]}")
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)
