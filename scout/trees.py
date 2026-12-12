"""Where the tree of a task comes from: a local bare clone, or a pack of per-task archives.

A pack is a directory (or a Hugging Face dataset repo with the same layout):

  manifest.jsonl          one line per task: task_id, repo, base_commit, file, bytes, sha256, ...
  trees/<task_id>.tar.gz  the full tree of the task at its base commit

Each archive holds exactly what `git archive` gives with export-ignore and export-subst
disabled (see `repos.materialize`), rewritten with fixed metadata so that the same tree
always gives the same bytes. Extraction uses the same safety filter as the git source, so
both sources give identical checkouts. Standard library only; `huggingface_hub` is
imported only by `HubTrees`.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
from pathlib import Path

from scout import repos as R

PACK_FORMAT = 1
MANIFEST = "manifest.jsonl"
TREES_DIR = "trees"
GZIP_LEVEL = 6
_CHUNK = 1 << 20


def archive_name(task_id: str) -> str:
    return f"{TREES_DIR}/{task_id}.tar.gz"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(_CHUNK):
            h.update(block)
    return h.hexdigest()


def _normalized(m: tarfile.TarInfo) -> tarfile.TarInfo:
    """Same path, type, size and link target; fixed owner, time and permissions."""
    ti = tarfile.TarInfo(m.name)
    ti.type = m.type
    ti.size = m.size if m.isreg() else 0
    ti.linkname = m.linkname
    if m.isdir():
        ti.mode = 0o755
    elif m.issym():
        ti.mode = 0o777
    else:
        ti.mode = 0o755 if m.mode & 0o111 else 0o644
    ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
    return ti


def pack_tree(bare, sha: str, out_path, big_bytes: int = 1_000_000) -> dict:
    """Write the full tree of `sha` to `out_path` as a reproducible .tar.gz.

    Returns counts: files, dirs, symlinks, raw bytes, files over `big_bytes` with their raw
    bytes and an estimate of their compressed bytes."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    R._full_archive_attributes(bare)
    p = subprocess.Popen(
        ["git", "--git-dir", str(bare), "archive", "--format=tar", sha], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    st = {
        "n_files": 0,
        "n_dirs": 0,
        "n_symlinks": 0,
        "raw_bytes": 0,
        "big_files": 0,
        "big_raw_bytes": 0,
        "big_gz_bytes": 0,
    }
    try:
        with (
            open(tmp, "wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=GZIP_LEVEL, mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w|", format=tarfile.PAX_FORMAT, encoding="utf-8") as out,
            tarfile.open(fileobj=p.stdout, mode="r|", encoding="utf-8") as src,
        ):
            for m in src:
                ti = _normalized(m)
                if m.isreg():
                    before = raw.tell()
                    out.addfile(ti, src.extractfile(m))
                    st["n_files"] += 1
                    st["raw_bytes"] += m.size
                    if m.size > big_bytes:
                        st["big_files"] += 1
                        st["big_raw_bytes"] += m.size
                        st["big_gz_bytes"] += raw.tell() - before
                else:
                    out.addfile(ti)
                    st["n_dirs"] += m.isdir()
                    st["n_symlinks"] += m.issym()
        err = p.stderr.read().decode("utf-8", "replace")
        if p.wait():
            raise RuntimeError(f"git archive failed: {err.strip()[-300:]}")
        os.replace(tmp, out_path)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        p.stdout.close()
        p.stderr.close()
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
    return st


def extract_into(path, parent=None) -> Path:
    """Extract a tree archive into a fresh temp dir (same filter as `repos.materialize`) and
    return it; the caller deletes it. Nothing is left behind on error."""
    root = Path(tempfile.mkdtemp(prefix="scout-", dir=parent))
    try:
        with tarfile.open(path, mode="r:gz", encoding="utf-8") as tf:
            tf.extractall(root, filter=R._safe_filter)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


@contextlib.contextmanager
def extract_archive(path, parent=None):
    """Extract a tree archive into a fresh temp dir; delete it on exit, even on error."""
    root = extract_into(path, parent)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def read_manifest(path) -> dict:
    """{task_id: entry} from a manifest.jsonl."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                out[e["task_id"]] = e
    return out


class GitTrees:
    """Trees from local bare clones (fetched from GitHub when missing and `fetch` is on)."""

    def __init__(self, repos_dir, fetch: bool = True):
        self.repos_dir = Path(repos_dir)
        self.fetch = fetch

    @contextlib.contextmanager
    def materialize(self, task: dict, parent=None):
        if self.fetch:
            bare = R.ensure_commit(self.repos_dir, task["repo"], task["base_commit"], url=task.get("repo_url"))
        else:
            bare = R.bare_path(self.repos_dir, task["repo"])
        with R.materialize(bare, task["base_commit"], parent=parent) as root:
            yield root


class PackTrees:
    """Trees from a pack directory; every archive is checked against the manifest's sha256
    before its first use."""

    def __init__(self, pack_dir):
        self.pack_dir = Path(pack_dir)
        self.manifest = read_manifest(self.pack_dir / MANIFEST)
        self._verified = {}
        self._lock = threading.Lock()

    def entry(self, task: dict) -> dict:
        e = self.manifest.get(task["id"])
        if e is None:
            raise KeyError(f"task {task['id']} is not in the trees manifest")
        if e["base_commit"] != task["base_commit"] or e["repo"] != task["repo"]:
            raise RuntimeError(f"the trees manifest has another commit for task {task['id']}")
        return e

    def _local_file(self, e: dict) -> Path:
        return self.pack_dir / e["file"]

    def archive(self, task: dict) -> Path:
        """Path of the task's archive, verified (size and sha256) once per file version."""
        e = self.entry(task)
        path = self._local_file(e)
        st = os.stat(path)
        key = (str(path), st.st_size, st.st_mtime_ns)
        with self._lock:
            if self._verified.get(key) == e["sha256"]:
                return path
        if st.st_size != e["bytes"] or sha256_file(path) != e["sha256"]:
            raise RuntimeError(f"tree archive of task {task['id']} does not match its sha256")
        with self._lock:
            self._verified[key] = e["sha256"]
        return path

    @contextlib.contextmanager
    def materialize(self, task: dict, parent=None):
        with extract_archive(self.archive(task), parent=parent) as root:
            yield root


class HubTrees(PackTrees):
    """A pack stored as a Hugging Face dataset repo; archives are downloaded on first use
    (anonymous access works for public repos)."""

    def __init__(self, repo_id: str, revision: str | None = None, cache_dir=None):
        from huggingface_hub import hf_hub_download  # only needed for this source

        self._download = lambda name: Path(
            hf_hub_download(repo_id, name, repo_type="dataset", revision=revision, cache_dir=cache_dir)
        )
        manifest = self._download(MANIFEST)
        super().__init__(manifest.parent)  # the snapshot directory: archives keep the pack's layout

    def _local_file(self, e: dict) -> Path:
        return self._download(e["file"])


def from_args(args):
    """The tree source chosen on the command line: --trees-dir, --trees-repo or the bare clones."""
    trees_dir = getattr(args, "trees_dir", None)
    trees_repo = getattr(args, "trees_repo", None)
    if trees_dir and trees_repo:
        raise SystemExit("--trees-dir and --trees-repo are exclusive")
    if trees_dir:
        return PackTrees(trees_dir)
    if trees_repo:
        return HubTrees(trees_repo, revision=getattr(args, "trees_revision", None))
    return GitTrees(args.repos_dir, fetch=getattr(args, "fetch_missing", True))
