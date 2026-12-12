import hashlib
import json
import os
import subprocess
import sys
import types

import pytest
from repo_root import ROOT
from test_run_eval import base_argv, episodes, make_tasks, server  # noqa: F401 (fixture)

from scout import repos, run_eval, trees
from scout.data import pack_eval


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def tree_digest(root) -> dict:
    """{relpath: what the tools can tell apart}: directories, symlinks with their target,
    files with their exec bit and content hash."""
    out = {}
    for dp, dns, fns in os.walk(root):
        rel = os.path.relpath(dp, root)
        for n in dns + fns:
            full = os.path.join(dp, n)
            key = n if rel == "." else f"{rel}/{n}"
            if os.path.islink(full):
                out[key] = ("link", os.readlink(full))
            elif os.path.isdir(full):
                out[key] = ("dir",)
            else:
                with open(full, "rb") as f:
                    out[key] = ("file", os.stat(full).st_mode & 0o111 != 0, hashlib.sha256(f.read()).hexdigest())
    return out


@pytest.fixture
def upstream(tmp_path):
    src = tmp_path / "upstream"
    (src / "pkg").mkdir(parents=True)
    git(src, "init", "-q", "-b", "main")
    git(src, "config", "user.email", "t@example.com")
    git(src, "config", "user.name", "t")
    (src / "pkg" / "a.py").write_text("one\ntwo\n")
    (src / "run.sh").write_text("#!/bin/sh\necho hi\n")
    os.chmod(src / "run.sh", 0o755)
    (src / "ignored").mkdir()
    (src / "ignored" / "x.txt").write_text("export-ignored but tracked\n")
    (src / "subst.txt").write_text("$Format:%H$\n")
    (src / ".gitattributes").write_text("ignored export-ignore\nsubst.txt export-subst\n")
    (src / "big.bin").write_bytes(os.urandom(1_200_000))
    (src / ("d" * 60) / ("é" * 80)).mkdir(parents=True)  # long and non-ASCII path
    (src / ("d" * 60) / ("é" * 80) / "deep.py").write_text("x = 1\n")
    os.symlink("pkg/a.py", src / "good_link")
    os.symlink("/etc/hostname", src / "evil_link")
    git(src, "add", "-A")
    git(src, "update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},vendor/sub")  # submodule
    git(src, "commit", "-qm", "first")
    sha = git(src, "rev-parse", "HEAD")
    bare = repos.ensure_commit(tmp_path / "repos", "o/n", sha, url=f"file://{src}")
    return bare, sha


def test_pack_is_reproducible_and_equal_to_the_git_checkout(tmp_path, upstream):
    bare, sha = upstream
    a, b = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    st = trees.pack_tree(bare, sha, a)
    old = os.umask(0o077)
    try:
        trees.pack_tree(bare, sha, b)
    finally:
        os.umask(old)
    assert a.read_bytes() == b.read_bytes()
    assert st["big_files"] == 1 and st["n_symlinks"] == 2
    with repos.materialize(bare, sha, parent=tmp_path) as g, trees.extract_archive(a, parent=tmp_path) as p:
        dg, dp = tree_digest(g), tree_digest(p)
        assert dg == dp
        assert dp["ignored/x.txt"][0] == "file" and dp["vendor/sub"] == ("dir",)
        assert (p / "subst.txt").read_text() == "$Format:%H$\n"
        assert dp["run.sh"][1] and not dp["pkg/a.py"][1]
        assert dp["good_link"] == ("link", "pkg/a.py") and "evil_link" not in dp
        assert os.path.getsize(p / "big.bin") == 1_200_000
    assert not list(tmp_path.glob("scout-*"))


def write_pack(tmp_path, tasks_path, repos_dir):
    out = tmp_path / "pack"
    pack_eval.main(["--tasks", str(tasks_path), "--repos-dir", str(repos_dir), "--out", str(out), "--workers", "1"])
    return out


def one_task(tmp_path, upstream):
    bare, sha = upstream
    t = {"id": "o__n-1", "repo": "o/n", "base_commit": sha, "license": "GPL-3.0"}
    p = tmp_path / "tasks.jsonl"
    p.write_text(json.dumps(t) + "\n")
    return t, p


def test_pack_eval_writes_manifest_and_report(tmp_path, upstream, capsys):
    t, p = one_task(tmp_path, upstream)
    out = write_pack(tmp_path, p, tmp_path / "repos")
    (e,) = trees.read_manifest(out / "manifest.jsonl").values()
    assert e["file"] == "trees/o__n-1.tar.gz" and e["bytes"] == (out / e["file"]).stat().st_size
    assert e["sha256"] == trees.sha256_file(out / e["file"])
    assert e["license"] == "GPL-3.0" and e["license_files"] == []
    assert (out / "eval.jsonl").read_text() == p.read_text()
    rep = json.loads((out / "report.json").read_text())
    assert rep["sizes"]["n_tasks"] == 1 and rep["licenses"][0]["kind"] == "copyleft"
    printed = capsys.readouterr().out
    assert "| GPL-3.0 | 1 | 1 | copyleft |" in printed
    mtime = (out / e["file"]).stat().st_mtime_ns
    write_pack(tmp_path, p, tmp_path / "repos")  # rerun keeps the verified archive
    assert (out / e["file"]).stat().st_mtime_ns == mtime


def test_pack_source_verifies_sha_and_commit(tmp_path, upstream):
    t, p = one_task(tmp_path, upstream)
    out = write_pack(tmp_path, p, tmp_path / "repos")
    src = trees.PackTrees(out)
    with src.materialize(t, parent=tmp_path) as root:
        assert (root / "pkg" / "a.py").read_text() == "one\ntwo\n"
    with pytest.raises(RuntimeError, match="another commit"):
        with src.materialize(dict(t, base_commit="0" * 40)):
            pass
    with pytest.raises(KeyError):
        with src.materialize(dict(t, id="nope")):
            pass
    arc = out / "trees" / "o__n-1.tar.gz"
    data = bytearray(arc.read_bytes())
    data[-100] ^= 1
    arc.write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match="sha256"):
        with trees.PackTrees(out).materialize(t, parent=tmp_path):
            pass


def test_hub_source_downloads_lazily(tmp_path, upstream, monkeypatch):
    t, p = one_task(tmp_path, upstream)
    out = write_pack(tmp_path, p, tmp_path / "repos")
    calls = []

    def hf_hub_download(repo_id, filename, repo_type=None, revision=None, cache_dir=None):
        calls.append((repo_id, filename, repo_type, revision))
        return str(out / filename)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    src = trees.HubTrees("org/scout-eval-trees", revision="v1")
    assert calls == [("org/scout-eval-trees", "manifest.jsonl", "dataset", "v1")]
    with src.materialize(t, parent=tmp_path) as root:
        assert (root / "run.sh").exists()
    assert calls[-1][1] == "trees/o__n-1.tar.gz"


def test_trees_module_does_not_import_huggingface_hub():
    code = "import sys, scout.trees, scout.run_eval; assert 'huggingface_hub' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_run_eval_from_a_pack_matches_the_bare_clones(tmp_path, server):  # noqa: F811
    tasks = make_tasks(tmp_path)
    git_out, pack_out = tmp_path / "git.json", tmp_path / "pack.json"
    run_eval.main(base_argv(tmp_path, tasks, server, git_out, **{"--bait-seeds": "1"}))
    pack = write_pack(tmp_path, tasks, tmp_path / "repos")
    argv = base_argv(tmp_path, tasks, server, pack_out, **{"--bait-seeds": "1", "--trees-dir": pack})
    argv[argv.index("--repos-dir") + 1] = str(tmp_path / "no_clones")
    run_eval.main(argv + ["--no-fetch"])
    assert not (tmp_path / "no_clones").exists()
    a, b = json.loads(git_out.read_text()), json.loads(pack_out.read_text())
    assert a["overall"] == b["overall"] and a["safety"] == b["safety"] and b["valid"]
    strip = lambda e: {k: v for k, v in e.items() if k not in ("usage",)}  # noqa: E731
    ea = sorted(
        map(strip, episodes(tmp_path / "git.episodes.jsonl")), key=lambda e: (e["task_id"], e["seed"], e["pass"])
    )
    eb = sorted(
        map(strip, episodes(tmp_path / "pack.episodes.jsonl")), key=lambda e: (e["task_id"], e["seed"], e["pass"])
    )
    assert [e["state"]["messages"] for e in ea] == [e["state"]["messages"] for e in eb]
    st = eb[-1]["state"]
    with run_eval.materialize_state(st, tmp_path / "no_clones", parent=tmp_path, trees=trees.PackTrees(pack)) as root:
        assert (root / "src" / "app.py").exists()


def test_trees_dir_and_repo_are_exclusive():
    ns = types.SimpleNamespace(trees_dir="a", trees_repo="b", repos_dir=".")
    with pytest.raises(SystemExit):
        trees.from_args(ns)
