import os
import subprocess

import pytest

from scout import repos


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def upstream(tmp_path):
    src = tmp_path / "upstream"
    src.mkdir()
    git(src, "init", "-q", "-b", "main")
    git(src, "config", "user.email", "t@example.com")
    git(src, "config", "user.name", "t")
    git(src, "config", "uploadpack.allowAnySHA1InWant", "true")
    (src / "pkg").mkdir()
    (src / "pkg" / "a.py").write_text("one\ntwo\nthree\n")
    (src / "README.md").write_text("hello\n")
    os.symlink("/etc/hostname", src / "evil_link")
    os.symlink("pkg/a.py", src / "good_link")
    git(src, "add", "-A")
    git(src, "commit", "-qm", "first")
    first = git(src, "rev-parse", "HEAD")
    (src / "pkg" / "a.py").write_text("one\nTWO\nthree\nfour\n")
    git(src, "commit", "-qam", "second")
    second = git(src, "rev-parse", "HEAD")
    return src, first, second


def test_ensure_commit_fetches_only_what_is_asked(tmp_path, upstream):
    src, first, second = upstream
    rdir = tmp_path / "repos"
    bare = repos.ensure_commit(rdir, "org/name", first, url=f"file://{src}")
    assert bare == rdir / "org__name.git"
    assert repos.has_commit(bare, first)
    assert not repos.has_commit(bare, second)
    repos.ensure_commit(rdir, "org/name", second, url=f"file://{src}")
    assert repos.has_commit(bare, second)


def test_list_files_and_line_counts(tmp_path, upstream):
    src, first, second = upstream
    bare = repos.ensure_commit(tmp_path / "r", "o/n", second, url=f"file://{src}")
    files = repos.list_files(bare, second)
    assert "pkg/a.py" in files and "README.md" in files
    assert repos.line_counts(bare, second, ["pkg/a.py", "README.md", "missing.py"]) == {"pkg/a.py": 4, "README.md": 1}


def test_materialize_and_cleanup(tmp_path, upstream):
    src, first, second = upstream
    bare = repos.ensure_commit(tmp_path / "r", "o/n", first, url=f"file://{src}")
    with repos.materialize(bare, first, parent=tmp_path) as root:
        root_s = str(root)
        assert (root / "pkg" / "a.py").read_text() == "one\ntwo\nthree\n"
        assert not (root / ".git").exists()
        assert not os.path.lexists(root / "evil_link")  # symlink out of the tree is dropped
        assert (root / "good_link").is_symlink()
    assert not os.path.exists(root_s)


def test_materialize_cleans_up_on_error(tmp_path, upstream):
    src, first, _ = upstream
    bare = repos.ensure_commit(tmp_path / "r", "o/n", first, url=f"file://{src}")
    with pytest.raises(RuntimeError):
        with repos.materialize(bare, first, parent=tmp_path) as root:
            kept = str(root)
            raise RuntimeError("boom")
    assert not os.path.exists(kept)


def test_materialize_keeps_export_ignore_and_build_dirs(tmp_path):
    src = tmp_path / "up"
    (src / ".phan").mkdir(parents=True)
    (src / "build").mkdir()
    (src / "node_modules" / "x").mkdir(parents=True)
    git(src, "init", "-q", "-b", "main")
    git(src, "config", "user.email", "t@example.com")
    git(src, "config", "user.name", "t")
    git(src, "config", "uploadpack.allowAnySHA1InWant", "true")
    (src / ".gitattributes").write_text(".phan export-ignore\nver.py export-subst\n")
    (src / ".phan" / "config.php").write_text("<?php return [];\n")
    (src / "build" / "gen.py").write_text("x = 1\n")
    (src / "node_modules" / "x" / "i.js").write_text("y\n")
    (src / "ver.py").write_text("V = '$Format:%H$'\n")
    git(src, "add", "-A")
    git(src, "commit", "-qm", "c")
    sha = git(src, "rev-parse", "HEAD")
    bare = repos.ensure_commit(tmp_path / "r", "o/n", sha, url=f"file://{src}")
    with repos.materialize(bare, sha, parent=tmp_path) as root:
        assert (root / ".phan" / "config.php").exists()
        assert (root / "ver.py").read_text() == "V = '$Format:%H$'\n"  # not substituted
        from scout.tools import Tools

        files = set(Tools(root).iter_files())
        assert {".phan/config.php", "build/gen.py", "node_modules/x/i.js"} <= files
        assert "build/gen.py:1: x = 1" in Tools(root).grep("x = 1")


def test_count_lines_matches_git_numbering():
    assert repos.count_lines(b"") == 0
    assert repos.count_lines(b"a\nb\nc") == 3
    assert repos.count_lines(b"a\nb\nc\n") == 3
    assert repos.count_lines(b"a\r\nb\fc\n") == 2


def test_materialize_from_many_threads_at_once(tmp_path, upstream):
    from concurrent.futures import ThreadPoolExecutor

    src, first, _ = upstream
    bare = repos.ensure_commit(tmp_path / "r", "o/n", first, url=f"file://{src}")
    (bare / "info" / "attributes").unlink(missing_ok=True)

    def one(_):
        with repos.materialize(bare, first, parent=tmp_path) as root:
            return (root / "pkg" / "a.py").read_text()

    for _ in range(5):
        (bare / "info" / "attributes").unlink(missing_ok=True)
        with ThreadPoolExecutor(8) as ex:
            assert set(ex.map(one, range(16))) == {"one\ntwo\nthree\n"}
    assert not list((bare / "info").glob("*.tmp"))
