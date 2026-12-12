import subprocess

from scout import repos
from scout.data.validate_tasks import removed_lines, validate
from scout.patch import gold_from_patch


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def test_validate_real_diff(tmp_path):
    up = tmp_path / "up"
    up.mkdir()
    git(up, "init", "-q", "-b", "main")
    git(up, "config", "user.email", "t@example.com")
    git(up, "config", "user.name", "t")
    git(up, "config", "uploadpack.allowAnySHA1InWant", "true")
    (up / "m.py").write_text("".join(f"v{i} = {i}\n" for i in range(1, 21)))
    git(up, "add", "-A")
    git(up, "commit", "-qm", "base")
    base = git(up, "rev-parse", "HEAD").strip()
    lines = (up / "m.py").read_text().splitlines(keepends=True)
    lines[4] = "v5 = 50\n"
    lines.insert(12, "new = 1\n")
    lines.append("tail = 1\n")
    (up / "m.py").write_text("".join(lines))
    patch = git(up, "diff", base)
    assert removed_lines(patch) == {"m.py": {5: "v5 = 5"}}
    bare = repos.ensure_commit(tmp_path / "r", "o/n", base, url=f"file://{up}")
    nl = repos.line_counts(bare, base, ["m.py"])
    gold = gold_from_patch(patch, nlines=nl)
    assert gold == [{"path": "m.py", "ranges": [[5, 5], [12, 13], [20, 20]]}]
    task = {"repo": "o/n", "base_commit": base, "patch": patch, "gold": gold}
    assert validate(task, tmp_path / "r") == []
    bad = dict(task, gold=[{"path": "m.py", "ranges": [[19, 21]]}])
    assert validate(bad, tmp_path / "r")


def test_regold_applies_current_rules(tmp_path):
    from scout.data.regold import regold

    up = tmp_path / "up"
    (up / "pkg").mkdir(parents=True)
    git(up, "init", "-q", "-b", "main")
    git(up, "config", "user.email", "t@example.com")
    git(up, "config", "user.name", "t")
    git(up, "config", "uploadpack.allowAnySHA1InWant", "true")
    (up / "pkg" / "context.go").write_text("package pkg\n\nvar A = 1\n")
    (up / "pkg" / "old.go").write_text("package pkg\n\nvar B = 2\n")
    git(up, "add", "-A")
    git(up, "commit", "-qm", "base")
    base = git(up, "rev-parse", "HEAD").strip()
    (up / "pkg" / "context.go").write_text("package pkg\n\nvar A = 3\n")
    (up / "pkg" / "old.go").unlink()
    git(up, "add", "-A")
    patch = git(up, "diff", "--cached", base)
    repos.ensure_commit(tmp_path / "r", "o/n", base, url=f"file://{up}")
    task = {
        "id": "t",
        "repo": "o/n",
        "base_commit": base,
        "patch": patch,
        "issue_text": "A is wrong in context.go",
        "gold": [],
    }
    new, why = regold(task, tmp_path / "r")
    assert why == "changed"
    assert new["gold"] == [
        {"path": "pkg/context.go", "ranges": [[3, 3]]},
        {"path": "pkg/old.go", "ranges": [], "deleted": True},
    ]
    assert new["issue_names_some_gold"] and not new["issue_names_all_gold"]
    assert validate(new, tmp_path / "r") == []


def _repo_with(tmp_path, files, changes):
    up = tmp_path / "up"
    up.mkdir()
    git(up, "init", "-q", "-b", "main")
    git(up, "config", "user.email", "t@example.com")
    git(up, "config", "user.name", "t")
    git(up, "config", "uploadpack.allowAnySHA1InWant", "true")
    for p, text in files.items():
        (up / p).parent.mkdir(parents=True, exist_ok=True)
        (up / p).write_text(text)
    git(up, "add", "-A")
    git(up, "commit", "-qm", "base")
    base = git(up, "rev-parse", "HEAD").strip()
    for p, text in changes.items():
        (up / p).write_text(text)
    git(up, "add", "-A")
    patch = git(up, "diff", "--cached", base)
    repos.ensure_commit(tmp_path / "r", "o/n", base, url=f"file://{up}")
    return {"id": "t", "repo": "o/n", "base_commit": base, "patch": patch, "issue_text": "x", "gold": []}


def test_regold_makes_tests_generated_and_oversized_files_neutral(tmp_path):
    from scout.data.regold import regold

    big = "x = 1\n" * 200_000  # 1.2 MB
    task = _repo_with(
        tmp_path,
        {
            "src/a.py": "a = 1\n",
            "src/big.py": big,
            "src/tests.rs": "fn t() {}\n",
            "api/zz_generated.deepcopy.go": "package api\n",
            "README.md": "hi\n",
        },
        {
            "src/a.py": "a = 2\n",
            "src/big.py": "y = 2\n" + big[6:],
            "src/tests.rs": "fn u() {}\n",
            "api/zz_generated.deepcopy.go": "package api\n// x\n",
            "README.md": "ho\n",
        },
    )
    new, why = regold(task, tmp_path / "r")
    assert new["gold"] == [{"path": "src/a.py", "ranges": [[1, 1]]}]
    assert new["neutral"] == ["README.md", "api/zz_generated.deepcopy.go", "src/big.py", "src/tests.rs"]


def test_regold_drops_tasks_without_gold_or_with_gold_on_an_empty_file(tmp_path):
    from scout.data.regold import regold

    task = _repo_with(tmp_path, {"src/a.py": "", "README.md": "hi\n"}, {"src/a.py": "a = 1\n"})
    assert regold(task, tmp_path / "r") == (None, "gold on an empty file")
    task2 = dict(task, patch=task["patch"].split("diff --git")[0])
    assert regold(task2, tmp_path / "r") == (None, "no gold file")
