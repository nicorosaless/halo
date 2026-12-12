import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from scout.tools import Tools


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src" / "pkg" / "sub").mkdir(parents=True)
    (root / "src" / "pkg" / "core.py").write_text("def alpha():\n    return 1\n\nALPHA = 2\n")
    (root / "src" / "pkg" / "sub" / "deep.py").write_text("x = alpha()\n")
    (root / "src" / "pkg" / "notes.txt").write_text("alpha in text\n")
    (root / "README.md").write_text("# alpha project\n")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "dep.py").write_text("alpha\n")
    (root / "big.py").write_text("".join(f"line {i}\n" for i in range(1, 501)))
    (root / "bin.dat").write_bytes(b"\x00\x01alpha")
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET alpha\n")
    os.symlink(outside, root / "escape.txt")
    os.symlink(root / "src" / "pkg" / "core.py", root / "inner_link.py")
    return root


def test_grep_basic(repo):
    out = Tools(repo).grep("alpha")
    assert "src/pkg/core.py:1: def alpha():" in out
    assert "src/pkg/sub/deep.py:1: x = alpha()" in out
    assert "README.md:1:" in out
    assert "node_modules/dep.py:1: alpha" in out  # everything git tracks is searchable
    assert "bin.dat" not in out
    assert "SECRET" not in out


def test_grep_double_star_includes_direct_children(repo):
    # Regression for the probe bug: dir/**/*.py must also match files directly under dir/.
    out = Tools(repo).grep("alpha", "src/pkg/**/*.py")
    assert "src/pkg/core.py:1:" in out
    assert "src/pkg/sub/deep.py:1:" in out
    assert "notes.txt" not in out


def test_grep_bare_extension_glob_matches_any_depth(repo):
    out = Tools(repo).grep("alpha", "*.py")
    assert "src/pkg/sub/deep.py" in out
    assert "README.md" not in out


def test_grep_directory_prefix_and_braces(repo):
    t = Tools(repo)
    out = t.grep("alpha", "src/pkg/sub")
    assert out.strip().splitlines() == ["src/pkg/sub/deep.py:1: x = alpha()"]
    out = t.grep("alpha", "**/*.{md,txt}")
    assert "README.md" in out and "notes.txt" in out and "core.py" not in out


def test_grep_invalid_regex_falls_back_to_literal(repo):
    (repo / "paren.py").write_text("call(alpha\n")
    out = Tools(repo).grep("call(alpha")
    assert "paren.py:1:" in out


def test_grep_limit_and_truncation_note(repo):
    out = Tools(repo, max_matches=5).grep("line")
    lines = out.splitlines()
    assert len([l for l in lines if l.startswith("big.py:")]) == 5
    assert lines[-1].startswith("[more than 5 matches") and "500" not in lines[-1]


def test_grep_no_match_and_empty_pattern(repo):
    t = Tools(repo)
    assert t.grep("zzz_not_there") == "No matches."
    assert t.grep("").startswith("Error:")


def test_glob(repo):
    t = Tools(repo)
    out = t.glob("src/**/*.py").splitlines()
    assert out == ["src/pkg/core.py", "src/pkg/sub/deep.py"]
    top = t.glob("*").splitlines()
    assert "src/" in top and "README.md" in top and "node_modules/" in top
    assert "escape.txt" not in top  # symlinks are hidden
    assert t.glob("*.nothing") == "No files matched."


def test_glob_bare_pattern_falls_back_to_recursive(repo):
    assert Tools(repo).glob("deep.py").splitlines() == ["src/pkg/sub/deep.py"]


def test_glob_limit(repo):
    for i in range(10):
        (repo / f"f{i}.py").write_text("")
    out = Tools(repo, max_paths=3).glob("*.py").splitlines()
    assert len(out) == 4 and "paths" in out[-1]


def test_read_range_and_limit(repo):
    t = Tools(repo, max_lines=200)
    out = t.read("big.py", 10, 12)
    assert out.splitlines()[:3] == ["10: line 10", "11: line 11", "12: line 12"]
    assert "[lines 10-12 of 500]" in out
    out = t.read("big.py", 1, 1000)
    body = [l for l in out.splitlines() if not l.startswith("[")]
    assert len(body) == 200 and "truncated" in out
    assert "[lines 1-200 of 500" in t.read("big.py")


def test_read_directory_lists_entries(repo):
    out = Tools(repo).read("src/pkg")
    assert "core.py" in out and "sub/" in out


@pytest.mark.parametrize("bad", ["/etc/passwd", "../outside.txt", "src/../../outside.txt", "escape.txt"])
def test_read_rejects_paths_outside_root(repo, bad):
    out = Tools(repo).read(bad)
    assert out.startswith("Error:")
    assert "SECRET" not in out
    assert str(repo) not in out  # never leak the local path


def test_read_symlink_inside_root_is_allowed(repo):
    assert "def alpha" in Tools(repo).read("inner_link.py")


def test_glob_and_grep_reject_escapes(repo):
    t = Tools(repo)
    assert t.glob("../*").startswith("Error:")
    assert t.glob("/etc/*").startswith("Error:")
    assert t.grep("SECRET", "../*").startswith("Error:")


def test_read_errors_are_messages(repo):
    t = Tools(repo)
    assert t.read("missing.py").startswith("Error:")
    assert t.read("bin.dat").startswith("Error:")
    assert t.read("big.py", "x", 3).startswith("Error:")
    assert t.read("big.py", 900).startswith("[file has 500 lines")


def test_run_dispatch_and_log(repo):
    t = Tools(repo)
    assert "def alpha" in t.run("read", {"path": "src/pkg/core.py"})
    assert t.run("rm", {}).startswith("Error:")
    assert t.run("read", "not a dict").startswith("Error:")
    assert t.run("grep", {"pattern": "alpha", "glob": "*.md"}).startswith("README.md")


def test_specs_names():
    from scout.tools import TOOL_SPECS

    assert [s["function"]["name"] for s in TOOL_SPECS] == ["grep", "glob", "read"]


# --- time limit: no tool call takes longer than the limit or hangs a thread ---


def test_catastrophic_regex_is_stopped(repo):
    (repo / "evil.py").write_text("a" * 40 + "!\n")
    t = Tools(repo, timeout=1.0)
    t0 = time.monotonic()
    out = t.run("grep", {"pattern": "(a+)+$", "glob": "evil.py"})
    took = time.monotonic() - t0
    assert out.startswith("Error:") and "1 seconds" in out
    assert took < 1.5, took


def test_catastrophic_glob_is_stopped(repo):
    (repo / ("a" * 120 + ".py")).write_text("x\n")
    t = Tools(repo, timeout=1.0)
    t0 = time.monotonic()
    out = t.run("glob", {"pattern": "*a*a*a*a*a*a*a*a*a*a*a*a*b"})
    assert time.monotonic() - t0 < 1.5
    assert out.startswith("Error:") or "partial" in out


def test_parallel_hung_calls_do_not_block_the_pool(repo):
    (repo / "evil.py").write_text("a" * 40 + "!\n")
    t = Tools(repo, timeout=1.0)
    t0 = time.monotonic()
    with ThreadPoolExecutor(4) as ex:
        outs = list(ex.map(lambda _: t.run("grep", {"pattern": "(a+)+$"}), range(4)))
    assert all(o.startswith("Error:") for o in outs)
    assert time.monotonic() - t0 < 3.0


def test_grep_stops_at_the_match_limit_without_counting(repo):
    for i in range(30):
        (repo / f"m{i:02d}.py").write_text("alpha\n" * 5)
    out = Tools(repo, max_matches=7).grep("alpha", "m*.py")
    lines = out.splitlines()
    assert lines[:7] == [f"m00.py:{i}: alpha" for i in range(1, 6)] + ["m01.py:1: alpha", "m01.py:2: alpha"]
    assert lines[7] == "[more than 7 matches; showing the first 7. Narrow the pattern or restrict it with glob.]"
    assert len(lines) == 8
    exact = Tools(repo, max_matches=150).grep("alpha", "m*.py")
    assert len(exact.splitlines()) == 150 and "more than" not in exact


def test_grep_budget_is_files_and_bytes_in_a_fixed_order(repo):
    for i in range(30):
        (repo / f"m{i:02d}.py").write_text("x" * 1000 + "\nalpha\n")
    by_files = Tools(repo, max_scan_files=4).grep("alpha", "m*.py")
    assert by_files.splitlines()[:-1] == [f"m{i:02d}.py:2: alpha" for i in range(4)]
    assert "stopped after scanning 4 files" in by_files and "partial" in by_files
    by_bytes = Tools(repo, max_scan_bytes=5000).grep("alpha", "m*.py")
    assert len(by_bytes.splitlines()) == 6 and "partial" in by_bytes  # 5 files of 1007 chars reach 5000
    assert Tools(repo, max_scan_files=4).grep("nothing", "m*.py").startswith("No matches. [search stopped")


def test_glob_stops_at_the_path_limit_and_the_entry_budget(repo):
    for i in range(30):
        (repo / f"m{i:02d}.py").write_text("x\n")
    out = Tools(repo, max_paths=5).glob("m*.py")
    assert out.splitlines() == [f"m{i:02d}.py" for i in range(5)] + [
        "[more than 5 paths; showing the first 5. Narrow the pattern.]"
    ]
    out = Tools(repo, max_scan_entries=10).glob("**/*.py")
    assert out.endswith("[listing stopped after 10 paths; results are partial. Narrow the pattern.]")


def test_same_call_same_output_under_concurrency(tmp_path):
    root = tmp_path / "big"
    for d in range(20):
        (root / f"d{d:02d}").mkdir(parents=True)
        for f in range(100):
            body = "".join(f"line {k} value_{(d * 100 + f + k) % 97} {'pad' * 20}\n" for k in range(60))
            (root / f"d{d:02d}" / f"f{f:03d}.py").write_text(body)
    t = Tools(root, max_scan_bytes=3_000_000)
    calls = [
        ("grep", {"pattern": "value_42 "}),
        ("grep", {"pattern": "(?i)VALUE_1[0-9] pad"}),
        ("grep", {"pattern": "value_9[0-6]", "glob": "d1*/**"}),
        ("glob", {"pattern": "**/f0[0-4]*.py"}),
        ("grep", {"pattern": "nothing here"}),
        ("read", {"path": "d03/f050.py", "start": 10, "end": 20}),
        ("grep", {"pattern": "line 59 "}),
        ("glob", {"pattern": "d0*"}),
    ]
    alone = [t.run(n, a) for n, a in calls]
    assert any("partial" in o for o in alone) and any("more than" in o for o in alone)
    for _ in range(2):
        with ThreadPoolExecutor(8) as ex:
            together = list(ex.map(lambda c: t.run(*c), calls * 2))
        assert together == alone * 2


def test_run_uses_python_regex_syntax(repo):
    out = Tools(repo).run("grep", {"pattern": r"x = (?P<n>alp)ha\(\)", "glob": "src/**/*.py"})
    assert out.splitlines() == ["src/pkg/sub/deep.py:1: x = alpha()"]


def test_dollar_matches_line_ends_in_crlf_files(repo):
    (repo / "win.py").write_bytes(b"def handler():\r\n    return broken\r\nx = 1\r\n")
    t = Tools(repo)
    assert t.grep(r"broken$", "win.py") == "win.py:2:     return broken"
    assert t.grep(r"^x = 1$", "win.py") == "win.py:3: x = 1"
    assert t.read("win.py").splitlines()[1] == "2:     return broken"


# --- several operations in one call ---


def test_plan_ops_scalar_list_and_mixed():
    from scout.tools import plan_ops

    assert plan_ops("grep", {"pattern": "a"}) == ([{"pattern": "a"}], False)
    assert plan_ops("grep", {"pattern": "a", "patterns": ["b", "c"], "glob": "*.py"}) == (
        [{"pattern": "a", "glob": "*.py"}, {"pattern": "b", "glob": "*.py"}, {"pattern": "c", "glob": "*.py"}],
        True,
    )
    assert plan_ops("grep", {"patterns": "solo"}) == ([{"pattern": "solo"}], True)
    assert plan_ops("grep", {"patterns": {"x": 1}}) == "Error: patterns must be a list"
    assert plan_ops("grep", {}) == ([{"pattern": None}], False)
    assert plan_ops("glob", {"patterns": ["*.py", "*.md"]}) == ([{"pattern": "*.py"}, {"pattern": "*.md"}], True)
    assert plan_ops("read", {"path": "a.py", "start": 3}) == ([{"path": "a.py", "start": 3}], False)
    assert plan_ops("read", {"ranges": [{"path": "a.py", "start": 1, "end": 9}, "b.py", 7]}) == (
        [{"path": "a.py", "start": 1, "end": 9}, {"path": "b.py"}, {"path": None}],
        True,
    )
    assert plan_ops("read", {"ranges": []}) == ([{"path": None}], True)
    assert plan_ops("read", "x") == "Error: arguments must be a JSON object"


def test_listed_call_groups_outputs_under_headers(repo):
    t = Tools(repo)
    out = t.run("grep", {"patterns": ["alpha", "zzz_nothing"], "glob": "src/**/*.py"})
    first, second = out.split("\n\n")
    assert first == '=== grep "alpha" in "src/**/*.py" ===\n' + t.grep("alpha", "src/**/*.py")
    assert second == '=== grep "zzz_nothing" in "src/**/*.py" ===\nNo matches.'
    out = t.run("read", {"ranges": [{"path": "src/pkg/core.py", "start": 1, "end": 2}, {"path": "nope.py"}]})
    assert out.split("\n\n") == [
        "=== read src/pkg/core.py:1-2 ===\n" + t.read("src/pkg/core.py", 1, 2),
        "=== read nope.py ===\nError: file not found: nope.py",
    ]
    assert t.run("glob", {"patterns": ["*.md"]}) == '=== glob "*.md" ===\n' + t.glob("*.md")


def test_scalar_call_output_is_unchanged(repo):
    t = Tools(repo)
    assert t.run("grep", {"pattern": "alpha"}) == t.grep("alpha")
    assert t.run("read", {"path": "src/pkg/core.py", "start": 2}) == t.read("src/pkg/core.py", 2)


def test_run_ops_respects_the_budget(repo):
    t = Tools(repo)
    res = t.run_ops("glob", {"patterns": ["*", "src/*", "src/**", "*.md"]}, budget=2)
    assert [a for a, _ in res["ops"]] == [{"pattern": "*"}, {"pattern": "src/*"}] and res["dropped"] == 2
    assert t.run("glob", {"patterns": ["*", "*.md"]}, budget=1).endswith(
        "[1 more operation(s) of this call were not run.]"
    )
    assert t.run_ops("grep", {"patterns": 3})["error"] == "Error: patterns must be a list"


def test_each_operation_has_its_own_time_limit(repo):
    (repo / "evil.py").write_text("a" * 40 + "!\n")
    t = Tools(repo, timeout=1.0)
    t0 = time.monotonic()
    out = t.run("grep", {"patterns": ["(a+)+$", "alpha"]})
    assert time.monotonic() - t0 < 2.5
    first, second = out.split("\n\n", 1)
    assert "took longer than 1 seconds" in first and "alpha" in second and "Error" not in second


def test_output_limits_per_line_and_per_operation(tmp_path):
    from scout.tools import TOOL_SPECS, Tools, tool_specs

    (tmp_path / "a.py").write_text("".join(f"line {i} " + "x" * 50 + "\n" for i in range(1, 101)))
    t = Tools(tmp_path, max_lines=10, max_line_chars=12, max_op_chars=None)
    out = t.read("a.py")
    assert out.splitlines()[0] == "1: line 1 xxxxx" and out.endswith("[lines 1-10 of 100]")
    capped = Tools(tmp_path, max_op_chars=300).run("read", {"path": "a.py"})
    assert len(capped) < 400 and capped.endswith(
        "[output cut at 300 characters; ask for fewer lines or a narrower pattern]"
    )
    assert Tools(tmp_path, max_op_chars=300).limits()["max_op_chars"] == 300 and "max_op_chars" not in t.limits()
    assert tool_specs() == TOOL_SPECS
    specs = {s["function"]["name"]: s["function"]["description"] for s in tool_specs(40, 50, 120)}
    assert "up to 40 matches" in specs["grep"] and "up to 50 paths" in specs["glob"] and "120 lines" in specs["read"]
