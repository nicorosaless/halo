"""Counting rules of scout.analysis (fast, standard library and a temporary tree only)."""

from __future__ import annotations

from scout.analysis import core as C
from scout.analysis import treescan as TS
from scout.tools import Tools

GOLD = [{"path": "src/a.py", "ranges": [[10, 12]]}, {"path": "src/b.py", "ranges": [[5, 5]]}]


def op(turn, name, args, output, i=0, **kw):
    return {"turn": turn, "call": 0, "op": i, "name": name, "args": args, "output": output, **kw}


def read_out(a, b, n=100):
    return "".join(f"{i}: x\n" for i in range(a, b + 1)) + f"[lines {a}-{b} of {n}]"


def test_op_outcome_kinds():
    assert C.op_outcome(op(1, "grep", {"pattern": "x"}, "No matches."))["empty"]
    t = C.op_outcome(
        op(1, "grep", {"pattern": "x"}, "a.py:1: x\nb.py:2: x\n[more than 60 matches; showing the first 60. Narrow]")
    )
    assert t["truncated"] and t["items"] == 2
    e = C.op_outcome(
        op(1, "grep", {"pattern": "x"}, "Error: the tool call took longer than 10 seconds and was stopped.")
    )
    assert e["error"] and e["timeout"]
    r = C.op_outcome(
        op(
            1,
            "read",
            {"path": "a.py", "start": 1, "end": 400},
            read_out(1, 200, 900)[:-1] + "; truncated to 200 lines]",
        )
    )
    assert r["truncated"] and len(r["lines"]) == 200
    assert C.op_outcome(op(1, "read", {"path": "a.py", "start": 900}, "[file has 10 lines]"))["empty"]


def test_trace_surfacing_rules():
    calls = [
        op(1, "grep", {"pattern": "foo"}, "lib/src/a.py:3: x\nother.py:4: see src/b.py here"),  # neither counts
        op(1, "glob", {"pattern": "**/b.py"}, "src/b.py", i=1),
        op(2, "read", {"path": "./src/a.py", "start": 1, "end": 11}, read_out(1, 11)),
        {
            "turn": 2,
            "call": 1,
            "name": "read",
            "args": {"path": "src/b.py"},
            "output": "Error: the budget of 8 operations per turn is used up; this call was not run.",
        },
    ]
    tr = C.trace(calls, GOLD)
    assert tr["first"]["src/b.py"] == {"turn": 1, "index": 1}
    assert tr["first"]["src/a.py"] == {"turn": 2, "index": 2}
    assert tr["read"] == {"src/a.py"} and 11 in tr["shown"]["src/a.py"]
    assert C.trace([], GOLD, listing=["src/a.py", "README.md"])["first"]["src/a.py"]["turn"] == 0


def test_funnel_stages():
    calls = [
        op(1, "glob", {"pattern": "src/*"}, "src/a.py\nsrc/b.py"),
        op(2, "read", {"path": "src/a.py", "start": 1, "end": 9}, read_out(1, 9)),
    ]
    tr = C.trace(calls, GOLD)
    assert C.funnel(GOLD, [], tr) == {"src/a.py": "read_no_gold_lines", "src/b.py": "surfaced_not_read"}
    calls.append(op(3, "read", {"path": "src/a.py", "start": 9, "end": 30}, read_out(9, 30)))
    tr = C.trace(calls, GOLD)
    assert C.funnel(GOLD, [], tr)["src/a.py"] == "gold_lines_read_not_cited"
    miss = [{"path": "src/a.py", "start": 40, "end": 50}, {"path": "src/b.py", "start": 1, "end": 5}]
    assert C.funnel(GOLD, miss, tr) == {"src/a.py": "cited_miss", "src/b.py": "cited_hit"}
    whole = [{"path": "src/a.py", "start": None, "end": None}]
    assert C.funnel(GOLD, whole, C.trace([], GOLD))["src/a.py"] == "cited_hit"
    assert C.funnel(GOLD, [], C.trace([], GOLD))["src/b.py"] == "never_surfaced"


def test_budget_counts():
    calls = [
        op(1, "grep", {"pattern": "x"}, "No matches.", dropped=2),
        op(1, "grep", {"pattern": "x"}, "No matches.", i=1),
        op(1, "read", {"path": "src/z.py", "start": 1, "end": 5}, read_out(1, 5), i=2),
        op(2, "read", {"path": "src/z.py", "start": 2, "end": 4}, read_out(2, 4)),
        {
            "turn": 2,
            "call": 1,
            "name": "glob",
            "args": {"pattern": "*"},
            "output": "Error: the budget of 8 operations per turn is used up; this call was not run.",
        },
    ]
    b = C.budget(calls, GOLD)
    assert b["1"]["ops"] == 3 and b["1"]["grep"] == 2 and b["1"]["empty"] == 2 and b["1"]["duplicate"] == 1
    assert b["1"]["ops_dropped"] == 2 and b["1"]["reads_nongold"] == 1 and b["1"]["lines_read"] == 5
    assert b["2"]["reads_no_new_line"] == 1 and b["2"]["calls_over_budget"] == 1 and b["2"]["ops"] == 1


def test_oracles():
    gold = [{"path": "a.py", "ranges": [[10, 12]]}, {"path": "b.py", "ranges": [[50, 60]]}]
    calls = [
        op(1, "read", {"path": "a.py", "start": 1, "end": 30}, read_out(1, 30)),
        op(1, "read", {"path": "b.py", "start": 1, "end": 20}, read_out(1, 20), i=1),
    ]
    tr = C.trace(calls, gold)
    cands = C.oracle_candidates(gold, tr)
    assert cands["a.py"] == [{"path": "a.py", "start": 10, "end": 12}]
    assert cands["b.py"] == [{"path": "b.py", "start": 1, "end": 1}]
    best = C.best_answer(cands, gold, nlines={"a.py": 100, "b.py": 100})
    assert set(best["files"]) == {"a.py", "b.py"}
    m = best["metrics"]
    assert m["file_f1"] == 1.0 and m["complete_and_tight"] and m["line_precision"] == 3 / 4
    # a gold file only listed by a glob is cited without a range only in the surfaced oracle
    tr2 = C.trace([op(1, "glob", {"pattern": "*"}, "a.py\nb.py")], gold)
    assert C.oracle_candidates(gold, tr2) == {}
    assert C.oracle_candidates(gold, tr2, allow_surfaced=True)["a.py"][0]["start"] is None
    assert C.best_answer({}, gold)["reward"] == 0.0


def test_answer_variants():
    gold = [{"path": "a.py", "ranges": [[10, 12]]}]
    entries = [{"path": "a.py", "start": 1, "end": 100}, {"path": "z.py", "start": 1, "end": 5}]
    v = C.answer_variants(entries, gold, nlines={"a.py": 200, "z.py": 10})
    assert v["perfect_ranges"] > v["actual"] and v["drop_wrong"] > v["actual"]
    assert abs(v["files_perfect"] - (0.7 + 0.3 * v["line_f05"])) < 1e-12


def test_cap_intervals_and_issue_terms():
    assert C.cap_intervals([[1, 1], [3, 3], [10, 10]], 2) == [[1, 3], [10, 10]]
    terms = dict(
        C.issue_terms(
            'Crash in `parse_config` from src/io/load.py, see Domain.Real and "Invalid key value"; e.g. plain words'
        )
    )
    assert terms["src/io/load.py"] == "path" and terms["parse_config"] == "code_span"
    assert terms["Invalid key value"] == "quoted" and terms["Domain.Real"] == "identifier"
    assert "plain" not in terms and "e.g" not in terms and "load.py" not in terms


def test_regex_literals_and_classify():
    assert C.regex_literals(r"def\s+parse_config\(") == ["def", "parse_config("]
    assert C.regex_literals("foo|bar_baz") == ["foo", "bar_baz"]
    issue = "The `parse_config` call fails with Invalid key value in loader"
    assert C.classify_op({"name": "grep", "args": {"pattern": "parse_config"}}, issue) == "grep_identifier_from_issue"
    assert C.classify_op({"name": "grep", "args": {"pattern": "Invalid key"}}, issue) == "grep_phrase_from_issue"
    assert C.classify_op({"name": "grep", "args": {"pattern": "loader"}}, issue) == "grep_word_from_issue"
    assert C.classify_op({"name": "grep", "args": {"pattern": "Loader"}}, issue) == "grep_word_from_issue_other_case"
    assert C.classify_op({"name": "grep", "args": {"pattern": "settings"}}, issue) == "grep_term_not_in_issue"
    assert C.classify_op({"name": "glob", "args": {"pattern": "**/*loader*.py"}}, issue) == "glob_name_from_issue"
    assert C.classify_op({"name": "glob", "args": {"pattern": "src/**/*.py"}}, issue) == "glob_structural"
    assert C.term_used("parse_config", "code_span", [op(1, "grep", {"pattern": r"def parse_config\b"}, "No matches.")])


def test_walk_key_matches_tools_order(tmp_path):
    for p in ["b.py", "a/z.py", "a/b/c.py", "a/a.txt", "ab/x.py", "A/q.py"]:
        f = tmp_path / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x\n")
    files = list(Tools(tmp_path).iter_files())
    assert sorted(files, key=TS.walk_key) == files


def test_term_scan_shown_cap():
    paths = ["a.py", "g.py"]
    texts = {"a.py": "foo\n" * 70, "g.py": "foo\n"}
    order, cut = TS.scan_order(paths, texts)
    r = TS.term_scan("foo", "identifier", order, cut, paths, ["g.py"])
    assert r["n_files"] == 2 and r["gold_hit"] == ["g.py"] and r["gold_shown"] == []
    r = TS.term_scan("x/g.py", "path", order, cut, paths, ["g.py"])
    assert r["gold_shown"] == ["g.py"]


def test_grep_lines_and_surfaced_paths():
    gold = [{"path": "src/a.py", "ranges": [[10, 12]]}]
    calls = [
        op(1, "grep", {"pattern": "foo"}, "src/a.py:11: foo()\nlib/x.py:3: foo"),
        op(1, "glob", {"pattern": "src/*"}, "src/a.py\nsrc/sub/\nsrc/c.py", i=1),
        op(2, "read", {"path": "docs"}, "Directory listing:\nguide.md\nimg/"),
    ]
    assert C.grep_hits(calls) == {"src/a.py": {11}, "lib/x.py": {3}}
    assert C.surfaced_paths(calls, ["README.md", "src/"]) == {
        "README.md",
        "src/a.py",
        "lib/x.py",
        "src/c.py",
        "docs/guide.md",
    }
    tr = C.trace(calls, gold)
    assert C.oracle_candidates(gold, tr) == {}
    assert C.oracle_candidates(gold, tr, grep_lines=C.grep_hits(calls)) == {
        "src/a.py": [{"path": "src/a.py", "start": 11, "end": 11}]
    }
