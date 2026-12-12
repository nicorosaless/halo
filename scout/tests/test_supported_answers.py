"""Supported answers (scout.train.supported_answers): a gold file is cited only when one of its gold lines was shown
(by a read or on a grep match line), its ranges are its gold regions cut to the shown lines, the caps drop runs
rather than merge them, and the answer parses back to what was meant."""

import copy
import json

from scout import episode as E
from scout import grade as G
from scout.train import supported_answers as SA
from scout.train import turn_coverage as TC
from scout.train import v7_audit as AU


def test_only_files_with_a_shown_gold_line_are_cited_and_ranges_are_cut_to_what_was_shown():
    gold = [
        {"path": "a.py", "ranges": [[10, 12], [20, 20]]},  # one region 10-20 (hunks 8 lines apart)
        {"path": "b.py", "ranges": [[5, 5]]},
        {"path": "c.py", "ranges": [[1, 3]]},
    ]
    shown = {"a.py": set(range(1, 16)) | {19, 20}, "b.py": {4, 6}, "c.py": {2}}
    text, cites = SA.supported_answer(gold, shown)
    assert text == "a.py:10-15,19-20\nc.py:2"
    assert cites == [("a.py", [(10, 15), (19, 20)]), ("c.py", [(2, 2)])]
    entries = G.parse_answer(text)
    assert {(e["path"], e["start"], e["end"]) for e in entries} == {("a.py", 10, 15), ("a.py", 19, 20), ("c.py", 2, 2)}


def test_nothing_supported_gives_no_answer():
    assert SA.supported_answer([{"path": "a.py", "ranges": [[10, 12]]}], {"a.py": {1, 2}}) == ("", [])


def test_caps_keep_the_longest_runs_and_never_cite_an_unshown_line():
    gold = [{"path": "a.py", "ranges": [[1, 40]]}]
    shown = {"a.py": {1, 2, 3, 5, 7, 9, 10, 12, 14, 15, 16, 17, 20}}
    text, cites = SA.supported_answer(gold, shown, max_ranges=3)
    assert cites == [("a.py", [(1, 3), (9, 10), (14, 17)])]
    many = [{"path": f"f{i}.py", "ranges": [[1, 1]]} for i in range(10)]
    _, cites = SA.supported_answer(many, {f"f{i}.py": {1} for i in range(10)}, max_files=8)
    assert [p for p, _ in cites] == [f"f{i}.py" for i in range(8)]


def test_shown_lines_read_grep_and_ignore_failures():
    calls = [
        {"name": "read", "args": {"path": "./a.py", "start": 3}, "output": "3: x\n4: y\n[lines 3-4 of 9]"},
        {"name": "grep", "args": {"pattern": "z"}, "output": "b.py:7: z = 1\nc/d.py:2: z"},
        {"name": "read", "args": {"path": "e.py"}, "output": "Error: no such file"},
        {"name": "read", "args": {"path": "src"}, "output": "Directory listing:\na.py"},
    ]
    assert SA.shown_lines(calls) == {"a.py": {3, 4}, "b.py": {7}, "c/d.py": {2}}


def _call(name, args, i=0):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_the_prompt_parser_of_the_audit_agrees_with_the_tool_records(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "core.py").write_text("".join(f"line {i}\n" for i in range(1, 300)))
    (tmp_path / "src" / "util.py").write_text("import os\nfrob = 1\n")
    task = {"id": "t", "repo": "o/r", "base_commit": "0" * 40, "issue_text": "frob", "gold": []}
    st = E.new_state(task, E.EpisodeConfig(), root=tmp_path)
    turns = [
        {"role": "assistant", "content": "", "tool_calls": [_call("grep", {"patterns": ["frob", "line 1[0-2]$"], "glob": "src"}), _call("read", {"path": "src/core.py", "start": 250})]},
        {"role": "assistant", "content": "", "tool_calls": [_call("read", {"ranges": [{"path": "src/util.py"}, {"path": "src/core.py", "start": 5, "end": 7}, {"path": "nope.py"}]})]},
        {"role": "assistant", "content": "", "tool_calls": [_call("glob", {"pattern": "**/*.py"}), _call("read", {"path": "src/core.py", "start": 900})]},
    ]
    for m in turns:
        TC._step(st, tmp_path, copy.deepcopy(m))
    from_records = SA.shown_lines(st["tool_calls"])
    from_prompt = AU.shown_in_prompt(st["messages"])
    assert from_prompt == from_records
    assert from_prompt["src/core.py"] == set(range(250, 300)) | {5, 6, 7, 10, 11, 12}
    ok, _ = AU.answer_supported("src/core.py:5-7,250\nsrc/util.py:2", st["messages"])
    assert ok
    ok, problems = AU.answer_supported("src/core.py:4-7", st["messages"])
    assert not ok and "1 lines not shown" in problems[0]
    assert not AU.answer_supported("src/other.py:1", st["messages"])[0]
    assert not AU.answer_supported("src/core.py", st["messages"])[0]  # no range: the whole file was not shown


# -- mode t3g ------------------------------------------------------------------------------------------------


def _t3g(gold, calls):
    return SA.supported_answer(gold, SA.shown_lines(calls), anchors=SA.first_shown(calls))


def test_t3g_cites_a_gold_file_read_without_its_gold_lines_at_the_reads_first_line():
    gold = [{"path": "a.py", "ranges": [[10, 12]]}, {"path": "b.py", "ranges": [[200, 210]]}]
    calls = [
        {"name": "read", "args": {"path": "a.py"}, "output": "".join(f"{i}: x\n" for i in range(1, 16)) + "[lines 1-15 of 40]"},
        {"name": "read", "args": {"path": "b.py", "start": 30}, "output": "30: y\n31: y\n[lines 30-31 of 400]"},
        {"name": "read", "args": {"path": "b.py", "start": 5}, "output": "5: y\n[lines 5-5 of 400]"},
    ]
    text, cites = _t3g(gold, calls)
    assert cites == [("a.py", [(10, 12)]), ("b.py", [(30, 30)])]  # the first read of b.py, not the lowest line
    assert text == "a.py:10-12\nb.py:30"
    assert SA.supported_answer(gold, SA.shown_lines(calls)) == ("a.py:10-12", [("a.py", [(10, 12)])])  # t0 unchanged


def test_t3g_cites_a_gold_file_only_hit_by_grep_at_the_first_hit_line():
    gold = [{"path": "src/c.py", "ranges": [[50, 60]]}]
    calls = [
        {"name": "grep", "args": {"pattern": "q"}, "output": "src/c.py:7: q = 1\nsrc/c.py:3: q\nother.py:1: q"},
        {"name": "grep", "args": {"pattern": "r"}, "output": "src/c.py:2: r"},
    ]
    assert _t3g(gold, calls) == ("src/c.py:7", [("src/c.py", [(7, 7)])])
    # a read shown later wins over the grep hit: the read start is the anchor whenever the file was read
    calls.append({"name": "read", "args": {"path": "src/c.py", "start": 20}, "output": "20: z\n[lines 20-20 of 90]"})
    assert _t3g(gold, calls)[1] == [("src/c.py", [(20, 20)])]


def test_t3g_never_cites_a_file_seen_only_in_a_glob_a_listing_or_a_failed_read():
    gold = [{"path": "d.py", "ranges": [[1, 3]]}, {"path": "pkg/e.py", "ranges": [[4, 4]]}]
    calls = [
        {"name": "glob", "args": {"pattern": "**/*.py"}, "output": "d.py\npkg/e.py"},
        {"name": "read", "args": {"path": "pkg"}, "output": "Directory listing:\ne.py"},
        {"name": "read", "args": {"path": "d.py", "start": 900}, "output": "[file has 12 lines]"},
        {"name": "read", "args": {"path": "pkg/e.py"}, "output": "Error: timed out"},
    ]
    assert SA.first_shown(calls) == {}
    assert _t3g(gold, calls) == ("", [])


def test_t3g_answers_are_supported_by_the_prompt_the_audit_parses(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "core.py").write_text("".join(f"line {i}\n" for i in range(1, 300)))
    (tmp_path / "src" / "util.py").write_text("import os\nfrob = 1\n")
    (tmp_path / "src" / "only_glob.py").write_text("pass\n")
    task = {"id": "t", "repo": "o/r", "base_commit": "0" * 40, "issue_text": "frob", "gold": []}
    st = E.new_state(task, E.EpisodeConfig(), root=tmp_path)
    turns = [
        {"role": "assistant", "content": "", "tool_calls": [_call("grep", {"pattern": "frob", "glob": "src"}), _call("glob", {"pattern": "src/*.py"})]},
        {"role": "assistant", "content": "", "tool_calls": [_call("read", {"path": "src/core.py", "start": 100, "end": 120})]},
    ]
    for m in turns:
        TC._step(st, tmp_path, copy.deepcopy(m))
    gold = [
        {"path": "src/core.py", "ranges": [[10, 14]]},  # read, gold lines not shown
        {"path": "src/util.py", "ranges": [[1, 1]]},  # grep hit on line 2 only
        {"path": "src/only_glob.py", "ranges": [[1, 1]]},  # glob only
    ]
    text, cites = SA.supported_answer(gold, SA.shown_lines(st["tool_calls"]), anchors=SA.first_shown(st["tool_calls"]))
    assert cites == [("src/core.py", [(100, 100)]), ("src/util.py", [(2, 2)])]
    ok, problems = AU.answer_supported(text, st["messages"])
    assert ok, problems
