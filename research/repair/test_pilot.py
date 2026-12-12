import json
from pathlib import Path
import pytest
from run import apply, excerpt, rank, unpack
from report import render


def test_exact_edits_do_not_escape_or_modify_unselected_files():
    files = {"a.py": "a\na\nb\n", "b.py": "x"}

    def edit(path, old, new):
        return {"path": path, "old": old, "new": new}

    for path, old in [("a.py", "a"), ("b.py", "x"), ("../p", "x"), ("a.py", "")]:
        assert apply(files, ["a.py"], {"edits": [edit(path, old, "z")]}) == {}
    changes = apply(
        files, ["a.py"], {"edits": [edit("a.py", "b", "d"), edit("a.py", "d", "y")]}
    )
    assert changes == {"a.py": "a\na\ny\n"}


def test_rank_and_bounded_snippets():
    files = {"x.py": "pass", "table.py": "class Table: pass"}
    assert rank(files, "broken Table")[0][0] == "table.py"
    source = "".join(f"{i}\n" for i in range(1, 201))
    part = excerpt("x.py", source, "x.py:154-157", {}, 150)
    assert "154\n" in part and "1\n2\n" not in part
    assert unpack("X") == {}
    assert unpack('```json\n{"edits":[]}\n```') == {"edits": []}


def test_no_missing_or_duplicate_arms():
    p = Path(__file__).parent
    data = json.loads((p / "observations.json").read_text())
    assert render(data) == (p / "report.md").read_text()
    data["observations"].pop()
    with pytest.raises(AssertionError):
        render(data)
