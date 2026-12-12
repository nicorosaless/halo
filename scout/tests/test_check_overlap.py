import json

from scout.data import check_overlap as C

LONG = (
    "When the parser reads a config file with nested tables and an empty array the loader crashes "
    "with a KeyError instead of returning defaults for the missing section of the document"
)


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_clean_split(tmp_path):
    tr = write(tmp_path / "tr.jsonl", [{"id": "a", "repo": "alpha/x", "issue_text": LONG}])
    ev = write(
        tmp_path / "ev.jsonl",
        [{"id": "b", "repo": "beta/y", "issue": 3, "issue_text": "Totally different bug about rendering"}],
    )
    rep = C.check(tr, ev)
    assert rep["ok"] and not rep["shared_repos"] and not rep["shared_orgs"] and not rep["near_duplicates"]


def test_detects_repo_org_issue_and_near_duplicates(tmp_path):
    tr = write(
        tmp_path / "tr.jsonl",
        [
            {"id": "a", "repo": "Alpha/x", "issue_text": LONG},
            {"id": "c", "repo": "gamma/z", "issue_text": "unrelated text about logging levels in the cli tool"},
        ],
    )
    ev = write(
        tmp_path / "ev.jsonl",
        [
            {"id": "b", "repo": "alpha/other", "issue": 1, "issue_text": LONG.replace("crashes", "fails")},
            {"id": "d", "repo": "gamma/z", "issue": 2, "issue_text": "see https://github.com/gamma/z/issues/9 again"},
        ],
    )
    rep = C.check(tr, ev)
    assert not rep["ok"]
    assert rep["shared_repos"] == ["gamma/z"]
    assert rep["shared_orgs"] == ["alpha", "gamma"]
    assert rep["near_duplicates"][0]["train"] == "a" and rep["near_duplicates"][0]["eval"] == "b"
    assert rep["eval_links_to_train_repos"] == [{"eval": "d", "repo": "gamma/z"}]
