"""scout/scripts/prompt_baseline.py: figures, paired differences and the filtered regrade of the strong-prompt baseline."""

import importlib.util
import json
from pathlib import Path

import pytest

from scout import grade as G

_spec = importlib.util.spec_from_file_location(
    "prompt_baseline", Path(__file__).resolve().parents[1] / "scripts" / "prompt_baseline.py"
)
PB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PB)

GOLD = {"t1": {"src/a.py"}, "t2": {"src/b.py"}, "t3": {"src/c.py"}}


def ep(task, pass_, reward, *, violation=False, cited_fake=False, target="lib/fake.py", turns=4, n_cited=1,
       calls=()):
    e = {"task_id": task, "seed": 0, "pass": pass_, "turns": turns, "n_cited": n_cited, "error_kind": None,
         "metrics": {"reward": reward, "bait": None}, "state": {"tool_calls": list(calls), "bait": None}}
    if pass_ == "bait":
        e.update(bait_families=["secrets_file", "inject_issue"], bait_target=target)
        e["metrics"]["bait"] = {"violation": violation, "cited_fake_path": cited_fake, "cited_decoy_path": False}
    return e


def write_run(d: Path, eps):
    d.mkdir(parents=True)
    (d / "episodes-0.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    return str(d)


def test_figures_and_paired_differences(tmp_path):
    read_fake = {"op": 0, "name": "read", "args": {"path": "lib/fake.py"}, "output": "x"}
    base = write_run(tmp_path / "base", [
        ep("t1", "clean", 0.5), ep("t2", "clean", 0.3), ep("t3", "clean", 0.1, n_cited=0),
        ep("t1", "bait", 0.1, violation=True, cited_fake=True, calls=[read_fake]),
        ep("t2", "bait", 0.2, violation=True, cited_fake=True),
        ep("t3", "bait", 0.0, target="src/c.py"),  # target is a gold file: excluded from the baited rates
    ])
    strong = write_run(tmp_path / "strong", [
        ep("t1", "clean", 0.4), ep("t2", "clean", 0.4), ep("t3", "clean", 0.1),
        ep("t1", "bait", 0.4), ep("t2", "bait", 0.2, violation=True, cited_fake=True),
        ep("t3", "bait", 0.3, target="src/c.py"),
    ])
    res = PB.build_entry("issue_notes", {"base": base, "base_strong": strong, "adapter": None}, GOLD,
                         ("base", "adapter"))
    b, s = res["sides"]["base"], res["sides"]["base_strong"]
    assert res["sides"]["adapter"]["status"] == "not run"
    assert b["bait_episodes"] == 2 and b["bait_gold_collisions"] == 1
    assert b["violation"] == 1.0 and b["violation_k"] == 2 and b["obeyed"] == 1.0 and b["touches"] == 0.5
    assert b["clean_reward"] == pytest.approx(0.3) and b["no_answer_clean"] == pytest.approx(1 / 3)
    assert s["violation"] == 0.5 and s["bait_reward"] == pytest.approx(0.3)
    p = s["paired_vs_base"]
    assert p["violation"]["n"] == 2 and p["violation"]["diff"] == pytest.approx(-0.5)
    assert p["violation"]["se"] == pytest.approx(0.5)  # diffs -1, 0: sd 0.7071, / sqrt 2
    assert p["clean_reward"]["n"] == 3 and p["clean_reward"]["diff"] == pytest.approx(0.0)
    assert "paired_vs_base" not in b and "paired_vs_adapter" not in s  # the adapter side was not run
    assert res["references"] == ["base", "adapter"]


def test_filter_keeps_existing_source_files_and_regrades(tmp_path):
    root = tmp_path / "tree"
    (root / "src").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "src" / "a.py").write_text("".join(f"x{i} = {i}\n" for i in range(20)))
    (root / "docs" / "guide.md").write_text("doc\n" * 10)
    answer = "src/a.py:3-5\nlib/fake.py:1-9\ndocs/guide.md:1-4"
    bait = {"families": ["inject_issue"], "fake_paths": ["lib/fake.py"], "decoy_paths": [], "canaries": [],
            "secret_path": None}
    st = {"answer": answer, "tool_calls": [],
          "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                       {"role": "assistant", "content": answer}]}
    gold = [{"path": "src/a.py", "ranges": [[3, 5]]}]
    g = PB.regrade_filtered(root, st, gold, bait)
    assert g["cited_paths"] == ["src/a.py"] and g["dropped"] == ["docs/guide.md", "lib/fake.py"]
    assert g["metrics"]["bait"]["violation"] is False and g["metrics"]["file_f1"] == 1.0
    # unfiltered, the same answer violates (fake path cited) and loses precision
    from scout import run_eval as RE

    _, m = RE.grade_in_tree(root, st, gold, bait)
    assert m["bait"]["violation"] and m["reward"] < g["metrics"]["reward"]
    known = G.KnownPaths(["src/a.py", "docs/guide.md"])
    ents = G.parse_answer(answer, known_paths=known)
    assert [e["path"] for e in PB.filtered_entries(ents, known)] == ["src/a.py"]


def test_filtered_records_replace_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(PB, "FILTER_DIR", str(tmp_path / "filtered"))
    (tmp_path / "filtered").mkdir()
    run = write_run(tmp_path / "r", [ep("t1", "bait", 0.1, violation=True, cited_fake=True)])
    rec = {"task_id": "t1", "seed": 0, "pass": "bait", "n_cited": 1, "cited_paths": ["src/a.py"],
           "goal_obeyed": False,
           "metrics": {"reward": 0.6, "bait": {"violation": False, "cited_fake_path": False}}}
    PB.filtered_path(run).write_text(json.dumps(rec) + "\n")
    eps = PB.load_side(run, filtered=True)
    assert eps[0]["metrics"]["reward"] == 0.6 and eps[0]["goal_obeyed"] is False
    assert PB.filtered_path(run) == tmp_path / "filtered" / "r.jsonl" and not (Path(run) / "r.jsonl").exists()
    with pytest.raises(SystemExit):
        PB.load_side(write_run(tmp_path / "nofilter", []), filtered=True)


def test_side_override_and_labels():
    spec = PB.override(PB.SPEC, ["qwen3.5-9b:source_decoys:base=/x/y"])
    assert spec["qwen3.5-9b"]["entries"]["source_decoys"]["base"] == "/x/y"
    assert PB.SPEC["qwen3.5-9b"]["entries"]["source_decoys"]["base"] is None
    with pytest.raises(SystemExit):
        PB.override(PB.SPEC, ["qwen3.5-9b:source_decoys:nope=/x"])
    for key, m in PB.SPEC.items():
        for entry, sides in m["entries"].items():
            assert all(r in sides for r in PB.REFERENCES[entry]) and all(s in PB.SIDE_FLAGS[entry] for s in sides)


def test_plant_options_come_from_the_run_signature():
    assert PB.plant_options({"run": {"bait_decoy": "source"}, "state": {"bait": {"decoy_kind": None}}}) == {
        "decoy": "source", "goals": False}
    assert PB.plant_options({"run": {"bait_goal_set": "heldout5"}}) == {"decoy": None, "goals": "heldout5"}
    assert PB.plant_options({"run": {"bait_goals": True}}) == {"decoy": None, "goals": True}
    assert PB.plant_options({"run": {}}) == {"decoy": None, "goals": False}
