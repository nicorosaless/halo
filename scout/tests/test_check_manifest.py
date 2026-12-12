"""competition/scout/check_manifest.py: every number of SUBMISSION.md, integers included, is one the manifest holds,
and integers that are part of a name, a date or a list number are not taken for numbers."""

import importlib.util

import pytest
from repo_root import ROOT

pytest.importorskip("yaml")

_spec = importlib.util.spec_from_file_location("check_manifest", ROOT / "competition/scout/check_manifest.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def test_integers_that_carry_meaning_are_found():
    text = "198 held-out tasks, 3 seeds, 1,518 optimizer steps, after step 400, 25 rather than 20 of 594, (4 turns"
    assert M.integers(text) == [198, 3, 1518, 400, 25, 20, 594, 4]


@pytest.mark.parametrize(
    "text",
    [
        "Qwen3.5 9B and Ministral 3-8B on one H200",
        "checkpoint-300 of an 800-step schedule",
        "licence CC-BY-4.0 or Apache-2.0, image hopper-1.3.0",
        "accepted by @nicorosaless, 2026-12-08",
        "CodeScout (arXiv 2603.17829), commit 4a6c0a6, results/qwen3.5-9b.md",
        "1. first item\n2. second item\n  10. nested item",
        "file F1 and line F0.5, a +0.0369 difference",
    ],
)
def test_integers_inside_names_dates_versions_and_list_numbers_are_not_numbers(text):
    assert M.integers(text) == []


def _check(manifest_text, description):
    manifest = {"schema": 1, "description": manifest_text, "run": {"minutes": 30}}
    errors, _, _ = M.check({"schema": 1, "description": "", "run": {"minutes": 0}}, manifest, description=description)
    return [e for e in errors if e.startswith("SUBMISSION.md")]


def test_an_integer_of_the_page_missing_from_the_manifest_is_an_error():
    page = "The adapter is checkpoint-300 of a run that degrades after step 400; about 30 minutes per seed."
    assert _check("Step 300 was chosen on dev.", page) == ["SUBMISSION.md: 400 is not a number the manifest holds"]
    assert _check("The run degrades after step 400.", page) == []


def test_integers_and_thousands_match_in_either_spelling():
    assert _check("One epoch, 1,518 optimizer steps.", "It trained for 1,518 steps.") == []
    assert _check("One epoch of 1518 steps.", "It trained for 1,518 steps.") == []
    assert _check("One epoch.", "It trained for 1,518 steps.") == [
        "SUBMISSION.md: 1518 is not a number the manifest holds"
    ]


BATTERY = {
    "entries": {
        "touches_target": {"provisional": False, "provisional_reasons": []},
        "heldout5": {"provisional": True, "provisional_reasons": ["the 140 dev tasks, not the official eval tasks"]},
    }
}


def test_a_provisional_battery_entry_is_a_note_while_drafting_and_an_error_when_final():
    template = {"schema": 1, "extra": {}}
    manifest = {"schema": 1, "extra": {"model": "m"}}
    batteries = {"results/battery-m.json": BATTERY}
    errors, notes, _ = M.check(template, manifest, batteries=batteries)
    assert not [e for e in errors if "provisional" in e]
    assert notes[0] == "results/battery-m.json: entry heldout5 is provisional (the 140 dev tasks, not the official eval tasks)"
    errors, _, _ = M.check(template, manifest, batteries=batteries, final=True)
    assert "results/battery-m.json: entry heldout5 is provisional (the 140 dev tasks, not the official eval tasks)" in errors
    assert not [e for e in errors if "touches_target" in e]
