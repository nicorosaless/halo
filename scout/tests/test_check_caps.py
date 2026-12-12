import pytest

from scout import grade as G
from scout.data import check_caps as C


def scattered_gold():
    """6 files with 5 hunks each, 30 lines apart (the reviewer's Vigil-SOC shape), plus one with 12."""
    gold = [{"path": f"f{i}.py", "ranges": [[10 + 30 * k, 11 + 30 * k] for k in range(5)]} for i in range(5)]
    gold.append({"path": "big.py", "ranges": [[5 + 40 * k, 6 + 40 * k] for k in range(12)]})
    nlines = {g["path"]: 600 for g in gold} | {f"d{i}.py": 300 for i in range(8)}
    return gold, nlines, [f"d{i}.py" for i in range(8)]


def test_best_answer_within_the_caps_beats_lazy_answers():
    gold, nlines, decoys = scattered_gold()
    r = C.check_task(gold, nlines, decoys)
    assert not r["fits"] and r["n_regions_max"] == 12
    assert r["best"] >= max(r["bare"], r["bare_pad"], r["best_pad"], r["exact"])
    assert r["best"] > 0.9


def test_fit_bridges_the_smallest_gaps_and_can_drop_regions():
    regs = [[1, 2], [5, 6], [100, 101], [200, 200], [300, 301], [400, 401], [500, 501], [503, 504]]
    assert C.fit(regs, 0) == [[1, 6], [100, 101], [200, 200], [300, 301], [400, 401], [500, 504]]
    assert len(C.fit(regs, 2)) == 6 and [200, 200] not in C.fit(regs, 2)


def test_gold_that_fits_scores_1():
    gold = [{"path": "a.py", "ranges": [[3, 4], [30, 30]]}, {"path": "old.py", "ranges": [], "deleted": True}]
    r = C.check_task(gold, {"a.py": 50, "old.py": 10, "d.py": 10}, ["d.py"])
    assert r["fits"] and r["best"] == pytest.approx(1.0) and r["bare"] < 1.0


def test_parsed_best_answer_respects_the_caps():
    gold, nlines, _ = scattered_gold()
    text, _ = C.best_answer(gold, nlines)
    ents = G.parse_answer(text)
    per = {}
    for e in ents:
        per.setdefault(e["path"], []).append(e)
    assert len(per) <= G.MAX_FILES and all(len(v) <= G.MAX_RANGES for v in per.values())
    assert len(per["big.py"]) == G.MAX_RANGES
