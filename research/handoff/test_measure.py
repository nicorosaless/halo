from measure import handoff, score


def test_repeated_lines_do_not_consume_the_budget_twice():
    entries = [
        {"path": "a", "start": 10, "end": 11},
        {"path": "a", "start": 20, "end": 22},
        {"path": "b", "start": None, "end": None},
    ]
    assert list(handoff(entries, {"a": 24, "b": 10}, 25)) == [
        *(("a", i) for i in range(1, 25)),
        ("b", 1),
    ]


def test_bounded_reach_counts_each_required_file():
    row = {
        "gold": [
            {"path": "a", "ranges": [[7, 10]]},
            {"path": "b", "ranges": [[12, 12]]},
        ]
    }
    entries = [{"path": p, "start": None, "end": None} for p in ["unknown", "a", "b"]]
    assert score(row, entries, {"a": 100, "b": 40}) == [0, 1, 80, 1, 1, 140, 1, 1, 140]
    assert score(row, [], {}) == [0] * 9
