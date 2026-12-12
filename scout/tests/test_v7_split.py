"""The large-repository dev slice (scout.train.v7_split): quotas follow the eval's language shares within what is
available, repositories leave training whole, and the choice depends only on the seed and the repository names."""

from collections import Counter

from scout.train import v7_split as S


def _t(i, repo, lang, files, n_gold=1):
    return {"id": f"{repo}-{i}", "repo": repo, "language": lang, "repo_files": files, "n_gold": n_gold}


def test_quotas_follow_eval_shares_and_spread_what_a_language_lacks():
    q = S.quotas(Counter({"rust": 6, "go": 3, "ruby": 1}), {"rust": 100, "go": 100}, 9)
    assert q == {"rust": 6, "go": 3}  # ruby has no candidates: its share goes to the others
    q = S.quotas(Counter({"rust": 5, "go": 5}), {"rust": 2, "go": 100}, 10)
    assert q == {"rust": 2, "go": 8}  # rust is capped by what exists
    assert sum(S.quotas(Counter({"a": 1, "b": 1, "c": 1}), {"a": 9, "b": 9, "c": 9}, 10).values()) == 10


def test_a_held_out_repository_leaves_training_whole_and_only_large_trees_form_the_slice():
    train = [_t(i, "o/big", "go", 900) for i in range(3)] + [_t(9, "o/big", "go", 100)]
    train += [_t(i, f"o/r{i}", "go", 800) for i in range(10)] + [_t(0, "o/small", "go", 50)]
    pick = S.choose(train, [{"language": "go"}] * 5, n=3)
    held = set(pick["repos"])
    assert {t["id"] for t in train if t["repo"] in held} == set(pick["excluded"])
    assert all(t["repo_files"] >= S.MIN_FILES for t in train if t["id"] in set(pick["dev_large"]))
    if "o/big" in held:
        assert "o/big-9" in pick["excluded"] and "o/big-9" not in pick["dev_large"]
    assert "o/small" not in held


def test_the_choice_is_fixed_by_the_seed():
    train = [_t(i, f"o/r{i}", "rust" if i % 2 else "go", 600 + i) for i in range(40)]
    ev = [{"language": "rust"}] * 3 + [{"language": "go"}]
    a = S.choose(train, ev, n=8)
    assert a == S.choose(list(reversed(train)), ev, n=8)
    assert a != S.choose(train, ev, n=8, seed="other")
    langs = Counter(t["language"] for t in train if t["id"] in set(a["dev_large"]))
    assert langs == {"rust": 6, "go": 2}


def test_language_distance():
    assert S.language_distance({"a": 1.0}, {"a": 1.0}) == 0
    assert S.language_distance({"a": 1.0}, {"b": 1.0}) == 1
