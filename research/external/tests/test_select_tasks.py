"""Exclusion rules of the external Loc-Bench selection, without network or clones."""

from research.external.locbench import select_tasks as S

LONG = "The parser crashes when the config file has a trailing comma after the last entry in the list section"


def ours():
    tasks = [
        {"repo": "Acme/widgets", "issue_text": "Widgets fail to render when the theme sets a negative margin value"},
        {"repo": "other/tool", "issue_text": LONG},
    ]
    return S.Ours(tasks, pool_repos={"PoolOrg/lib"})


def test_repo_and_org_rules_in_order():
    o = ours()
    assert o.text_rule("acme/WIDGETS", LONG + " x") == "repo_in_our_tasks"
    assert o.text_rule("poolorg/lib", "y " * 40) == "repo_in_mining_pool"
    assert o.text_rule("acme/other-repo", "z " * 40) == "org_shared"
    assert o.text_rule("PoolOrg/else", "z " * 40) == "org_shared"


def test_link_to_our_repo():
    text = "Same bug as https://github.com/poolorg/lib/issues/12, happens on every start of the service here"
    assert ours().text_rule("fresh/repo", text) == "links_to_our_repo"


def test_same_and_near_duplicate_text():
    o = ours()
    assert o.text_rule("fresh/repo", LONG.upper() + "!!") == "same_issue_text"
    near = LONG + " and also when the file ends without a newline"
    assert o.max_jaccard(near) >= S.NEAR_DUP
    assert o.text_rule("fresh/repo", near) == "near_duplicate"


def test_short_and_non_english_and_kept():
    o = ours()
    assert o.text_rule("fresh/repo", "Crash on start") == "short_issue"
    assert o.text_rule("fresh/repo", "Ошибка при запуске сервиса после обновления конфигурации на новой версии") == (
        "not_english"
    )
    assert o.text_rule("fresh/repo", "A completely unrelated report about the login page timing out after an hour") is None


def test_repo_cap_is_fixed_by_hash_not_input_order():
    ids = [f"r__x-{i}" for i in range(7)]
    a = S.apply_repo_cap({"r/x": ids, "s/y": ["s__y-1"]})
    b = S.apply_repo_cap({"r/x": list(reversed(ids)), "s/y": ["s__y-1"]})
    assert a == b
    assert len(a) == S.PER_REPO + 1
    assert set(sorted(ids, key=S.cap_order)[: S.PER_REPO]) <= a
