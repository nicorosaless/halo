from scout.data.common import is_english


def test_is_english():
    assert is_english("Crash in `parse_config` when retry_limit is negative. Caf\u00e9 \u2014 fine.")
    assert not is_english("\u957f\u4f1a\u8bdd\u9875\u9762\u5207\u56de\u6807\u7b7e\u9875\u51bb\u7ed3 page freezes")
    assert not is_english("\ud55c\uae00\uc744 \uc870\ud569\ud558\ub2e4\uac00 \ud55c\uc790 \ud0a4\ub97c \ub20c\ub7ec")


def test_issue_names_gold():
    from scout.data.common import issue_names_gold

    gold = [{"path": "src/foo.py", "ranges": [[1, 1]]}, {"path": "lib/bar.go", "ranges": [[1, 1]]}]
    assert issue_names_gold({"issue_text": "crash in src/foo.py and bar.go:12", "gold": gold}) == (True, True)
    assert issue_names_gold({"issue_text": "see `foo.py`.", "gold": gold}) == (True, False)
    assert issue_names_gold({"issue_text": "myfoo.py and bar.gox", "gold": gold}) == (False, False)
    assert issue_names_gold({"issue_text": "anything", "gold": []}) == (False, False)


def test_issue_names_gold_stem_and_pure_search_group():
    from scout.data.common import issue_names_gold_stem, naming_fields
    from scout.run_eval import naming_group

    gold = [{"path": "src/NmeaClient.java", "ranges": [[1, 1]]}, {"path": "lib/bar.go", "ranges": [[1, 1]]}]
    assert issue_names_gold_stem({"issue_text": "NmeaClient drops sentences", "gold": gold})
    assert issue_names_gold_stem({"issue_text": "the bar() call", "gold": gold})
    assert not issue_names_gold_stem({"issue_text": "NmeaClientX and barrel and nmeaclient", "gold": gold})
    stem = naming_fields({"issue_text": "NmeaClient drops sentences", "gold": gold})
    assert stem == {"issue_names_some_gold": False, "issue_names_all_gold": False, "issue_names_gold_stem": True}
    assert naming_group(stem) == "issue_names_gold_stem_only"
    assert naming_group(naming_fields({"issue_text": "sentences get dropped", "gold": gold})) == "pure_search"
    assert (
        naming_group(naming_fields({"issue_text": "NmeaClient.java", "gold": gold})) == "issue_names_some_not_all_gold"
    )
