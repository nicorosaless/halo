"""What one exploration turn found of the gold: the pure part of scout.train.turn_coverage."""

from scout.train import turn_coverage as TC

GOLD = [{"path": "src/a.py", "ranges": [[10, 19]]}, {"path": "src/b.py", "ranges": [[1, 5]]}]


def op(name, args, output):
    return {"name": name, "args": args, "output": output}


def read_out(start, end, n=300):
    return "".join(f"{i}: x\n" for i in range(start, end + 1)) + f"[lines {start}-{end} of {n}]"


def test_grep_surfaces_a_gold_path_only_as_the_whole_path_of_a_match():
    out = "lib/src/a.py:3: x\nsrc/a.pyx:4: y\nsrc/a.py.bak:5: z\nsrc/c.py:1: src/a.py:7: w"
    assert TC.turn_coverage(GOLD, [], [op("grep", {"pattern": "x"}, out)])["surfaced"] == []
    out += "\nsrc/a.py:12: v"
    assert TC.turn_coverage(GOLD, [], [op("grep", {"pattern": "x"}, out)])["surfaced"] == ["src/a.py"]


def test_glob_surfaces_a_gold_path_only_as_a_whole_line():
    out = "src/\nsrc/a.py.orig\nsrc/b.pyi\n[more than 80 paths; showing the first 80. Narrow the pattern.]"
    assert TC.turn_coverage(GOLD, [], [op("glob", {"pattern": "src/*"}, out)])["surfaced"] == []
    assert TC.turn_coverage(GOLD, [], [op("glob", {"pattern": "src/*"}, out + "\nsrc/b.py")])["surfaced"] == [
        "src/b.py"
    ]


def test_a_successful_read_surfaces_its_file_and_reads_the_lines_its_footer_names():
    cov = TC.turn_coverage(GOLD, [], [op("read", {"path": "./src/a.py", "start": 15}, read_out(15, 214))])
    assert cov["surfaced"] == ["src/a.py"]
    assert cov["new_lines"] == 5  # gold lines 15-19


def test_a_failed_read_surfaces_nothing():
    cov = TC.turn_coverage(GOLD, [], [op("read", {"path": "src/a.py"}, "Error: file not found: src/a.py")])
    assert cov["surfaced"] == [] and cov["new_lines"] == 0


def test_a_read_past_the_end_surfaces_the_file_without_lines():
    cov = TC.turn_coverage(GOLD, [], [op("read", {"path": "src/a.py", "start": 900}, "[file has 300 lines]")])
    assert cov["surfaced"] == ["src/a.py"] and cov["new_lines"] == 0


def test_a_directory_listing_surfaces_the_gold_files_it_lists():
    out = "Directory listing:\na.py\nb.py/\nc.py"
    cov = TC.turn_coverage(GOLD, [], [op("read", {"path": "src/"}, out)])
    assert cov["surfaced"] == ["src/a.py"]


def test_a_read_cut_before_its_footer_reads_the_numbered_lines_it_shows():
    out = "10: a\n11: b\n12: c\n[output cut at 30 characters; ask for fewer lines or a narrower pattern]"
    assert TC.turn_coverage(GOLD, [], [op("read", {"path": "src/a.py", "start": 10}, out)])["new_lines"] == 3


def test_a_path_seen_in_an_earlier_turn_is_not_newly_surfaced():
    before = [op("glob", {"pattern": "**"}, "src/a.py\nsrc/b.py")]
    cov = TC.turn_coverage(GOLD, before, [op("read", {"path": "src/a.py"}, read_out(1, 200))])
    assert cov["surfaced"] == [] and cov["new_lines"] == 10


def test_lines_read_in_an_earlier_turn_are_not_newly_read():
    before = [op("read", {"path": "src/a.py", "start": 1, "end": 14}, read_out(1, 14))]
    cov = TC.turn_coverage(GOLD, before, [op("read", {"path": "src/a.py"}, read_out(1, 200))])
    assert cov["new_lines"] == 5  # 15-19; 10-14 were read before


def test_lines_read_twice_in_the_same_turn_count_once():
    turn = [op("read", {"path": "src/a.py"}, read_out(1, 200)), op("read", {"path": "src/a.py"}, read_out(10, 30))]
    assert TC.turn_coverage(GOLD, [], turn)["new_lines"] == 10


def test_the_top_level_listing_counts_as_seen_before_the_first_turn():
    gold = [{"path": "setup.py", "ranges": [[1, 2]]}]
    turn = [op("glob", {"pattern": "*.py"}, "setup.py")]
    assert TC.turn_coverage(gold, [], turn, listing=["setup.py", "src/"])["surfaced"] == []
    assert TC.turn_coverage(gold, [], turn, listing=["src/"])["surfaced"] == ["setup.py"]


def test_shares_are_over_all_gold_files_and_lines():
    turn = [op("read", {"path": "src/b.py"}, read_out(1, 3, n=3))]
    cov = TC.turn_coverage(GOLD, [], turn)
    assert cov["gold_files"] == 2 and cov["gold_lines"] == 15
    assert cov["surfaced_share"] == 0.5
    assert cov["read_share"] == 3 / 15


def test_listing_entries_come_from_the_first_user_message():
    text = "Repository: o/r (checked out ...).\nTop-level entries:\nsetup.py\nsrc/\n\nIssue:\nsetup.py is broken"
    assert TC.listing_entries(text) == ["setup.py", "src/"]
    assert TC.listing_entries("Repository: o/r\n\nIssue:\nx") == []
