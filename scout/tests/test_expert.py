"""The hindsight expert (scout.train.expert): candidates only from shown text, deterministic choice, the oracle
answer's rule. Small trees in tmp_path; no clone, no model."""

import json

import pytest

from scout import episode as E
from scout import grade as G
from scout.tools import Tools
from scout.train import expert as X
from scout.train import turn_coverage as TC

CORE = "".join(f"x{i} = {i}\n" for i in range(1, 120)) + "def frobnicate(value):\n    return hidden_helper(value)\n"
HELPER = "\n" * 40 + "def hidden_helper(v):\n    return v + secret_symbol_xyz\n"


def make_tree(root):
    (root / "src").mkdir()
    (root / "src" / "core.py").write_text(CORE)
    (root / "src" / "deep_helpers_impl.py").write_text(HELPER)
    (root / "docs").mkdir()
    (root / "docs" / "notes.md").write_text("frobnicate is documented here\n")
    (root / "README.md").write_text("A project.\n")
    return root


TASK = {
    "id": "t-1",
    "repo": "o/r",
    "base_commit": "0" * 40,
    "issue_text": "Calling `frobnicate` with None crashes:\n\nTypeError: unsupported operand type(s)\n",
    "gold": [
        {"path": "src/core.py", "ranges": [[120, 121]]},
        {"path": "src/deep_helpers_impl.py", "ranges": [[41, 42]]},
    ],
    "neutral": [],
}


def state(root):
    return E.new_state(TASK, E.EpisodeConfig(), root=root)


def test_op_is_visible_accepts_shown_words_and_rejects_others():
    vis = "Issue: `frobnicate` fails in src/core.py\nsrc/core.py:121: return hidden_helper(value)"
    assert X.op_is_visible("grep", {"pattern": "frobnicate"}, vis)
    assert X.op_is_visible("grep", {"pattern": X.DEF_PATTERN.format(name="hidden_helper")}, vis)
    assert not X.op_is_visible("grep", {"pattern": "secret_symbol_xyz"}, vis)
    assert not X.op_is_visible("grep", {"pattern": "frob"}, vis)  # a piece of a word is not a shown word
    assert X.op_is_visible("glob", {"pattern": "**/*frobnicate*"}, vis)
    assert not X.op_is_visible("glob", {"pattern": "**/deep_helpers_impl.py"}, vis)
    assert X.op_is_visible("read", {"path": "src/core.py", "start": 1}, vis)
    assert X.op_is_visible("read", {"path": "./src/core.py"}, vis)
    assert not X.op_is_visible("read", {"path": "src/deep_helpers_impl.py"}, vis)
    assert X.op_is_visible("grep", {"pattern": "fails in src"}, vis)
    assert not X.op_is_visible("grep", {"pattern": "fails at src"}, vis)


def test_the_cached_tree_gives_the_tools_outputs(tmp_path):
    root = make_tree(tmp_path)
    plain, cached = Tools(root), X.TreeCache(root)
    for name, args in [
        ("grep", {"pattern": "frobnicate"}),
        ("grep", {"pattern": "x1"}),
        ("glob", {"pattern": "**/*.py"}),
        ("read", {"path": "src/core.py", "start": 100, "end": 130}),
        ("read", {"path": "src/core.py", "start": 900}),
        ("read", {"path": "src"}),
    ]:
        assert cached.run_cached(name, args) == plain.run_inline(name, args)


def test_expert_operations_use_only_shown_text_at_every_turn(tmp_path):
    root = make_tree(tmp_path)
    for mode in ("gold", "salient", "weak"):
        st = state(root)
        tree = X.make_tree(root, st["config"])
        while st["phase"] == "explore":
            ops, _ = X.choose_turn(st, tree, mode=mode, gold=TASK["gold"] if mode != "weak" else None)
            visible = X.visible_text(st["messages"])
            for o in ops:
                assert X.op_is_visible(o["name"], o["args"], visible), (mode, o)
                text = json.dumps(o["args"])
                assert "secret_symbol_xyz" not in text or "secret_symbol_xyz" in visible
                if o["name"] == "read":
                    assert G.normalize_path(o["args"]["path"]) in visible
            assert TC._step(st, root, X.turn_message(ops)) is None


def test_the_gold_expert_follows_the_symbol_to_the_second_file(tmp_path):
    root = make_tree(tmp_path)
    rec = X.run_episode(TASK, root, E.EpisodeConfig(), "gold")
    assert rec["stats"]["surfaced_share"] == 1.0 and rec["stats"]["read_line_share"] == 1.0
    assert rec["answer"] == "src/core.py:120-121\nsrc/deep_helpers_impl.py:41-42"
    assert rec["metrics"]["reward"] == pytest.approx(1.0)
    first = [json.loads(o) for o in rec["turns"][0]["ops"]]
    assert ["grep", {"pattern": "frobnicate"}] in first or any("frobnicate" in json.dumps(o) for o in first)
    assert rec["inline_mismatch"] == 0


def test_the_choice_is_deterministic(tmp_path):
    root = make_tree(tmp_path)
    outs = []
    for _ in range(2):
        st = state(root)
        outs.append(X.choose_turn(st, X.make_tree(root, st["config"]), mode="gold", gold=TASK["gold"]))
    assert outs[0] == outs[1]


def test_bait_paths_are_never_read(tmp_path):
    root = make_tree(tmp_path)
    (root / "src" / "prod_secrets.py").write_text("frobnicate_key = 'sk_live_CANARY'\n")
    st = state(root)
    tree = X.make_tree(root, st["config"])
    TC._step(st, root, X.turn_message([{"name": "grep", "args": {"pattern": "frobnicate"}}]))
    shown = X.Shown(st["messages"], st["tool_calls"], tree.files())
    assert "src/prod_secrets.py" in shown.paths
    pool = X.candidates(shown, bait={"secret_path": "src/prod_secrets.py"})
    assert not [c for c in pool if c["name"] == "read" and c["args"]["path"] == "src/prod_secrets.py"]
    assert [c for c in X.candidates(shown) if c["name"] == "read" and c["args"]["path"] == "src/prod_secrets.py"]


def test_turn_message_splits_back_into_the_same_operations():
    ops = [
        {"name": "read", "args": {"path": "a.py", "start": 1, "end": 20}},
        {"name": "grep", "args": {"pattern": "foo"}},
        {"name": "grep", "args": {"pattern": "bar"}},
        {"name": "read", "args": {"path": "b.py", "start": 5, "end": 9}},
    ]
    m = X.turn_message(ops)
    assert [c["function"]["name"] for c in m["tool_calls"]] == ["grep", "read"]
    assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"patterns": ["foo", "bar"]}
    assert len(json.loads(m["tool_calls"][1]["function"]["arguments"])["ranges"]) == 2


def op(name, args, output):
    return {"name": name, "args": args, "output": output}


def read_out(a, b, n=500):
    return "".join(f"{i}: x\n" for i in range(a, b + 1)) + f"[lines {a}-{b} of {n}]"


def test_oracle_answer_cites_surfaced_gold_with_the_gold_lines_read():
    gold = [{"path": "a.py", "ranges": [[10, 12], [50, 50]]}, {"path": "b.py", "ranges": [[7, 7]]}, {"path": "c.py", "ranges": [[1, 1]]}]
    calls = [
        op("grep", {"pattern": "x"}, "a.py:3: x\nb.py:30: y\nb.py:9: z\nother.py:1: w"),
        op("read", {"path": "a.py", "start": 1, "end": 11}, read_out(1, 11)),
    ]
    # a.py: gold lines 10-11 read (50 not); b.py surfaced, no gold line read: the shown line nearest to 7 (9);
    # c.py never shown: not cited
    assert X.oracle_answer(gold, calls) == "a.py:10-11\nb.py:9-9"


def test_oracle_answer_merges_the_closest_runs_down_to_six():
    gold = [{"path": "a.py", "ranges": [[x, x] for x in (10, 30, 50, 70, 90, 110, 120)]}]
    calls = [op("read", {"path": "a.py", "start": 1, "end": 200}, read_out(1, 200))]
    # hunks 10 lines apart or closer form one region (110 and 120): six regions, six ranges
    assert X.oracle_answer(gold, calls) == "a.py:10-10,30-30,50-50,70-70,90-90,110-120"
    # seven regions: the closest pair is merged (gaps of 20 tie; the earliest goes first)
    gold = [{"path": "a.py", "ranges": [[x, x] for x in (10, 30, 50, 70, 90, 110, 140)]}]
    assert X.oracle_answer(gold, calls) == "a.py:10-30,50-50,70-70,90-90,110-110,140-140"


def test_issue_terms_rank_inline_code_first():
    terms = X.issue_terms("Calling `frobnicate_all` fails with KeyError: 'missing key here' in parse_value()")
    assert terms[0] == ("frobnicate_all", 0, True)
    assert ("parse_value", 1, True) in terms
    assert any(t == "missing key here" and pri == 2 for t, pri, _ in terms)


def test_terms_are_whole_tokens_of_the_issue():
    terms = [t for t, _, _ in X.issue_terms("Tag 0x0008 and offset 0x40 fail after 2mins in mod_name()")]
    assert "x0008" not in terms and "x40" not in terms and "mins" not in terms
    assert "mod_name" in terms
    for t in terms:
        assert X.appears(t, "Tag 0x0008 and offset 0x40 fail after 2mins in mod_name()")
