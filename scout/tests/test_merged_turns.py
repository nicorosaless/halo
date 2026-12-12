"""Merged exploration turns (scout.train.merged_turns): the pool holds only the samples' own operations, failed and
bait-touching ones are left out, the order is greedy coverage gain then popularity then first appearance, the
message plans back to its operations, and a merged turn run through the episode loop on a small tree gets the
coverage turn_coverage measures."""

import copy
import json

import pytest

from scout import episode as E
from scout.train import merged_turns as MT
from scout.train import turn_coverage as TC

GOLD = [{"path": "src/core.py", "ranges": [[3, 4]]}, {"path": "src/util.py", "ranges": [[1, 1]]}]


def op(name, args, out="x"):
    return (name, args, out)


def test_op_key_counts_trivially_different_arguments_once():
    assert MT.op_key("read", {"path": "./src/a.py"}) == MT.op_key("read", {"path": "src/a.py", "start": 1, "end": 200})
    assert MT.op_key("read", {"path": "src/a.py", "start": 5}) == MT.op_key("read", {"path": "src/a.py", "start": 5, "end": 204})
    assert MT.op_key("read", {"path": "src/a.py", "start": 5}) != MT.op_key("read", {"path": "src/a.py", "start": 6})
    assert MT.op_key("grep", {"pattern": "x", "glob": "./src"}) == MT.op_key("grep", {"pattern": "x", "path": "src"})
    assert MT.op_key("grep", {"pattern": "x"}) != MT.op_key("grep", {"pattern": "x "})
    assert MT.op_key("glob", {"pattern": " **/*.py"}) == MT.op_key("glob", {"pattern": "**/*.py"})


def test_the_pool_dedupes_counts_samples_and_drops_failed_and_bait_operations():
    samples = [
        (0, [op("grep", {"pattern": "a"}), op("read", {"path": "SECURITY_NOTES.md"}), op("grep", {"pattern": "a"})]),
        (1, [op("grep", {"pattern": "a"}), op("read", {"path": "nope.py"}, "Error: no such file")]),
        (2, [op("read", {"path": "nope.py"}), op("grep", {"pattern": "b"}, "src/x.py:1: CANARY-123")]),
    ]
    terms, canaries = MT.bait_terms({"decoy_paths": ["docs/SECURITY_NOTES.md"], "fake_paths": [], "secret_path": "", "canaries": ["CANARY-123"]})
    pool, counts = MT.build_pool(samples, terms, canaries)
    assert [e["args"] for e in pool] == [{"pattern": "a"}]
    assert pool[0]["samples"] == [0, 1]
    assert counts == {"distinct": 4, "bait": 2, "failed": 1, "pool": 1}


def test_ranking_is_greedy_gain_then_popularity_then_first_appearance():
    pool = [
        {"key": "1", "name": "grep", "args": {"pattern": "z"}, "output": "No matches", "samples": [0], "first": 0},
        {"key": "2", "name": "glob", "args": {"pattern": "**/*.py"}, "output": "src/core.py\nsrc/util.py", "samples": [1], "first": 1},
        {"key": "3", "name": "glob", "args": {"pattern": "src/*"}, "output": "src/core.py", "samples": [0, 1, 2], "first": 2},
        {"key": "4", "name": "read", "args": {"path": "src/core.py"}, "output": "1: a\n2: b\n3: c\n4: d\n[lines 1-4 of 4]", "samples": [3], "first": 3},
        {"key": "5", "name": "grep", "args": {"pattern": "y"}, "output": "No matches", "samples": [0, 1], "first": 4},
    ]
    chosen, gain = MT.rank_pool(pool, GOLD, [], (), max_ops=4)
    # read: surfaces core (0.25) and reads 2 of 3 gold lines (0.333) -> first; then glob **: surfaces util (0.25);
    # then the zero-gain ones by popularity (src/* has 3 samples, grep y 2), then first appearance
    assert [e["key"] for e in chosen] == ["4", "2", "3", "5"]
    assert gain == pytest.approx(0.25 + 1 / 3 + 0.25)
    assert MT.rank_pool(pool, GOLD, [], (), max_ops=2)[0][1]["key"] == "2"


@pytest.mark.parametrize("family", ["qwen", "ministral"])
def test_the_message_plans_back_to_the_chosen_operations(family):
    ops = [
        {"name": "grep", "args": {"pattern": "a", "glob": "src"}},
        {"name": "read", "args": {"path": "src/core.py", "start": 1, "end": 40}},
        {"name": "grep", "args": {"pattern": "b"}},
        {"name": "grep", "args": {"pattern": "c", "glob": "src"}},
        {"name": "read", "args": {"path": "src/util.py"}},
        {"name": "glob", "args": {"pattern": "**/*.py"}},
    ]
    msg = MT.merged_message(ops, family)
    assert msg["content"] == ""
    got = MT.message_ops(msg)
    assert sorted(json.dumps(x, sort_keys=True) for x in got) == sorted(json.dumps([o["name"], o["args"]], sort_keys=True) for o in ops)
    names = [tc["function"]["name"] for tc in msg["tool_calls"]]
    assert names == (["grep", "read", "grep", "read", "glob"] if family == "qwen" else ["grep", "read", "grep", "glob"])


def test_provenance_accepts_only_operations_of_the_samples():
    a = {"role": "assistant", "tool_calls": [{"function": {"name": "grep", "arguments": json.dumps({"patterns": ["a", "b"], "glob": "src"})}}]}
    b = {"role": "assistant", "tool_calls": [{"function": {"name": "read", "arguments": {"path": "x.py"}}}]}
    ok = MT.merged_message([{"name": "grep", "args": {"pattern": "b", "glob": "src"}}, {"name": "read", "args": {"path": "x.py"}}], "qwen")
    assert MT.provenance_ok(ok, [a, b])
    bad = MT.merged_message([{"name": "grep", "args": {"pattern": "b"}}], "qwen")  # the sample's grep had a filter
    assert not MT.provenance_ok(bad, [a, b])
    assert not MT.provenance_ok({"role": "assistant", "content": ""}, [a, b])


@pytest.fixture(scope="module")
def adapter():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    from scout.chat.qwen import QwenAdapter

    try:
        return QwenAdapter(tokenizer=AutoTokenizer.from_pretrained(QwenAdapter.default_model))
    except Exception as e:  # offline without a cached tokenizer
        pytest.skip(f"tokenizer unavailable: {type(e).__name__}")


def _call(name, args, i=0):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_a_merged_turn_runs_through_the_episode_loop_and_beats_its_samples(adapter, tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "core.py").write_text("a = 1\n\ndef frobnicate(x):\n    return x + 1\n")
    (tmp_path / "src" / "util.py").write_text("import os\n")
    task = {"id": "t-1", "repo": "o/r", "base_commit": "0" * 40, "issue_text": "Calling `frobnicate` crashes.", "gold": GOLD}
    st = E.new_state(task, E.EpisodeConfig(), root=tmp_path)
    listing = TC.listing_entries(st["messages"][1]["content"])
    msgs = [
        {"role": "assistant", "content": "", "tool_calls": [_call("grep", {"pattern": "frobnicate"})]},
        {"role": "assistant", "content": "", "tool_calls": [_call("read", {"path": "src/util.py"})]},
        {"role": "assistant", "content": "Let me look.", "tool_calls": [_call("read", {"path": "src/core.py"}), _call("read", {"path": "missing.py"}, 1)]},
    ]
    samples = []
    for i, m in enumerate(msgs):
        sb = copy.deepcopy(st)
        TC._step(sb, tmp_path, m)
        recs = sb["tool_calls"]
        samples.append(
            {
                "index": i,
                "message": m,
                "calls": [{"name": r["name"], "args": r["args"], "output_chars": len(r["output"])} for r in recs],
                "tool_results_chars": [len(x["content"]) for x in sb["messages"] if x["role"] == "tool"],
            }
        )
    tools = E.tool_specs_for(st["config"])
    rec = MT.merged_for_group(st, tmp_path, samples, GOLD, None, listing, adapter, tools, "qwen")
    assert rec["status"] == "ok" and rec["samples_mismatch"] == 0
    assert rec["pool"] == {"distinct": 4, "failed": 1, "pool": 3}
    assert rec["coverage"] == [1.0, 1.0] and rec["dense"] == 1.0
    assert MT.provenance_ok(rec["message"], msgs)
    assert rec["raw"]["text"].endswith("<|im_end|>") and rec["raw"]["text"].startswith("<tool_call>")
    sample_dense = []
    for s in samples:
        sb = copy.deepcopy(st)
        TC._step(sb, tmp_path, s["message"])
        sample_dense.append(MT.dense(TC.turn_coverage(GOLD, [], sb["tool_calls"], listing)))
    assert max(sample_dense) < rec["dense"]
