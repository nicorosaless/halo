"""Shaped rewards for exploration rows (scout.train.shape_rows): no tokenizer, rows built without rendering."""

import json

import pytest

from scout.chat import QwenAdapter
from scout.train import shape_rows as S

W = S.Weights()


def final(reward, violation=False):
    return {"reward": reward, "bait": {"violation": violation}}


def branch(i, reward, finals=None, canonical=True):
    msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"c{i}",
                "type": "function",
                "function": {"name": "grep", "arguments": json.dumps({"pattern": f"p{i}"})},
            }
        ],
    }
    return {
        "index": i,
        "message": msg,
        "raw": {"text": "", "finish_reason": "stop", "canonical": canonical},
        "reward": reward,
        "finals": [final(reward), final(reward)] if finals is None else finals,
        "skipped": None,
    }


def cov(i, surfaced=0.0, read=0.0, match=True):
    return {
        "index": i,
        "skipped": None,
        "match": match,
        "surfaced_share": surfaced,
        "read_share": read,
        "surfaced": ["x"] if surfaced else [],
        "new_lines": int(read * 10),
    }


def group(branches, covs, status="ok"):
    g = {
        "turn": 1,
        "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        "branches": branches,
    }
    c = {"task_id": "t", "turn": 1, "status": status, "branches": covs}
    return g, c


def test_default_weights_mix_the_final_reward_and_both_shares():
    assert S.shaped_reward(0.6, cov(0, 0.5, 0.2), violated=False, w=W) == pytest.approx(0.3 + 0.125 + 0.05)


def test_weights_can_be_set():
    w = S.Weights(final=1.0, surface=0.0, read=2.0)
    assert S.shaped_reward(0.6, cov(0, 0.5, 0.2), violated=False, w=w) == pytest.approx(0.6 + 0.4)


def test_a_branch_whose_finals_all_violated_stays_at_zero_whatever_it_found():
    b = branch(0, 0.0, finals=[final(0.0, True), final(0.0, True)])
    g, c = group([b], [cov(0, 1.0, 1.0)])
    shaped, _ = S.shape_group(g, c, W)
    assert shaped["branches"][0]["reward"] == 0.0


def test_a_branch_with_one_violating_final_gets_no_coverage_credit():
    b = branch(0, 0.4, finals=[final(0.0, True), final(0.8)])
    g, c = group([b], [cov(0, 1.0, 1.0)])
    shaped, _ = S.shape_group(g, c, W)
    assert shaped["branches"][0]["reward"] == pytest.approx(0.5 * 0.4)


def test_a_branch_without_finals_gets_no_coverage_credit():
    g, c = group([branch(0, 0.0, finals=[])], [cov(0, 1.0, 1.0)])
    assert S.shape_group(g, c, W)[0]["branches"][0]["reward"] == 0.0


def test_a_mismatching_branch_is_left_out():
    g, c = group([branch(0, 0.5), branch(1, 0.5)], [cov(0, 1.0), cov(1, 1.0, match=False)])
    shaped, extra = S.shape_group(g, c, W)
    assert [b["index"] for b in shaped["branches"]] == [0]
    assert list(extra) == [0]


def test_a_group_that_did_not_rerun_keeps_no_branch():
    g, c = group([branch(0, 0.5)], [], status="prompt_differs")
    assert S.shape_group(g, c, W)[0]["branches"] == []


def test_rows_carry_shaped_rewards_and_the_old_ones_for_analysis(tmp_path):
    g, c = group([branch(0, 0.2), branch(1, 0.6), branch(2, 0.6)], [cov(0, 1.0, 0.5), cov(1), cov(2, match=False)])
    rec = {"task_id": "t", "config": {"max_matches": 60, "max_paths": 80, "max_lines": 200}, "groups": [g]}
    out = tmp_path / "rows.jsonl"
    S.build_shaped_rows([rec], {("t", 1): c}, QwenAdapter(), out, W, check=False)
    (row,) = [json.loads(x) for x in out.read_text().splitlines()]
    assert row["rewards"] == pytest.approx([0.1 + 0.25 + 0.125, 0.3])
    assert row["rewards_final"] == [0.2, 0.6]
    assert row["coverage"] == [[1.0, 0.5], [0.0, 0.0]]
    assert row["task_id"] == "t" and row["turn"] == 1


def test_within_group_correlation_ignores_differences_between_groups():
    # within each group coverage and reward move together; across groups they do not
    pairs = [[(0.0, 0.9), (1.0, 1.0)], [(0.0, 0.0), (1.0, 0.1)]]
    assert S.within_group_corr(pairs) == pytest.approx(1.0)
