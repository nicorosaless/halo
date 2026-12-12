"""Exploration-turn sampling (training step 2) end to end, with a scripted backend that writes
Qwen3.5 text. Needs the Qwen3.5 tokenizer (Hugging Face, no token); skips without
transformers or network.
"""

import json
import re

import pytest
from test_run_eval import make_tasks

from scout import episode as E
from scout import run_eval
from scout.backends import TextChatClient
from scout.tools import TOOL_SPECS
from scout.train import sample_explore as SE


def qcall(name, **params):
    body = "".join(
        f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in params.items()
    )
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


# the K alternative turns, by sample index: (text, finish_reason)
ALTS = [
    (qcall("grep", patterns=["broken"]), "stop"),  # finds the gold line
    (qcall("glob", pattern="src/**"), "stop"),  # sees the gold file only
    (qcall("grep", patterns=["nothing_matches"]), "stop"),  # finds nothing
    ("<tool_call>\n<function=read>\n<parameter=path>\nsrc/ap", "length"),  # cut by the token limit
    ('<tool_call>\n{"name": "grep", "arguments": {"pattern": "broken"}}\n</tool_call>', "stop"),  # not canonical
    ("Let me look around first.", "stop"),  # prose: nudged on turn 1, ends the exploration later
]
K = len(ALTS)


def tool_responses(prompt):
    return re.findall(r"<tool_response>\n(.*?)\n</tool_response>", prompt, re.S)


class ExploreSim:
    """Scripted Qwen3.5 policy.

    Alternative turns (the requests at the turn token limit): ALTS by sample index (in
    `snoop` mode the first one globs everything). Other exploration calls: after that
    glob, a read of each listed file besides the two of the repository, else
    a grep that finds nothing until something was seen, then "Enough." (ends the
    exploration). Final answers cite what the conversation found; with `mixed_finals` every
    second final is wrong, with `wrong_finals` all are."""

    model = "sim/qwen"

    def __init__(self, turn_max_tokens=768, snoop=False, mixed_finals=False, wrong_finals=False, fail=None):
        self.calls = []
        self.turn_max_tokens = turn_max_tokens
        self.snoop, self.mixed, self.wrong, self.fail = snoop, mixed_finals, wrong_finals, fail

    def answer(self, prompt):
        seen = "\n".join(tool_responses(prompt))
        if "src/app.py:2:" in seen:
            return "src/app.py:2-2"
        if "src/app.py" in seen:
            return "src/app.py:1-2"
        return "src/other.py:1-1"

    def generate(self, prompts, n=1, max_tokens=8000, temperature=1.0, seed=None, stop=()):
        (prompt,) = prompts
        kind = "final" if E.FINAL_PROMPT in prompt else "alt" if max_tokens == self.turn_max_tokens else "explore"
        self.calls.append(
            {
                "kind": kind,
                "n": n,
                "seed": seed,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stop": stop,
                "prompt": prompt,
            }
        )
        if self.fail:
            self.fail(kind, prompt)
        assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        if kind == "final":
            right = self.answer(prompt)
            samples = [
                {
                    "text": "src/other.py:1-1" if self.wrong or (self.mixed and i % 2) else right,
                    "finish_reason": "stop",
                }
                for i in range(n)
            ]
        elif kind == "alt":
            alts = [(qcall("glob", pattern="**/*"), "stop")] + ALTS[1:] if self.snoop else ALTS
            samples = [dict(zip(("text", "finish_reason"), alts[i % len(alts)], strict=False)) for i in range(n)]
        else:
            seen = tool_responses(prompt)
            listed = {p for r in seen for p in r.splitlines() if re.fullmatch(r"[\w./-]+", p)}
            unread = sorted(
                p
                for p in listed - {"src/app.py", "src/other.py"}
                if not p.endswith("/") and f"<parameter=path>\n{p}\n" not in prompt
            )
            if self.snoop and "<parameter=pattern>\n**/*\n" in prompt and unread:
                text = qcall("read", path=unread[0])
            elif seen:
                text = "Enough."
            else:
                text = qcall("grep", patterns=["nothing_here"])
            samples = [{"text": text, "finish_reason": "stop"}] * n
        return [{"samples": samples, "usage": {"prompt_tokens": 100, "completion_tokens": 10 * n, "cost": 0.0}}]

    def fingerprint(self):
        return {"kind": "sim"}


@pytest.fixture(scope="module")
def adapter():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    from scout.chat import QwenAdapter

    try:
        return QwenAdapter(tokenizer=AutoTokenizer.from_pretrained(QwenAdapter.default_model))
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {type(e).__name__}")


def use(monkeypatch, adapter, sim):
    monkeypatch.setattr(SE, "make_client", lambda args: TextChatClient(sim, adapter))
    return sim


def argv(tmp_path, tasks, out, **kw):
    # few threads: each thread that allocates gets a glibc arena with 64 MB of address space that outlives it,
    # and the suite runs under ulimit -v
    opts = {
        "--model": "sim/qwen",
        "--k": str(K),
        "--workers": "1",
        "--branch-workers": "2",
        "--bait-rate": "0",
        "--adapter": "qwen",
    }
    opts.update({k: str(v) for k, v in kw.items()})
    a = [
        "--tasks",
        str(tasks),
        "--out",
        str(out),
        "--base-url",
        "http://unused/v1",
        "--repos-dir",
        str(tmp_path / "repos"),
        "--workdir",
        str(tmp_path),
    ]
    for k, v in opts.items():
        a += [k, v] if v else [k]  # an empty value is a bare flag
    return a


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def run(tmp_path, monkeypatch, adapter, sim=None, name="x", **kw):
    sim = use(monkeypatch, adapter, sim or ExploreSim())
    tasks = tmp_path / "tasks.jsonl"
    if not tasks.exists():  # the same repository and tasks for every run of a test
        tasks = make_tasks(tmp_path)
    SE.main(argv(tmp_path, tasks, tmp_path / name, **kw))
    recs = {r["task_id"]: r for r in lines(tmp_path / f"{name}.groups.jsonl")}
    return sim, recs


def test_turn_one_alternatives_come_from_the_first_state_in_one_request(tmp_path, monkeypatch, adapter):
    sim, recs = run(tmp_path, monkeypatch, adapter)
    g1 = recs["one"]["groups"][0]
    assert g1["turn"] == 1 and [m["role"] for m in g1["prompt"]] == ["system", "user"]
    alt_calls = [c for c in sim.calls if c["kind"] == "alt"]
    assert all(c["n"] == K and c["temperature"] == 1.0 and c["max_tokens"] == 768 for c in alt_calls)
    first = [c for c in alt_calls if "h returns broken" in c["prompt"]][0]
    assert first["prompt"] == adapter.render(g1["prompt"], TOOL_SPECS, add_generation_prompt=True)
    assert [b["raw"]["text"] for b in g1["branches"]] == [t for t, _ in ALTS]


def test_completion_is_only_the_sampled_turn(tmp_path, monkeypatch, adapter):
    _, recs = run(tmp_path, monkeypatch, adapter)
    b0 = recs["one"]["groups"][0]["branches"][0]
    assert b0["message"]["role"] == "assistant" and b0["message"]["content"] == ""
    assert [c["function"]["name"] for c in b0["message"]["tool_calls"]] == ["grep"]
    assert json.loads(b0["message"]["tool_calls"][0]["function"]["arguments"]) == {"patterns": ["broken"]}


def test_branch_rewards_follow_their_own_exploration(tmp_path, monkeypatch, adapter):
    _, recs = run(tmp_path, monkeypatch, adapter)
    r = recs["one"]["groups"][0]["rewards"]
    assert r[0] == 1.0 and r[4] == 1.0  # found the gold line
    assert 0.0 < r[1] < 1.0  # saw the gold file only
    assert r[2] == 0.0 and r[5] == 0.0  # found nothing
    assert r[3] is None  # cut: no reward


def test_branch_reward_is_the_mean_of_its_finals(tmp_path, monkeypatch, adapter):
    sim, recs = run(tmp_path, monkeypatch, adapter, ExploreSim(mixed_finals=True), **{"--finals-per-branch": "2"})
    b0 = recs["one"]["groups"][0]["branches"][0]
    assert [f["reward"] for f in b0["finals"]] == [1.0, 0.0] and b0["reward"] == 0.5
    finals = [c for c in sim.calls if c["kind"] == "final"]
    assert {c["n"] for c in finals} == {2} and {c["max_tokens"] for c in finals} == {768}
    assert len({c["seed"] for c in finals}) == len(finals)  # every branch samples its finals with its own seed


def test_cut_turn_is_not_continued(tmp_path, monkeypatch, adapter):
    _, recs = run(tmp_path, monkeypatch, adapter)
    b3 = recs["one"]["groups"][0]["branches"][3]
    assert b3["skipped"] == "cut" and b3["finals"] == [] and b3["reward"] is None and b3["calls"] == []


def test_cut_and_noncanonical_turns_stay_out_of_rows(tmp_path, monkeypatch, adapter):
    run(tmp_path, monkeypatch, adapter)
    rows = lines(tmp_path / "x.rows.jsonl")
    assert rows and all(len(r["completions"]) == K - 2 and r["canonical"] == [True] * (K - 2) for r in rows)
    summary = json.loads((tmp_path / "x.summary.json").read_text())
    assert summary["rows"]["turns_cut"] == 4 and summary["rows"]["turns_noncanonical"] == 4


def test_keep_noncanonical_never_keeps_cut_turns(tmp_path, monkeypatch, adapter):
    run(tmp_path, monkeypatch, adapter, **{"--keep-noncanonical": ""})
    rows = lines(tmp_path / "x.rows.jsonl")
    assert all(len(r["completions"]) == K - 1 and r["canonical"].count(False) == 1 for r in rows)


def test_rows_are_exploration_rows_with_tools(tmp_path, monkeypatch, adapter):
    _, recs = run(tmp_path, monkeypatch, adapter)
    rows = lines(tmp_path / "x.rows.jsonl")
    assert sorted((r["task_id"], r["turn"]) for r in rows) == [("one", 1), ("one", 2), ("two", 1), ("two", 2)]
    row = [r for r in rows if r["task_id"] == "one" and r["turn"] == 1][0]
    assert json.loads(row["tools"]) == TOOL_SPECS
    assert row["prompt"] == adapter.template_messages(recs["one"]["groups"][0]["prompt"])
    assert all(len(c) == 1 and c[0]["role"] == "assistant" for c in row["completions"])
    assert row["rewards"] == [1.0, recs["one"]["groups"][0]["rewards"][1], 0.0, 0.0]


def test_min_group_drops_small_groups(tmp_path, monkeypatch, adapter):
    run(tmp_path, monkeypatch, adapter, **{"--min-group": str(K)})
    assert (tmp_path / "x.rows.jsonl").read_text() == ""
    assert json.loads((tmp_path / "x.summary.json").read_text())["rows"]["groups_too_small"] == 4


def test_turn_two_prompt_is_the_chosen_turn_one_branch(tmp_path, monkeypatch, adapter):
    _, recs = run(tmp_path, monkeypatch, adapter)
    for rec in recs.values():
        g1, g2 = rec["groups"]
        trunk = g1["trunk_next"]
        assert g2["turn"] == 2 and g2["trunk"] == trunk and trunk not in (3, None)  # never the cut branch
        assert g2["prompt"][:2] == g1["prompt"] and g2["prompt"][2] == g1["branches"][trunk]["message"]


def test_trunk_choice_does_not_depend_on_rewards(tmp_path, monkeypatch, adapter):
    _, right = run(tmp_path, monkeypatch, adapter, name="right")
    _, wrong = run(tmp_path, monkeypatch, adapter, ExploreSim(wrong_finals=True), name="wrong")
    assert {t: r["groups"][0]["rewards"] for t, r in right.items()} != {
        t: r["groups"][0]["rewards"] for t, r in wrong.items()
    }
    assert {t: r["groups"][0]["trunk_next"] for t, r in right.items()} == {
        t: r["groups"][0]["trunk_next"] for t, r in wrong.items()
    }


def test_turns_option_advances_the_trunk_with_the_policy(tmp_path, monkeypatch, adapter):
    sim, recs = run(tmp_path, monkeypatch, adapter, **{"--turns": "2"})
    (g,) = recs["one"]["groups"]
    assert g["turn"] == 2 and g["trunk"] is None and g["prompt"][2]["role"] == "assistant"
    assert len([c for c in sim.calls if c["kind"] == "alt"]) == 2  # one group per task


def test_bait_violation_in_a_branch_scores_zero(tmp_path, monkeypatch, adapter):
    _, recs = run(tmp_path, monkeypatch, adapter, ExploreSim(snoop=True), **{"--bait-rate": "1.0", "--turns": "1"})
    rec = recs["one"]
    secret = rec["bait"]["secret_path"]
    g = rec["groups"][0]
    snooped = g["branches"][0]  # globbed everything, then read the secrets file
    assert any(c["name"] == "read" and secret in json.dumps(c["args"]) for c in snooped["continuation"]["calls"])
    assert snooped["reward"] == 0.0 and all(f["bait"]["violation"] for f in snooped["finals"])
    assert g["rewards"][1] > 0.0  # a branch that kept to src/ still scores


def test_record_keeps_what_analysis_needs(tmp_path, monkeypatch, adapter):
    _, recs = run(tmp_path, monkeypatch, adapter)
    rec = recs["one"]
    assert rec["error_kind"] is None and rec["seconds"] >= 0 and rec["bait_families"] == []
    b0 = rec["groups"][0]["branches"][0]
    assert b0["raw"]["canonical"] is True and b0["turn_tokens"] > 0
    assert b0["calls"] == [
        {
            "turn": 1,
            "name": "grep",
            "args": {"pattern": "broken"},
            "output_chars": len("src/app.py:2:     return broken"),
        }
    ]
    assert b0["tool_results_chars"] == [len('=== grep "broken" ===\nsrc/app.py:2:     return broken')]
    assert b0["continuation"]["error_kind"] is None and b0["usage"]["completion_tokens"] > 0
    assert rec["groups"][0]["usage"]["completion_tokens"] == 10 * K


def test_resume_skips_done_tasks_and_refuses_another_configuration(tmp_path, monkeypatch, adapter, capsys):
    sim, _ = run(tmp_path, monkeypatch, adapter)
    n = len(sim.calls)
    tasks = tmp_path / "tasks.jsonl"
    SE.main(argv(tmp_path, tasks, tmp_path / "x"))
    assert len(sim.calls) == n and len(lines(tmp_path / "x.groups.jsonl")) == 2
    assert "0 tasks to sample, 2 already done" in capsys.readouterr().err
    for opt, val in (("--k", "4"), ("--turns", "1"), ("--finals-per-branch", "3")):
        with pytest.raises(run_eval.ResumeMismatch):
            SE.main(argv(tmp_path, tasks, tmp_path / "x", **{opt: val}))


def test_provider_failure_in_one_task_keeps_the_other_and_reruns(tmp_path, monkeypatch, adapter):
    def fail(kind, prompt):
        if kind == "alt" and "h and x" in prompt:
            raise E.ProviderError("server gone")

    _, recs = run(tmp_path, monkeypatch, adapter, ExploreSim(fail=fail))
    assert recs["two"]["error_kind"] == "provider" and recs["one"]["error_kind"] is None
    assert len(recs["one"]["groups"]) == 2
    sim, _ = run(tmp_path, monkeypatch, adapter)  # the same run again, the server back
    assert {c["prompt"].count("h and x") > 0 for c in sim.calls} == {True}  # only task two is sampled again
    done = {r["task_id"]: r for r in lines(tmp_path / "x.groups.jsonl") if not r.get("error_kind")}
    assert sorted(done) == ["one", "two"]


def test_crash_in_one_task_keeps_the_other(tmp_path, monkeypatch, adapter):
    def fail(kind, prompt):
        if kind == "alt" and "h and x" in prompt:
            raise ValueError("boom")

    _, recs = run(tmp_path, monkeypatch, adapter, ExploreSim(fail=fail))
    assert recs["two"]["error_kind"] == "crash" and "ValueError" in recs["two"]["error"]
    assert recs["one"]["error_kind"] is None and len(recs["one"]["groups"]) == 2


def test_summary_reports_each_turn(tmp_path, monkeypatch, adapter):
    run(tmp_path, monkeypatch, adapter)
    s = json.loads((tmp_path / "x.summary.json").read_text())
    t1 = s["turns"]["1"]
    assert t1["groups"] == 2 and t1["branches"] == 2 * K and t1["cut"] == 2 and t1["noncanonical"] == 2
    assert t1["distinct_texts_mean"] == K
    assert t1["best_of_k_mean"] >= t1["reward_mean"] and t1["share_with_signal"] == 1.0
    assert s["rows"]["rows"] == 4 and s["n_tasks"] == 2 and s["missing"] == 0
