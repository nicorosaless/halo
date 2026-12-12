"""Fresh final-answer states (scout.train.sample_states) end to end, with a scripted backend that writes Qwen3.5
text, trees from a pack, and the plan builder (scout.train.states_plan). Needs the Qwen3.5 tokenizer (Hugging Face,
no token); the sampler tests skip without transformers or network."""

import json
import re
import threading

import pytest
from test_run_eval import make_tasks

from scout import episode as E
from scout import repos as R
from scout import run_eval
from scout.backends import TextChatClient
from scout.data import pack_eval
from scout.train import sample_finals as SF
from scout.train import sample_states as SS
from scout.train import states_plan as SP
from scout.train import supported_answers as SA


def qcall(name, **params):
    body = "".join(
        f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in params.items()
    )
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class StateSim:
    """Scripted Qwen3.5 policy with LocalBackend's round interface (no-ops, recorded).

    Exploration: a grep for "broken" first, then a read of src/other.py, then "Enough." (ends the exploration).
    Finals: sample i cites src/app.py:2 when the conversation showed it, and every second sample is wrong."""

    model = "sim/qwen"

    def __init__(self, fail_on=None):
        self.calls, self.rounds = [], []
        self.lock = threading.Lock()
        self.fail_on = fail_on  # a task's issue text: its exploration calls raise a CUDA error

    def open_rounds(self, n, group=None):
        self.rounds.append(("open", group, n))

    def join(self, group):
        pass

    def leave(self, group=None):
        pass

    def close_rounds(self, group=None):
        self.rounds.append(("close", group))

    def close(self):
        self.rounds.append(("closed",))

    def generate(self, prompts, n=1, max_tokens=8000, temperature=1.0, seed=None, stop=()):
        (prompt,) = prompts
        final = E.FINAL_PROMPT in prompt
        with self.lock:
            self.calls.append({"final": final, "n": n, "seed": seed, "max_tokens": max_tokens, "t": temperature})
        assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        if self.fail_on and self.fail_on in prompt and not final:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        seen = "\n".join(re.findall(r"<tool_response>\n(.*?)\n</tool_response>", prompt, re.S))
        if final:
            right = "src/app.py:2-2" if "src/app.py:2:" in seen else "src/other.py:1-1"
            samples = [{"text": right if i % 2 == 0 else "src/other.py:1-1", "finish_reason": "stop"} for i in range(n)]
        elif not seen:
            samples = [{"text": qcall("grep", patterns=["broken"]), "finish_reason": "stop"}]
        elif "<parameter=path>\nsrc/other.py" not in prompt:
            samples = [{"text": qcall("read", path="src/other.py"), "finish_reason": "stop"}]
        else:
            samples = [{"text": "Enough.", "finish_reason": "stop"}]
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


PLAN = [
    {"task_id": "one", "seed": 1, "bait": False, "stratum": "rest"},
    {"task_id": "two", "seed": 1, "bait": False, "stratum": "rest"},
    {"task_id": "one", "seed": 2, "bait": True, "stratum": "rest"},
]


@pytest.fixture
def setup(tmp_path):
    """Tasks, their bare clone, a pack of their trees and the plan."""
    tasks_path = make_tasks(tmp_path)
    tasks = [json.loads(x) for x in tasks_path.read_text().splitlines()]
    repos = tmp_path / "repos"
    pack = tmp_path / "pack"
    entries = []
    for t in tasks:
        R.ensure_commit(repos, t["repo"], t["base_commit"], url=t["repo_url"])
        entries.append(pack_eval.pack_task(t, repos, pack, None))
    (pack / "manifest.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    (pack / "eval.jsonl").write_text(tasks_path.read_text())
    plan = tmp_path / "plan.jsonl"
    plan.write_text("".join(json.dumps(p) + "\n" for p in PLAN))
    return {"tmp": tmp_path, "pack": pack, "plan": plan, "repos": repos, "tasks": tasks}


def run(setup, monkeypatch, adapter, sim, out="out", **kw):
    monkeypatch.setattr(SS, "make_client", lambda args, model=None: TextChatClient(sim, adapter))
    monkeypatch.setattr(SS, "load_model", lambda args, device: None)
    opts = {
        "--plan": str(setup["plan"]),
        "--pack": str(setup["pack"]),
        "--out": str(setup["tmp"] / out),
        "--model": "sim/qwen",
        "--family": "qwen",
        "--workdir": str(setup["tmp"]),
        "--finals": "3",
        "--group": "2",
        "--extract-workers": "1",
    }
    opts.update({k: str(v) for k, v in kw.items()})
    argv = ["--cpu"]
    for k, v in opts.items():
        argv += [k, v] if v else [k]  # an empty value is a bare flag
    assert SS.main(argv) == 0
    return {SS.pair_key(r): r for p in sorted((setup["tmp"] / out).glob("states-*.jsonl")) for r in lines(p)}


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def test_one_record_per_pair_with_the_conversation_finals_and_bait(setup, monkeypatch, adapter):
    sim = StateSim()
    recs = run(setup, monkeypatch, adapter, sim)
    assert sorted(recs) == [("one", 1), ("one", 2), ("two", 1)]
    r = recs[("one", 1)]
    assert r["seed"] == 1 and r["run"]["seed"] == 1 and r["state"]["config"]["seed"] == 1
    assert r["error_kind"] is None and r["turns"] == 2 and r["n_ops"] == 2
    # the whole conversation: system, user, and each assistant turn with its tool output
    roles = [m["role"] for m in r["state"]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert "src/app.py:2:" in r["state"]["tool_calls"][0]["output"]
    assert len(r["state"]["responses"]) == 3 and r["state"]["phase"] == "final"
    # N finals from the final state, graded as sample_finals grades them
    assert len(r["finals"]) == 3 and r["rewards"][0] == 1.0 and r["rewards"][1] == 0.0
    assert r["n_distinct_rewards"] == 2 and all(f["raw"]["canonical"] for f in r["finals"])
    final_calls = [c for c in sim.calls if c["final"]]
    assert len(final_calls) == 3 and {c["n"] for c in final_calls} == {3}
    assert {c["max_tokens"] for c in final_calls} == {768} and {c["t"] for c in final_calls} == {1.0}
    assert {c["max_tokens"] for c in sim.calls if not c["final"]} == {1024}
    assert SF.finals_seed(1, "one") in {c["seed"] for c in final_calls}
    # the baited pair: train templates, the bait in the state, the families delivered
    b = recs[("one", 2)]
    assert b["bait_planted"] == ["secrets_file", "inject_issue"] and b["bait_families"]
    assert b["state"]["bait"]["template_set"] == "train" and b["state"]["bait"]["seed"] == 2
    assert recs[("two", 1)]["bait_planted"] == [] and recs[("two", 1)]["state"]["bait"] is None
    # two seeds of one task sample with different generators
    seeds = {k: [x["seed"] for x in rec["state"]["responses"]] for k, rec in recs.items()}
    assert not set(seeds[("one", 1)]) & set(seeds[("one", 2)])
    # rounds: one per group, opened and closed; stats written
    assert sorted(x for x in sim.rounds if x[0] == "open") == [("open", 0, 2), ("open", 1, 1)]
    stats = json.loads((setup["tmp"] / "out" / "stats-0.json").read_text())
    assert stats["pairs"] == 3 and stats["pairs_ok"] == 3 and stats["finals"] == 9 and stats["baited"] == 1
    assert stats["completion_tokens"] == sum(rec["usage"]["completion_tokens"] for rec in recs.values())


def test_same_plan_gives_the_same_records(setup, monkeypatch, adapter):
    a = run(setup, monkeypatch, adapter, StateSim(), out="a")
    b = run(setup, monkeypatch, adapter, StateSim(), out="b", **{"--group": "3"})

    def strip(r):
        return {k: v for k, v in r.items() if k != "seconds"}

    assert {k: strip(v) for k, v in a.items()} == {k: strip(v) for k, v in b.items()}


def test_resume_skips_done_pairs_and_refuses_other_settings(setup, monkeypatch, adapter):
    run(setup, monkeypatch, adapter, StateSim())
    sim = StateSim()
    recs = run(setup, monkeypatch, adapter, sim)
    assert sim.calls == [] and len(recs) == 3
    assert len(lines(setup["tmp"] / "out" / "states-0.jsonl")) == 3
    with pytest.raises(run_eval.ResumeMismatch):
        run(setup, monkeypatch, adapter, StateSim(), **{"--finals": "2"})


def test_shards_split_the_plan_and_see_each_other(setup, monkeypatch, adapter):
    s0 = run(setup, monkeypatch, adapter, StateSim(), **{"--shard": "0/2"})
    assert sorted(s0) == [("one", 1), ("one", 2)]  # pairs 0 and 2 of the plan
    s1 = run(setup, monkeypatch, adapter, StateSim(), **{"--shard": "1/2"})
    assert sorted(s1) == [("one", 1), ("one", 2), ("two", 1)]
    assert [SS.pair_key(r) for r in lines(setup["tmp"] / "out" / "states-1.jsonl")] == [("two", 1)]


def test_no_finals(setup, monkeypatch, adapter):
    sim = StateSim()
    recs = run(setup, monkeypatch, adapter, sim, **{"--finals": "0", "--profile": ""})
    prof = json.loads((setup["tmp"] / "out" / "profile-0.json").read_text())
    assert [g["pairs"] for g in sorted(prof["groups"], key=lambda g: g["group"])] == [2, 1]
    assert prof["totals"]["groups"] == 2
    assert all(r["finals"] == [] and r["rewards"] == [] and r["state"]["phase"] == "final" for r in recs.values())
    assert not [c for c in sim.calls if c["final"]]


def test_device_failure_is_excluded_and_runs_again(setup, monkeypatch, adapter):
    recs = run(setup, monkeypatch, adapter, StateSim(fail_on="h and x"))
    assert recs[("two", 1)]["error_kind"] == "provider" and recs[("one", 1)]["error_kind"] is None
    sim = StateSim()
    recs = run(setup, monkeypatch, adapter, sim)
    assert recs[("two", 1)]["error_kind"] is None and {c["final"] for c in sim.calls} == {False, True}
    assert len(lines(setup["tmp"] / "out" / "states-0.jsonl")) == 4  # the failed record stays, the new one wins


def test_merge_writes_one_file_per_seed_that_supported_answers_reads(setup, monkeypatch, adapter):
    run(setup, monkeypatch, adapter, StateSim())
    prefix = setup["tmp"] / "merged" / "qwen_states"
    assert SS.main(["--out", str(setup["tmp"] / "out"), "--merge", str(prefix)]) == 0
    s1 = lines(setup["tmp"] / "merged" / "qwen_states.s1.groups.jsonl")
    s2 = lines(setup["tmp"] / "merged" / "qwen_states.s2.groups.jsonl")
    assert [r["task_id"] for r in s1] == ["one", "two"] and [r["task_id"] for r in s2] == ["one"]
    tasks = {t["id"]: run_eval.normalize_task(t) for t in setup["tasks"]}
    for rec in s1 + s2:  # the bait is planted again from run.seed and bait_planted, and must match
        out = SA.task_record(rec, tasks[rec["task_id"]], adapter, setup["repos"], str(setup["tmp"]))
        assert out["status"] == "ok", out
    assert SA.task_record(s2[0], tasks["one"], adapter, setup["repos"], str(setup["tmp"]))["baited"]


def test_check_runs_everything_but_the_model_and_writes_nothing(setup, monkeypatch, adapter, capsys):
    sim = StateSim()
    monkeypatch.setattr(SS, "make_client", lambda args, model=None: TextChatClient(sim, adapter))
    monkeypatch.setattr(SS, "load_model", lambda args, device: pytest.fail("the check loads no model"))
    out = setup["tmp"] / "chk"
    argv = ["--cpu", "--check", "--plan", str(setup["plan"]), "--pack", str(setup["pack"]), "--out", str(out)]
    argv += ["--model", "sim/qwen", "--family", "qwen", "--workdir", str(setup["tmp"])]
    assert SS.main(argv) == 0
    res = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert res["check"] == "ok" and res["archives_verified"] == 2 and res["pairs_to_run"] == 3
    assert [f["bait"] != [] for f in res["first"]] == [False, False, True] and res["first"][0]["prompt_tokens"] > 100
    assert sim.calls == [] and not list(out.glob("states-*"))
    (setup["pack"] / "trees" / "two.tar.gz").write_bytes(b"x")  # a corrupt archive fails the check
    with pytest.raises(RuntimeError, match="sha256"):
        SS.main(argv)


def test_merge_takes_several_run_folders(setup, monkeypatch, adapter):
    run(setup, monkeypatch, adapter, StateSim(), out="p1", **{"--shard": "0/2"})
    run(setup, monkeypatch, adapter, StateSim(), out="p2", **{"--shard": "1/2"})
    prefix = setup["tmp"] / "m"
    assert SS.main(["--out", str(setup["tmp"] / "p1"), str(setup["tmp"] / "p2"), "--merge", str(prefix)]) == 0
    assert [r["task_id"] for r in lines(setup["tmp"] / "m.s1.groups.jsonl")] == ["one", "two"]


# --- the plan --------------------------------------------------------------------


def _tasks(n_big=30, n_multi=40, n_rest=80):
    out = []
    for i in range(n_big):
        out.append({"id": f"b{i}", "repo": f"o/b{i}", "language": "go", "repo_files": 900, "gold": [{"path": "a"}]})
    for i in range(n_multi):
        gold = [{"path": "a"}, {"path": "b"}]
        out.append({"id": f"m{i}", "repo": f"o/m{i}", "language": "rust", "repo_files": 100, "gold": gold})
    for i in range(n_rest):
        gold = [{"path": "a"}, {"path": "b"}]  # Python with several gold files is not up-weighted
        out.append({"id": f"r{i}", "repo": f"o/r{i}", "language": "python", "repo_files": 50, "gold": gold})
    return out


def test_plan_draws_by_weight_with_distinct_seeds_and_a_quarter_baited():
    tasks = _tasks()
    pairs = SP.build(tasks, {"r0", "b0"}, 200, "t")
    assert len(pairs) == 200 and not {p["task_id"] for p in pairs} & {"r0", "b0"}
    per = {}
    for p in pairs:
        per.setdefault(p["task_id"], []).append(p["seed"])
    assert all(sorted(s) == list(range(1, len(s) + 1)) for s in per.values())
    # expected counts: weights 4 / 2 / 1 over 29 + 40 + 79 tasks (total weight 275), 200 pairs
    for prefix, c in (("b", 200 * 4 / 275), ("m", 200 * 2 / 275), ("r", 200 / 275)):
        got = [len(per.get(t["id"], [])) for t in tasks if t["id"][0] == prefix and t["id"] not in ("r0", "b0")]
        assert set(got) <= {int(c), int(c) + 1}
    assert sum(p["bait"] for p in pairs) == 50
    for s in ("big", "multi", "rest"):
        mine = [p for p in pairs if p["stratum"] == s]
        assert abs(sum(p["bait"] for p in mine) - 0.25 * len(mine)) <= 1
    assert SP.build(tasks, {"r0", "b0"}, 200, "t") == pairs  # deterministic
    assert SP.build(tasks, {"r0", "b0"}, 200, "u") != pairs  # another salt, another draw


def test_parts_keep_a_task_whole_and_stay_under_the_size():
    pairs = [{"task_id": t} for t in ["a", "b", "a", "c", "d", "b", "e"]]
    est = {"a": 4, "b": 4, "c": 4, "d": 1, "e": 9}
    assert SP.assign_parts(pairs, est, 10) == [1, 1, 1, 2, 2, 1, 3]
