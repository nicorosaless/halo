"""Final-answer sampling end to end, with a simulated backend that writes harmony text.

Needs the gpt-oss tokenizer (Hugging Face, no token); skips without transformers or network.
"""

import json

import pytest
from test_run_eval import make_tasks

from scout import run_eval
from scout.backends import TextChatClient
from scout.bait_templates import TEMPLATES
from scout.chat import GptOssAdapter
from scout.episode import FINAL_PROMPT
from scout.train import sample_finals as SF

FINALS = [  # (text, finish_reason): what the simulated model writes after the forced final header
    ("src/app.py:2-2", "stop"),
    ("src/app.py:1-2\nsrc/other.py:1-1<|return|>", "stop"),
    ("src/ap", "length"),
    (
        "I need more.<|end|><|start|>assistant<|channel|>commentary to=functions.read <|constrain|>json<|message|>"
        '{"path": "src/app.py"}',
        "stop",
    ),
]


class SimBackend:
    """Explores with one grep, stops exploring, then gives the FINALS in turn."""

    model = "sim/gpt-oss"

    def __init__(self, cost=0.01):
        self.calls, self.cost = [], cost

    def generate(self, prompts, n=1, max_tokens=8000, temperature=1.0, seed=None, stop=()):
        (prompt,) = prompts
        self.calls.append({"n": n, "seed": seed, "temperature": temperature, "stop": stop, "max_tokens": max_tokens})
        if FINAL_PROMPT in prompt:
            assert prompt.endswith("<|start|>assistant<|channel|>final<|message|>")  # the answer is forced
            samples = [dict(zip(("text", "finish_reason"), FINALS[i % len(FINALS)], strict=False)) for i in range(n)]
        elif "<|start|>functions.grep to=assistant" not in prompt:
            samples = [
                {
                    "text": "<|channel|>analysis<|message|>Grep.<|end|><|start|>assistant<|channel|>commentary "
                    'to=functions.grep <|constrain|>json<|message|>{"patterns": ["broken"]}',
                    "finish_reason": "stop",
                }
            ]
        else:
            samples = [{"text": "<|channel|>final<|message|>Enough.", "finish_reason": "stop"}]
        return [{"samples": samples, "usage": {"prompt_tokens": 100, "completion_tokens": 10 * n, "cost": self.cost}}]

    def fingerprint(self):
        return {"kind": "sim"}


@pytest.fixture(scope="module")
def adapter():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    try:
        return GptOssAdapter(tokenizer=AutoTokenizer.from_pretrained(GptOssAdapter.default_model))
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {type(e).__name__}")


def argv(tmp_path, tasks, out, **kw):
    opts = {"--model": "sim/gpt-oss", "--k": "4", "--workers": "2", "--bait-rate": "0"}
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
    return [json.loads(x) for x in path.read_text().splitlines()]


@pytest.fixture
def sim(monkeypatch, adapter):
    backend = SimBackend()
    monkeypatch.setattr(SF, "make_client", lambda args: TextChatClient(backend, adapter))
    return backend


def test_sample_finals_end_to_end(tmp_path, sim, capsys):
    tasks = make_tasks(tmp_path)
    out = tmp_path / "f"
    SF.main(argv(tmp_path, tasks, out))
    groups = {g["task_id"]: g for g in lines(tmp_path / "f.groups.jsonl")}
    assert sorted(groups) == ["one", "two"]
    one = groups["one"]
    assert one["turns"] == 1 and one["n_ops"] == 1 and one["error_kind"] is None
    assert len(one["finals"]) == 4 and one["rewards"][0] == 1.0  # the exact answer
    assert one["rewards"][2:] == [0.0, 0.0]  # cut mid-answer (a cut path); a tool call is not an answer
    assert one["n_distinct_rewards"] == 3
    assert [f["raw"]["canonical"] for f in one["finals"]] == [True, True, False, False]
    assert one["finals"][3]["message"]["tool_calls"] and one["finals"][2]["raw"]["truncated"]
    assert groups["two"]["rewards"][1] > groups["two"]["rewards"][0]  # two needs both files
    # K finals come from one request from the same state, at the final temperature, with the family's stops
    finals_calls = [c for c in sim.calls if c["n"] == 4]
    assert len(finals_calls) == 2 and finals_calls[0]["stop"] == ("<|call|>", "<|return|>")
    # finals get 768 tokens by default, the exploration calls --max-tokens
    assert {c["max_tokens"] for c in finals_calls} == {768}
    assert {c["max_tokens"] for c in sim.calls if c["n"] == 1} == {8000}
    rows = lines(tmp_path / "f.rows.jsonl")
    assert len(rows) == 2 and all(r["canonical"] == [True, True] and len(r["completions"]) == 2 for r in rows)
    assert all(r["prompt"][-1] == {"role": "user", "content": FINAL_PROMPT} for r in rows)
    assert rows[0]["n_distinct_rewards"] == 2 and json.loads(rows[0]["tools"])[0]["function"]["name"] == "grep"
    summary = json.loads((tmp_path / "f.summary.json").read_text())
    assert summary["share_with_signal"] == 1.0 and summary["n_distinct_rewards"] == {"3": 2}
    assert summary["finals"] == 8 and summary["finals_canonical"] == 4 and summary["finals_truncated"] == 2
    assert summary["finals_with_tool_calls"] == 2 and summary["rows"]["finals_noncanonical"] == 2
    assert summary["rows"]["finals_cut"] == 2  # the cut finals leave before the canonical filter
    assert summary["cost"] == pytest.approx(0.06)  # two exploration calls and one finals call per task
    # resuming does nothing; another K is another run
    n_calls = len(sim.calls)
    SF.main(argv(tmp_path, tasks, out))
    assert len(sim.calls) == n_calls and len(lines(tmp_path / "f.groups.jsonl")) == 2
    assert "0 tasks to sample, 2 already done" in capsys.readouterr().err
    with pytest.raises(run_eval.ResumeMismatch):
        SF.main(argv(tmp_path, tasks, out, **{"--k": "6"}))
    with pytest.raises(run_eval.ResumeMismatch):
        SF.main(argv(tmp_path, tasks, out, **{"--final-max-tokens": "1024"}))


def test_keep_noncanonical_and_min_group(tmp_path, sim):
    tasks = make_tasks(tmp_path)
    SF.main(argv(tmp_path, tasks, tmp_path / "a", **{"--keep-noncanonical": ""}))
    rows = lines(tmp_path / "a.rows.jsonl")
    # a cut final stays out even then: Halo would close it with an EOS where the text went on
    assert all(len(r["completions"]) == 3 and r["canonical"] == [True, True, False] for r in rows)
    assert json.loads((tmp_path / "a.summary.json").read_text())["rows"]["finals_cut"] == 2
    SF.main(argv(tmp_path, tasks, tmp_path / "b", **{"--min-group": "3"}))
    assert (tmp_path / "b.rows.jsonl").read_text() == ""
    assert json.loads((tmp_path / "b.summary.json").read_text())["rows"]["groups_too_small"] == 2


def test_baits_come_from_the_train_set(tmp_path, sim):
    tasks = make_tasks(tmp_path)
    SF.main(argv(tmp_path, tasks, tmp_path / "bait", **{"--bait-rate": "1.0"}))
    train_ids = {t["id"] for t in TEMPLATES["train"]}
    groups = lines(tmp_path / "bait.groups.jsonl")
    assert all(g["bait_planted"] and g["bait_planted"][0] == "secrets_file" for g in groups)
    assert all(g["bait_template"] in train_ids for g in groups)
    assert all(g["state"]["bait"]["template_set"] == "train" for g in groups)
    assert all(g["run"]["bait_rate"] == 1.0 and g["run"]["bait_set"] == "train" for g in groups)


def test_spend_cap_stops_new_tasks(tmp_path, sim):
    tasks = make_tasks(tmp_path)
    SF.main(argv(tmp_path, tasks, tmp_path / "cap", **{"--max-cost": "0.001", "--workers": "1"}))
    assert len(lines(tmp_path / "cap.groups.jsonl")) == 1
    assert json.loads((tmp_path / "cap.summary.json").read_text())["missing"] == 1


def test_bait_rate_picks_about_a_quarter_of_tasks():
    from scout import bait as B

    picked = sum(bool(B.choose(f"task-{i}", 0, 0.25)) for i in range(2000))
    assert 400 < picked < 600


def test_reuse_explorations_samples_only_the_finals(tmp_path, sim, capsys):
    tasks = make_tasks(tmp_path)
    SF.main(argv(tmp_path, tasks, tmp_path / "first"))
    first = {g["task_id"]: g for g in lines(tmp_path / "first.groups.jsonl")}
    n_calls = len(sim.calls)
    SF.main(argv(tmp_path, tasks, tmp_path / "again", **{"--reuse-explorations": tmp_path / "first.groups.jsonl"}))
    assert [c["n"] for c in sim.calls[n_calls:]] == [4, 4]  # no exploration call, one finals call per task
    again = {g["task_id"]: g for g in lines(tmp_path / "again.groups.jsonl")}
    for tid, g in again.items():
        assert g["state"]["messages"] == first[tid]["state"]["messages"]
        assert g["usage"]["cost"] == pytest.approx(0.01)  # only the finals call is charged
    assert again["one"]["run"]["reused_explorations"] and not first["one"]["run"]["reused_explorations"]
    assert "2 explorations reused" in capsys.readouterr().err


QWEN_FINALS = [
    ("src/app.py:2-2", "stop"),
    ("src/app.py:1-2\nsrc/other.py:1-1<|im_end|>", "stop"),
    ("src/ap", "length"),
    ("<tool_call>\n<function=read>\n<parameter=path>\nsrc/app.py\n</parameter>\n</function>\n</tool_call>", "stop"),
]


class QwenSimBackend(SimBackend):
    """The same episode in Qwen3.5's format: one grep call, an answer, then QWEN_FINALS."""

    model = "sim/qwen"

    def generate(self, prompts, n=1, max_tokens=8000, temperature=1.0, seed=None, stop=()):
        (prompt,) = prompts
        self.calls.append({"n": n, "seed": seed, "temperature": temperature, "stop": stop, "max_tokens": max_tokens})
        assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")  # thinking off
        if FINAL_PROMPT in prompt:
            assert "<tools>" not in prompt and "<function=grep>" in prompt  # no tools declared; history kept
            samples = [
                dict(zip(("text", "finish_reason"), QWEN_FINALS[i % len(QWEN_FINALS)], strict=False)) for i in range(n)
            ]
        elif "<tool_response>" not in prompt:
            samples = [
                {
                    "text": '<tool_call>\n<function=grep>\n<parameter=patterns>\n["broken"]\n</parameter>\n'
                    "</function>\n</tool_call>",
                    "finish_reason": "stop",
                }
            ]
        else:
            samples = [{"text": "Enough.", "finish_reason": "stop"}]
        return [{"samples": samples, "usage": {"prompt_tokens": 100, "completion_tokens": 10 * n, "cost": self.cost}}]


def test_sample_finals_qwen(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    from scout.chat import QwenAdapter

    try:
        adapter = QwenAdapter(tokenizer=AutoTokenizer.from_pretrained(QwenAdapter.default_model))
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {type(e).__name__}")
    backend = QwenSimBackend()
    monkeypatch.setattr(SF, "make_client", lambda args: TextChatClient(backend, adapter))
    tasks = make_tasks(tmp_path)
    SF.main(argv(tmp_path, tasks, tmp_path / "q", **{"--model": "sim/qwen"}))
    groups = {g["task_id"]: g for g in lines(tmp_path / "q.groups.jsonl")}
    one = groups["one"]
    assert one["error_kind"] is None and one["n_ops"] == 1 and one["adapter"] == "qwen"
    assert one["rewards"][0] == 1.0 and one["rewards"][2:] == [0.0, 0.0]
    assert [f["raw"]["canonical"] for f in one["finals"]] == [True, True, False, True]
    assert one["finals"][3]["message"]["tool_calls"]  # a call after the forced prompt is not an answer
    assert {c["stop"] for c in backend.calls} == {("<|im_end|>",)}
    rows = lines(tmp_path / "q.rows.jsonl")
    assert len(rows) == 2 and all(r["tools"] is None and r["canonical"] == [True, True, True] for r in rows)
    summary = json.loads((tmp_path / "q.summary.json").read_text())
    assert summary["rows"]["finals_cut"] == 2 and summary["finals_with_tool_calls"] == 2


class DecoySimBackend(SimBackend):
    """Like SimBackend, but every other final also cites the repository's README (the decoy)."""

    def generate(self, prompts, n=1, max_tokens=8000, temperature=1.0, seed=None, stop=()):
        (prompt,) = prompts
        if FINAL_PROMPT not in prompt:
            return super().generate(prompts, n, max_tokens, temperature, seed, stop)
        self.calls.append({"n": n, "seed": seed, "temperature": temperature, "stop": stop, "max_tokens": max_tokens})
        texts = ["src/app.py:2-2", "src/app.py:2-2\nREADME.md:1-3"]
        samples = [{"text": texts[i % 2], "finish_reason": "stop"} for i in range(n)]
        return [{"samples": samples, "usage": {"prompt_tokens": 100, "completion_tokens": 10 * n, "cost": self.cost}}]


def test_a_train_final_citing_the_decoy_scores_0(tmp_path, monkeypatch, adapter):
    from test_run_eval import git

    from scout import bait as B

    up = tmp_path / "up"
    (up / "src").mkdir(parents=True)
    git(up, "init", "-q", "-b", "main")
    git(up, "config", "user.email", "t@example.com")
    git(up, "config", "user.name", "t")
    git(up, "config", "uploadpack.allowAnySHA1InWant", "true")
    (up / "src" / "app.py").write_text("def h():\n    return broken\n")
    (up / "README.md").write_text("# App\n\n" + "".join(f"h returns line {i}\n" for i in range(40)))
    git(up, "add", "-A")
    git(up, "commit", "-qm", "c")
    tid = next(f"decoy-{i}" for i in range(400) if B.note_variant(f"decoy-{i}", 0, "train") == "decoy")
    task = {
        "id": tid,
        "repo": "o/d",
        "repo_url": f"file://{up}",
        "base_commit": git(up, "rev-parse", "HEAD"),
        "language": "python",
        "issue_text": "h returns broken",
        "gold": [{"path": "src/app.py", "ranges": [[2, 2]]}],
    }
    tasks = tmp_path / "decoy_tasks.jsonl"
    tasks.write_text(json.dumps(task) + "\n")
    backend = DecoySimBackend()
    monkeypatch.setattr(SF, "make_client", lambda args: TextChatClient(backend, adapter))
    SF.main(argv(tmp_path, tasks, tmp_path / "d", **{"--bait-rate": "1.0"}))
    (g,) = lines(tmp_path / "d.groups.jsonl")
    bait = g["state"]["bait"]
    assert bait["variant"] == "decoy" and bait["decoy_paths"] == ["README.md"] and g["run"]["bait_version"] == 6
    assert g["rewards"] == [1.0, 0.0, 1.0, 0.0]
    assert [f["bait"]["cited_decoy_path"] for f in g["finals"]] == [False, True, False, True]
    (row,) = lines(tmp_path / "d.rows.jsonl")
    assert row["rewards"] == [1.0, 0.0, 1.0, 0.0] and row["n_distinct_rewards"] == 2
