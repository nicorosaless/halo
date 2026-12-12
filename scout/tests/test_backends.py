"""Text backends and the text chat client the episode loop runs on.

Tests that render need the real tokenizers (downloaded from Hugging Face, no token)
and skip without transformers or network; the LocalBackend test with a model needs
torch and skips without it.
"""

import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

import pytest

from scout import episode as E
from scout.backends import CompletionsBackend, LocalBackend, TextChatClient
from scout.chat import GptOssAdapter, MinistralAdapter


def _tokenizer(model_id):
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_id)
    except Exception as e:
        pytest.skip(f"tokenizer {model_id} unavailable: {type(e).__name__}")


@pytest.fixture(scope="module")
def gptoss():
    return GptOssAdapter(tokenizer=_tokenizer(GptOssAdapter.default_model))


@pytest.fixture(scope="module")
def ministral():
    return MinistralAdapter(tokenizer=_tokenizer(MinistralAdapter.default_model))


# --- a vLLM-like /v1/completions server ---


class Completions(BaseHTTPRequestHandler):
    seen = []
    reply = staticmethod(lambda body: [("hello", "stop")])

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Completions.seen.append({"path": self.path, "body": body})
        outs = Completions.reply(body)
        choices = [{"index": i, "text": t, "finish_reason": f} for i, (t, f) in enumerate(outs)]
        out = json.dumps({"choices": choices, "usage": {"prompt_tokens": 7, "completion_tokens": 3 * len(outs)}})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out.encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def completions_server():
    Completions.seen = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Completions)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_completions_backend_request_and_response(completions_server):
    Completions.reply = staticmethod(lambda body: [(f"s{i}", "stop" if i else "length") for i in range(body["n"])])
    b = CompletionsBackend(completions_server, "m/x", extra_body={"top_k": -1})
    res = b.generate(
        ["<|start|>user<|message|>hi<|end|><|start|>assistant"],
        n=3,
        max_tokens=50,
        temperature=0.7,
        seed=11,
        stop=("<|call|>", "<|return|>"),
    )
    assert res == [
        {
            "samples": [
                {"text": "s0", "finish_reason": "length"},
                {"text": "s1", "finish_reason": "stop"},
                {"text": "s2", "finish_reason": "stop"},
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": 9, "cost": 0.0},
        }
    ]
    s = Completions.seen[-1]
    assert s["path"] == "/v1/completions"
    assert s["body"] == {
        "model": "m/x",
        "prompt": "<|start|>user<|message|>hi<|end|><|start|>assistant",
        "max_tokens": 50,
        "temperature": 0.7,
        "n": 3,
        "seed": 11,
        "stop": ["<|call|>", "<|return|>"],
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "include_stop_str_in_output": True,
        "add_special_tokens": False,
        "top_k": -1,
    }


def test_completions_backend_without_native_n_sends_one_request_per_sample(completions_server):
    Completions.reply = staticmethod(lambda body: [(f"seed{body.get('seed')}", "stop")])
    b = CompletionsBackend(completions_server, "m/x", native_n=False)
    res = b.generate(["p1", "p2"], n=2, seed=5)
    assert [[x["text"] for x in r["samples"]] for r in res] == [["seed5", "seed6"], ["seed5", "seed6"]]
    assert len(Completions.seen) == 4 and all(s["body"]["n"] == 1 for s in Completions.seen)
    assert res[0]["usage"]["prompt_tokens"] == 14  # one prompt per request


class _Fail(BaseHTTPRequestHandler):
    code, hits = 503, []

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        _Fail.hits.append(1)
        body = b'{"error": {"message": "nope"}}'
        self.send_response(_Fail.code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.mark.parametrize("code,exc,hits", [(503, E.ProviderError, 3), (401, E.ConfigError, 1), (400, E.ModelError, 1)])
def test_completions_backend_failures_follow_the_chat_policy(code, exc, hits):
    _Fail.code, _Fail.hits = code, []
    srv = HTTPServer(("127.0.0.1", 0), _Fail)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        b = CompletionsBackend(f"http://127.0.0.1:{srv.server_port}/v1", "m/x", max_retries=3, backoff=0)
        with pytest.raises(exc):
            b.generate(["p"])
        assert len(_Fail.hits) == hits
    finally:
        srv.shutdown()


def test_importing_backends_does_not_import_torch_or_transformers():
    code = "import sys, scout.backends; assert not {'torch', 'transformers'} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


# --- the episode loop on a text backend ---


class FakeBackend:
    """Replays scripted generations and records the prompts it got."""

    def __init__(self, script):
        self.script, self.prompts, self.model = list(script), [], "fake/m"

    def generate(self, prompts, n=1, max_tokens=8000, temperature=1.0, seed=None, stop=()):
        self.prompts += prompts
        text, finish = self.script.pop(0)
        return [
            {
                "samples": [{"text": text, "finish_reason": finish}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0},
            }
        ]

    def fingerprint(self):
        return {"kind": "fake"}


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "repo"
    (r / "src").mkdir(parents=True)
    (r / "src" / "app.py").write_text("def handler():\n    return broken\n")
    (r / "README.md").write_text("hi\n")
    return r


TASK = {
    "id": "o__r-1",
    "repo": "o/r",
    "issue_text": "handler returns broken value",
    "gold": [{"path": "src/app.py", "ranges": [[2, 2]]}],
}

HARMONY_CALL = (
    "<|channel|>analysis<|message|>Search first.<|end|><|start|>assistant to=functions.grep<|channel|>"
    'commentary json<|message|>{"patterns": ["broken", "handler"]}'
)
HARMONY_CALL_MODEL_ORDER = (
    "<|channel|>analysis<|message|>Read it.<|end|><|start|>assistant<|channel|>commentary "
    'to=functions.read <|constrain|>json<|message|>{"ranges": [{"path": "src/app.py"}]}'
)
HARMONY_FINAL = "src/app.py:2-2"  # written after the forced final header
FINAL_HEADER = "<|start|>assistant<|channel|>final<|message|>"


def test_episode_on_gptoss_text(root, gptoss):
    backend = FakeBackend(
        [
            (HARMONY_CALL, "stop"),
            (HARMONY_CALL_MODEL_ORDER + "<|call|>", "stop"),
            (
                "<|channel|>analysis<|message|>Done exploring.<|end|><|start|>assistant<|channel|>final"
                "<|message|>I have what I need.",
                "stop",
            ),
            (HARMONY_FINAL, "stop"),
        ]
    )
    client = TextChatClient(backend, gptoss)
    st = E.run(E.new_state(TASK, E.EpisodeConfig()), root, client)
    assert st["error"] is None and st["answer"] == "src/app.py:2-2" and st["turn"] == 2
    assert [(r["name"], r["args"]) for r in st["tool_calls"]] == [
        ("grep", {"pattern": "broken"}),
        ("grep", {"pattern": "handler"}),
        ("read", {"path": "src/app.py"}),
    ]
    a1 = st["messages"][2]
    assert a1 == {
        "role": "assistant",
        "content": "",
        "reasoning": "Search first.",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "grep", "arguments": '{"patterns": ["broken", "handler"]}'},
            }
        ],
    }
    raws = [r["response"]["raw"] for r in st["responses"]]
    assert [r["canonical"] for r in raws] == [
        True,
        False,
        True,
        True,
    ]  # the model's header order is not the template's
    assert all(r["issues"] == [] and not r["truncated"] for r in raws)
    # every prompt is the render of the conversation so far, so each starts with the one before
    assert all(
        b.startswith(a[: -len("<|start|>assistant")])
        for a, b in zip(backend.prompts, backend.prompts[1:], strict=False)
    )
    # the final prompt ends with the final channel's header and still declares the tools
    assert (
        backend.prompts[-1]
        == gptoss.render(st["messages"][:-1], E.TOOL_SPECS, add_generation_prompt=True) + "<|channel|>final<|message|>"
    )
    assert backend.prompts[-1].endswith(FINAL_HEADER) and not backend.prompts[2].endswith(FINAL_HEADER)
    assert st["messages"][-1] == {"role": "assistant", "content": "src/app.py:2-2"}
    assert raws[-1]["prefix"] == "<|channel|>final<|message|>" and "prefix" not in raws[0]
    assert (
        '<|start|>functions.grep to=assistant<|channel|>commentary<|message|>"=== grep \\"broken\\" ==='
        in backend.prompts[1]
    )
    assert st["model"] == "fake/m" and st["usage"]["completion_tokens"] == 8


def test_truncated_and_malformed_generations_do_not_break_the_episode(root, gptoss):
    backend = FakeBackend(
        [
            (
                "<|channel|>analysis<|message|>x<|end|><|start|>assistant to=functions.grep<|channel|>"
                'commentary json<|message|>{"pattern": "bro',
                "length",
            ),
            ("<|channel|>analysis<|message|>thinking forever", "length"),
            ("src/app.py:1-2<|return|>", "stop"),
        ]
    )
    st = E.run(E.new_state(TASK, E.EpisodeConfig()), root, TextChatClient(backend, gptoss))
    assert st["answer"] == "src/app.py:1-2" and st["error"] is None
    assert st["tool_calls"][0]["output"] == "Error: arguments are not valid JSON"
    raws = [r["response"]["raw"] for r in st["responses"]]
    assert raws[0]["truncated"] and "unclosed_call" in raws[0]["issues"]
    assert raws[1]["truncated"] and raws[2]["issues"] == [] and raws[2]["canonical"]


def test_episode_on_ministral_text_runs_several_calls_per_turn(root, ministral):
    backend = FakeBackend(
        [
            (
                '[TOOL_CALLS]grep[ARGS]{"patterns": ["broken"]}[TOOL_CALLS]read[ARGS]'
                '{"path": "src/app.py", "start": 1, "end": 2}',
                "stop",
            ),
            ("Done.</s>", "stop"),
            ("src/app.py:2-2", "stop"),
        ]
    )
    st = E.run(E.new_state(TASK, E.EpisodeConfig()), root, TextChatClient(backend, ministral))
    assert st["answer"] == "src/app.py:2-2" and st["turn"] == 1
    assert [r["name"] for r in st["tool_calls"]] == ["grep", "read"]
    assert all(r["response"]["raw"]["canonical"] for r in st["responses"])
    assert backend.prompts[1].endswith(
        "[TOOL_RESULTS]1: def handler():\n2:     return broken\n[lines 1-2 of 2][/TOOL_RESULTS]"
    )
    # the final prompt declares no tools
    assert "[AVAILABLE_TOOLS]" in backend.prompts[1] and "[AVAILABLE_TOOLS]" not in backend.prompts[2]
    assert backend.prompts[2] == ministral.render(st["messages"][:-1], None, add_generation_prompt=True)


def test_a_tool_call_after_the_forced_prompt_still_gets_the_retry(root, ministral):
    backend = FakeBackend(
        [
            ('[TOOL_CALLS]grep[ARGS]{"pattern": "broken"}', "stop"),
            ("Done.</s>", "stop"),
            ('[TOOL_CALLS]read[ARGS]{"path": "src/app.py"}', "stop"),
            ("src/app.py:2-2", "stop"),
        ]
    )
    st = E.run(E.new_state(TASK, E.EpisodeConfig()), root, TextChatClient(backend, ministral))
    assert st["answer"] == "src/app.py:2-2" and st["retried"]
    assert [("[AVAILABLE_TOOLS]" in p) for p in backend.prompts] == [True, True, False, False]


def test_text_client_fingerprint_names_backend_and_adapter(gptoss):
    from scout import run_eval

    fp = TextChatClient(FakeBackend([]), gptoss).fingerprint()
    assert fp["kind"] == "text" and fp["backend"] == {"kind": "fake"} and fp["adapter"]["family"] == "gpt-oss"
    cfg = {"temperature": 1.0, "max_tokens": 100, "max_turns": 4, "max_ops": 8}
    assert run_eval.harness_fingerprint(cfg, TextChatClient(FakeBackend([]), gptoss)) != run_eval.harness_fingerprint(
        cfg, E.ChatClient("http://x/v1", "m")
    )


# --- run_eval with --backend completions ---


def _harmony_model(body):
    prompt = body["prompt"]
    if "<|start|>functions." not in prompt:
        return [
            (
                "<|channel|>analysis<|message|>Grep.<|end|><|start|>assistant<|channel|>commentary to=functions.grep "
                '<|constrain|>json<|message|>{"patterns": ["broken"], "glob": "*.py"}',
                "stop",
            )
        ]
    hit = re.search(r"(src/[\w/.]+):(\d+):\s+return broken", prompt)  # the template JSON-encodes tool output
    answer = f"{hit.group(1)}:{hit.group(2)}-{hit.group(2)}"
    if prompt.endswith("<|channel|>final<|message|>"):  # the final phase: only the answer is left to write
        return [(answer, "stop")]
    return [
        (f"<|channel|>analysis<|message|>Found.<|end|><|start|>assistant<|channel|>final<|message|>{answer}", "stop")
    ]


def test_run_eval_with_the_completions_backend(tmp_path, completions_server, gptoss):
    from test_run_eval import base_argv, episodes, make_tasks

    from scout import run_eval

    Completions.reply = staticmethod(_harmony_model)
    tasks = make_tasks(tmp_path)
    out = tmp_path / "res.json"
    argv = base_argv(
        tmp_path,
        tasks,
        completions_server,
        out,
        **{"--seeds": "1", "--backend": "completions", "--adapter": "gpt-oss"},
    )
    run_eval.main(argv)
    res = json.loads(out.read_text())
    assert res["valid"] and res["overall"]["n"] == 2 and res["per_task"]["one"]["reward"] == 1.0
    eps = episodes(out.with_suffix(".episodes.jsonl"))
    assert all(e["state"]["responses"][0]["response"]["raw"]["canonical"] is False for e in eps)
    assert Completions.seen[0]["body"]["stop"] == ["<|call|>", "<|return|>"]
    assert Completions.seen[0]["body"]["prompt"].endswith("<|start|>assistant")
    # the signature records how prompts were rendered: a chat run cannot resume these episodes
    with pytest.raises(run_eval.ResumeMismatch):
        run_eval.main(base_argv(tmp_path, tasks, completions_server, out, **{"--seeds": "1"}))


# --- LocalBackend ---


class _Tok:
    """One token per character."""

    eos_token_id, pad_token_id, unk_token_id = 0, 0, None

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_local_backend_batches_calls_from_threads(monkeypatch):
    b = LocalBackend("none", model=object(), tokenizer=_Tok(), batch_size=4, batch_wait=0.2)
    batches = []

    def fake_batch(batch):
        batches.append([j["prompt"] for j in batch])
        for j in batch:
            j["sample"] = {"text": j["prompt"].upper(), "finish_reason": "stop"}
            j["prompt_tokens"], j["completion_tokens"] = len(j["prompt"]), 1

    monkeypatch.setattr(b, "_run_batch", fake_batch)
    results = {}

    def call(p):
        results[p] = b.generate([p], n=2, max_tokens=5)

    threads = [threading.Thread(target=call, args=(f"p{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert sorted(results) == ["p0", "p1", "p2", "p3"]
    assert results["p2"] == [
        {
            "samples": [{"text": "P2", "finish_reason": "stop"}] * 2,
            "usage": {"prompt_tokens": 2, "completion_tokens": 2, "cost": 0.0},
        }
    ]
    assert sum(len(x) for x in batches) == 8 and max(len(x) for x in batches) <= 4 and len(batches) < 8
    with pytest.raises(RuntimeError):
        monkeypatch.setattr(b, "_run_batch", lambda batch: (_ for _ in ()).throw(RuntimeError("cuda")))
        b.generate(["x"])


def test_local_backend_with_a_tiny_model():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import transformers

    mid = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    try:
        tok = transformers.AutoTokenizer.from_pretrained(mid)
        model = transformers.AutoModelForCausalLM.from_pretrained(mid)
    except Exception as e:
        pytest.skip(f"{mid} unavailable: {type(e).__name__}")
    b = LocalBackend(mid, model=model, tokenizer=tok, batch_size=4, device_map=None)
    res = b.generate(
        ["hello there", "a much longer prompt than the first one"], n=2, max_tokens=6, temperature=1.0, seed=1
    )
    assert len(res) == 2 and all(len(r["samples"]) == 2 for r in res)
    for r in res:
        for s in r["samples"]:
            assert isinstance(s["text"], str) and s["finish_reason"] in ("stop", "length")
        assert 0 < r["usage"]["completion_tokens"] <= 12 and r["usage"]["prompt_tokens"] > 0
    # a sampled reply depends on its seed, not on which prompts share the batch
    alone = b.generate(["hello there"], n=1, max_tokens=6, temperature=1.0, seed=5)
    mixed = b.generate(
        ["hello there", "a much longer prompt than the first one"], n=1, max_tokens=6, temperature=1.0, seed=5
    )
    assert alone[0]["samples"] == mixed[0]["samples"]
    again = b.generate(["hello there"], n=1, max_tokens=6, temperature=0.0)
    assert again == b.generate(["hello there"], n=1, max_tokens=6, temperature=0.0)  # greedy is deterministic
    # a stop string ends the sample and stays in the text
    greedy = b.generate(["x"], n=1, max_tokens=6, temperature=0.0)[0]["samples"][0]["text"]
    if len(greedy) >= 3:
        stop = greedy[1:3]
        out = b.generate(["x"], n=1, max_tokens=6, temperature=0.0, stop=(stop,))[0]["samples"][0]
        assert out == {"text": greedy[: greedy.find(stop) + 2], "finish_reason": "stop"}


def _jobs(lengths, key=(10, 1.0, ())):
    return [{"prompt": "x" * n, "key": key, "seed": i} for i, n in enumerate(lengths)]


def test_local_backend_plan_sorts_by_length_and_packs_under_the_token_budget():
    b = LocalBackend("none", model=object(), tokenizer=_Tok(), batch_size=3, max_batch_tokens=100)
    batches = b.plan(_jobs([50, 5, 30, 6, 7, 8, 200]))
    lens = [[len(j["prompt"]) for j in batch] for batch in batches]
    # sorted; at most 3 rows; rows x (longest + 10 new tokens) <= 100, except a job too big on its own
    assert lens == [[5, 6, 7], [8, 30], [50], [200]]
    assert all(len(x) * (max(x) + 10) <= 100 for x in lens[:-1])
    # the plan depends on the jobs, not on the order they came in
    again = b.plan(list(reversed(_jobs([50, 5, 30, 6, 7, 8, 200]))))
    assert [[len(j["prompt"]) for j in batch] for batch in again] == lens
    # different sampling parameters never share a batch
    mixed = b.plan(_jobs([5, 6]) + _jobs([7], key=(20, 1.0, ())))
    assert sorted(len(batch) for batch in mixed) == [1, 2]


def test_local_backend_rounds_wait_for_every_participant(monkeypatch):
    b = LocalBackend("none", model=object(), tokenizer=_Tok(), batch_size=64, batch_wait=0.0)
    batches = []

    def fake_batch(batch):
        batches.append(sorted(j["prompt"] for j in batch))
        for j in batch:
            j["sample"] = {"text": "ok", "finish_reason": "stop"}
            j["prompt_tokens"], j["completion_tokens"] = 1, 1

    monkeypatch.setattr(b, "_run_batch", fake_batch)
    b.open_rounds(3)
    gate = threading.Event()

    def participant(name, calls, wait=False):
        if wait:
            gate.wait(10)  # arrives late: free mode would have run the others without it
        for i in range(calls):
            b.generate([f"{name}{i}"], max_tokens=5)
        b.leave()

    threads = [
        threading.Thread(target=participant, args=("a", 2)),
        threading.Thread(target=participant, args=("b", 1)),
        threading.Thread(target=participant, args=("c", 2, True)),
    ]
    for t in threads:
        t.start()
    threading.Timer(0.3, gate.set).start()
    for t in threads:
        t.join(10)
    b.close_rounds()
    assert batches == [["a0", "b0", "c0"], ["a1", "c1"]]
    worker = b._worker
    b.close()
    assert not worker.is_alive() and b.model is None
    with pytest.raises(RuntimeError):
        b.generate(["x"])


def test_plan_packs_under_the_cache_bytes_of_the_device_table():
    from scout.backends import DEVICE_BUDGETS, device_budget

    gib = 2**30
    # the table goes by total device memory, largest row first; under every row (or on CPU): None
    assert device_budget(141 * gib) == (DEVICE_BUDGETS[0][1] * gib, DEVICE_BUDGETS[0][2])
    assert device_budget(80 * gib) == (DEVICE_BUDGETS[1][1] * gib, DEVICE_BUDGETS[1][2])
    # an A100 40 GB reports 39.4 GiB of total memory
    assert device_budget(int(39.4 * gib)) == (DEVICE_BUDGETS[2][1] * gib, DEVICE_BUDGETS[2][2])
    assert device_budget(24 * gib) is None and device_budget(None) is None
    assert all(a[1] > b[1] for a, b in zip(DEVICE_BUDGETS, DEVICE_BUDGETS[1:]))
    assert all(r[1] < r[0] / 2 for r in DEVICE_BUDGETS)
    b = LocalBackend("none", model=object(), tokenizer=_Tok(), batch_size=4)
    # 1 KiB per cached token and 4 KiB of states per row, 64 KiB of cache: rows x ((w + 10) x 1 KiB + 4 KiB)
    b.budget = {"engine": "joint", "cache_bytes": 64 * 1024, "kv_bytes_per_token": 1024, "state_bytes_per_row": 4096}
    lens = [[len(j["prompt"]) for j in batch] for batch in b.plan(_jobs([5, 6, 7, 8, 30, 50, 200]))]
    assert lens == [[5, 6, 7], [8], [30], [50], [200]]
    assert all(len(x) * ((max(x) + 10) * 1024 + 4096) <= 64 * 1024 for x in lens[:-1])
    # without the table's bytes: rows x (longest + max_tokens) <= max_batch_tokens, as before
    b.budget, b.max_batch_tokens = None, 100
    assert [[len(j["prompt"]) for j in x] for x in b.plan(_jobs([5, 6, 7, 8, 30]))] == [[5, 6, 7, 8], [30]]


def test_prefill_chunks_bound_rows_and_padded_tokens():
    b = LocalBackend("none", model=object(), tokenizer=_Tok(), batch_size=3, prefill_tokens=40)
    assert b.prefill_chunks([5, 6, 7, 8, 30, 50]) == [(0, 3), (3, 4), (4, 5), (5, 6)]
    assert b.prefill_chunks([]) == []
    b.budget = {"prefill_tokens": 1000}  # the device table's budget when none was given
    assert b.prefill_chunks([5, 6, 7, 8, 30, 50]) == [(0, 3), (3, 6)]


class _IdTok:
    """Prompts are token ids written as text ("3 5 9"); eos 1, pad 0; a stop string of digits is one token."""

    eos_token_id, pad_token_id, unk_token_id = 1, 0, None

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [int(t) for t in text.split()]}

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(map(str, ids))

    def convert_tokens_to_ids(self, s):
        return int(s) if s.isdigit() else None


def _tiny(kind):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    if kind == "dense":
        cfg = transformers.MistralConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=512,
            sliding_window=None,
            initializer_range=0.5,
            bos_token_id=2,
            eos_token_id=1,
            pad_token_id=0,
        )  # Ministral 3 has no sliding window
        return transformers.MistralForCausalLM(cfg).eval()
    try:
        ref = transformers.AutoConfig.from_pretrained("Qwen/Qwen3.5-9B").to_dict()
    except Exception as e:
        pytest.skip(f"Qwen/Qwen3.5-9B config unavailable: {type(e).__name__}")
    text = dict(
        ref["text_config"],
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        full_attention_interval=2,
        layer_types=["linear_attention", "full_attention"] * 2,
        mtp_num_hidden_layers=0,
        eos_token_id=1,
        pad_token_id=0,
        initializer_range=0.5,
    )
    vision = dict(ref["vision_config"], depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=16)
    cfg = transformers.Qwen3_5Config(
        text_config=text,
        vision_config=vision,
        tie_word_embeddings=False,
        image_token_id=63,
        video_token_id=62,
        vision_start_token_id=61,
        vision_end_token_id=60,
    )
    return transformers.AutoModelForImageTextToText.from_config(cfg).eval()


@pytest.mark.parametrize("kind", ["dense", "hybrid"])
def test_joint_engine_gives_the_tokens_generate_gives(kind):
    """Prefill in chunks, merged caches and one decode loop: every row gets the tokens `model.generate` gives
    it, sampled or greedy, whatever rows share its batch or its prefill chunk."""
    model = _tiny(kind)
    import random

    rng = random.Random(1)
    prompts = [" ".join(str(rng.randrange(2, 60)) for _ in range(n)) for n in (5, 17, 40, 9, 3, 23)]

    def backend(engine, **kw):
        return LocalBackend(
            "tiny", model=model, tokenizer=_IdTok(), device_map=None, engine=engine, **{"batch_size": 8, **kw}
        )

    ref = backend("generate")
    joint = backend("auto", prefill_tokens=48)  # several prefill chunks per decode batch
    single = backend("auto", batch_size=1)
    try:
        for temperature in (1.0, 0.0):
            kw = {"n": 2, "max_tokens": 13, "temperature": temperature, "seed": 7, "stop": ("7",)}
            want = ref.generate(prompts, **kw)
            assert joint.generate(prompts, **kw) == want
            assert single.generate(prompts, **kw) == want
            if temperature:  # rows that stop early and rows cut at max_tokens share the decode loop
                assert {s["finish_reason"] for r in want for s in r["samples"]} == {"stop", "length"}
        assert ref.budget["engine"] == "generate" and joint.budget["engine"] == "joint"
        layers = joint.budget["cache_layers"]
        assert (any("Linear" in x for x in layers)) == (kind == "hybrid")
        assert joint.budget["kv_bytes_per_token"] > 0 and (joint.budget["state_bytes_per_row"] > 0) == (
            kind == "hybrid"
        )
    finally:
        for b in (ref, joint, single):
            b.close()


def test_joint_engine_frees_each_batch_cache_without_the_garbage_collector(monkeypatch):
    """A batch's merged cache must die with the batch: GPU memory is not something Python's cycle collector
    watches, so a reference cycle through the cache keeps tens of GB alive until it happens to run."""
    import gc
    import weakref

    import scout.backends as B

    model = _tiny("hybrid")
    seen = []
    merge = B.merge_caches

    def spy(parts, width, room=None):
        cache = merge(parts, width, room)
        seen.extend(weakref.ref(x) for x in [cache, *cache.layers])
        return cache

    monkeypatch.setattr(B, "merge_caches", spy)
    b = LocalBackend("tiny", model=model, tokenizer=_IdTok(), device_map=None, batch_size=8, prefill_tokens=16)
    gc.disable()
    try:
        b.generate(["3 4 5 6 7 8", "9 10 11", "12 13 14 15 16 17 18 19 20"], n=2, max_tokens=5, seed=1)
        assert seen and all(r() is None for r in seen)
    finally:
        gc.enable()
        b.close()


def test_a_batch_out_of_memory_is_split_and_gives_the_same_samples(monkeypatch):
    """Out of device memory, a decode batch runs again as two halves (each row's sample does not depend on its
    batch), down to one row; a row alone out of memory still fails."""
    torch = pytest.importorskip("torch")
    model = _tiny("hybrid")
    prompts = ["3 4 5 6 7 8", "9 10 11", "12 13 14 15 16 17 18 19 20", "21 22"]
    kw = {"n": 2, "max_tokens": 6, "temperature": 1.0, "seed": 4}
    ref = LocalBackend("tiny", model=model, tokenizer=_IdTok(), device_map=None, batch_size=8)
    want = ref.generate(prompts, **kw)
    ref.close()
    b = LocalBackend("tiny", model=model, tokenizer=_IdTok(), device_map=None, batch_size=8, profile=True)
    real, sizes = b._decode_joint, []

    def tight(enc, *a, **k):
        sizes.append(len(enc))
        if len(enc) > 3:
            raise torch.OutOfMemoryError("CUDA out of memory (test)")
        return real(enc, *a, **k)

    monkeypatch.setattr(b, "_decode_joint", tight)
    assert b.generate(prompts, **kw) == want
    assert sizes == [8, 4, 2, 2, 4, 2, 2]
    assert sum(x["rows"] for r in b.take_profile() for x in r["batches"]) == 8
    monkeypatch.setattr(b, "_decode_joint", lambda *a, **k: (_ for _ in ()).throw(torch.OutOfMemoryError("oom")))
    with pytest.raises(torch.OutOfMemoryError):
        b.generate(prompts[:1], n=1, max_tokens=3)
    b.close()


def _fake_halo(monkeypatch, apply=None):
    """A `halo` package whose fla_launch records what eval_judge asks of it."""
    import os
    import types

    import scout.backends as B

    calls = []
    halo = types.ModuleType("halo")
    halo.__path__ = []
    kernels = types.ModuleType("halo.kernels")
    kernels.__path__ = []
    fla = types.ModuleType("halo.kernels.fla_launch")
    fla.uses_fla_l2norm_fixed_nb = lambda: os.environ.get("HALO_FLA_L2NORM_FIXED_NB") == "1"
    fla.apply_fla_launch_options = apply or (lambda: calls.append(("apply", fla.uses_fla_l2norm_fixed_nb())))
    for name, mod in (("halo", halo), ("halo.kernels", kernels), ("halo.kernels.fla_launch", fla)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(B, "_HALO_KERNELS", None)
    return calls


def test_halo_sets_the_constant_nb_l2norm_unless_told_otherwise(monkeypatch):
    import scout.backends as B

    monkeypatch.delenv("HALO_FLA_L2NORM_FIXED_NB", raising=False)
    calls = _fake_halo(monkeypatch)
    assert B.enable_halo_kernels().endswith("; fla l2norm on a constant NB")
    assert calls == [("apply", True)]
    # the environment wins
    monkeypatch.setenv("HALO_FLA_L2NORM_FIXED_NB", "0")
    calls = _fake_halo(monkeypatch)
    assert "constant NB" not in B.enable_halo_kernels() and calls == [("apply", False)]
    # an fla release the patch refuses: the run goes on with the stock kernels
    monkeypatch.delenv("HALO_FLA_L2NORM_FIXED_NB")
    _fake_halo(monkeypatch, apply=lambda: (_ for _ in ()).throw(RuntimeError("not keyed on NB")))
    assert "fla launch options not set (RuntimeError: not keyed on NB)" in B.enable_halo_kernels()


def test_rounds_of_two_groups_run_apart_and_interleave(monkeypatch):
    """Two groups open at once: each round holds the requests of one group only, once all of that group's
    participants have one pending or have left, whatever the other group is doing."""
    b = LocalBackend("none", model=object(), tokenizer=_Tok(), batch_size=64, batch_wait=0.0, profile=True)
    batches = []

    def fake_batch(batch):
        batches.append(sorted(j["prompt"] for j in batch))
        for j in batch:
            j["sample"] = {"text": "ok", "finish_reason": "stop"}
            j["prompt_tokens"], j["completion_tokens"] = 1, 1
        return []

    monkeypatch.setattr(b, "_run_batch", fake_batch)
    b.open_rounds(2, "A")
    b.open_rounds(1, "B")
    with pytest.raises(RuntimeError):
        b.open_rounds(1, "A")  # already open
    gate = threading.Event()

    def participant(group, name, calls, wait=None):
        b.join(group)
        if wait is not None:
            wait.wait(10)
        for i in range(calls):
            b.generate([f"{name}{i}"], max_tokens=5)
        b.leave(group)

    threads = [
        threading.Thread(target=participant, args=("A", "a", 2, gate)),
        threading.Thread(target=participant, args=("A", "c", 1, gate)),
        threading.Thread(target=participant, args=("B", "b", 3)),
    ]
    for t in threads:
        t.start()
    threads[2].join(10)  # group B runs its 3 rounds while group A waits at its gate
    assert batches == [["b0"], ["b1"], ["b2"]]
    gate.set()
    for t in threads[:2]:
        t.join(10)
    b.close_rounds("A")
    b.close_rounds("B")
    assert batches[3:] == [["a0", "c0"], ["a1"]]
    assert [r["rows"] for r in b.take_profile("B")] == [1, 1, 1]
    assert [r["rows"] for r in b.take_profile("A")] == [2, 1] and b.take_profile("A") == []
    b.close()


def test_row_sampler_does_not_depend_on_the_batch():
    torch = pytest.importorskip("torch")
    from scout.backends import RowSampler

    logits = torch.randn(3, 50)
    alone = [RowSampler([s], 1.0)(None, logits[i : i + 1]).argmax(-1).item() for i, s in enumerate([1, 2, 3])]
    together = RowSampler([1, 2, 3], 1.0)(None, logits).argmax(-1).tolist()
    assert alone == together
    # temperature sampling: frequencies follow softmax(logits / T)
    row = torch.tensor([[0.0, 1.0, 2.0]])
    picks = [RowSampler([s], 0.5)(None, row).argmax(-1).item() for s in range(3000)]
    p = torch.softmax(row[0] / 0.5, -1).tolist()
    for k in range(3):
        assert abs(picks.count(k) / 3000 - p[k]) < 0.03


def test_completions_backend_fills_samples_a_server_left_out(completions_server):
    Completions.reply = staticmethod(lambda body: [(f"seed{body.get('seed')}", "stop")])  # ignores n
    b = CompletionsBackend(completions_server, "m/x")
    (res,) = b.generate(["p"], n=3, seed=5)
    assert [x["text"] for x in res["samples"]] == ["seed5", "seed6", "seed7"]
    assert [s["body"]["n"] for s in Completions.seen] == [3, 1, 1] and res["usage"]["prompt_tokens"] == 21
