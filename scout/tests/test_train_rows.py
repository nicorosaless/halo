"""Rows for Halo's offline GRPO: Halo's own renderer gives back, character for character,
the text the adapter produced in the rollout.

Halo's rendering code is loaded from a Halo checkout ($HALO_SRC) through scout/tests/halo_shim.py
(Halo's modules unchanged; only the package __init__ and the rank lookup are skipped, as they
import torch). Rows go through `datasets.load_dataset("json")`, the loader Halo calls for a
.jsonl file. Tokenizers come from Hugging Face. Set SCOUT_REAL_EPISODES to an episodes file
written with a text backend to check real rollouts too.
"""

import json
import os

import halo_shim
import pytest

from scout import episode as E
from scout.chat import GptOssAdapter, MinistralAdapter, QwenAdapter, neutral_message
from scout.tools import TOOL_SPECS
from scout.train.rows import make_row, row_from_episode, row_from_group

pytestmark = pytest.mark.skipif(halo_shim.halo_src() is None, reason="no Halo checkout (HALO_SRC)")


def _tokenizer(model_id):
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_id)
    except Exception as e:
        pytest.skip(f"tokenizer {model_id} unavailable: {type(e).__name__}")


@pytest.fixture(scope="module")
def gptoss():
    a = GptOssAdapter(tokenizer=_tokenizer(GptOssAdapter.default_model))
    # what Halo does for `chat_template: <scout template>` with `force_chat_template: true`
    halo_tok = _tokenizer(GptOssAdapter.default_model)
    halo_tok.chat_template = a.chat_template
    return a, halo_tok


@pytest.fixture(scope="module")
def ministral():
    return MinistralAdapter(tokenizer=_tokenizer(MinistralAdapter.default_model)), _tokenizer(
        MinistralAdapter.default_model
    )


@pytest.fixture(scope="module")
def qwen():
    return QwenAdapter(tokenizer=_tokenizer(QwenAdapter.default_model)), _tokenizer(QwenAdapter.default_model)


@pytest.fixture
def families(gptoss, ministral, qwen):
    return {"gpt-oss": gptoss, "ministral": ministral, "qwen": qwen}


def call(name, args):
    return {"id": "call_0", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def prompt_for(family):
    st = E.new_state(
        {"id": "t1", "repo": "o/r", "issue_text": 'handler returns "broken"\nsee `src/app.py`'}, E.EpisodeConfig()
    )
    msgs = st["messages"]
    if family == "gpt-oss":
        msgs += [
            {
                "role": "assistant",
                "content": "",
                "reasoning": "Search.",
                "tool_calls": [call("grep", {"patterns": ["broken", "handler"]})],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": '=== grep "broken" ===\nsrc/app.py:2: x = "broken"'},
            {
                "role": "assistant",
                "content": "",
                "reasoning": "Read.",
                "tool_calls": [call("read", {"ranges": [{"path": "src/app.py"}]})],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": '1: def handler():\n2: x = "broken"'},
        ]
    elif family == "ministral":
        msgs += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    call("grep", {"patterns": ["broken"]}),
                    dict(call("glob", {"pattern": "src/**"}), id="call_1"),
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": 'src/app.py:2: x = "broken"'},
            {"role": "tool", "tool_call_id": "call_1", "content": "src/app.py"},
        ]
    else:  # qwen: three calls in one turn, then one with content before its call
        msgs += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    call("grep", {"patterns": ["broken", "handler"], "glob": "src/**/*.py"}),
                    dict(call("glob", {"pattern": "src/**"}), id="call_1"),
                    dict(call("read", {"ranges": [{"path": "src/app.py", "start": 1, "end": 2}]}), id="call_2"),
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": 'src/app.py:2: x = "broken"'},
            {"role": "tool", "tool_call_id": "call_1", "content": "src/app.py"},
            {"role": "tool", "tool_call_id": "call_2", "content": '1: def handler():\n2: x = "broken"'},
            {
                "role": "assistant",
                "content": "Checking the caller.",
                "tool_calls": [call("read", {"path": "src/main.py", "start": 1, "end": 20})],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": "1: handler()"},
        ]
    return msgs + [{"role": "user", "content": E.FINAL_PROMPT}]


# raw generations as a server returns them (stop token stripped) and how they ended
RAW = {
    "gpt-oss": [
        (
            "<|channel|>analysis<|message|>It is line 2.<|end|><|start|>assistant<|channel|>final<|message|>"
            "src/app.py:2-2",
            "stop",
        ),
        ("<|channel|>final<|message|>src/app.py:1-2\nsrc/other.py:1-1", "stop"),
        ("<|channel|>final<|message|>src/app.py:2-2<|return|>", "stop"),
        (
            "<|channel|>analysis<|message|>More.<|end|><|start|>assistant to=functions.read<|channel|>commentary "
            'json<|message|>{"path": "src/app.py"}',
            "stop",
        ),
    ],
    "ministral": [
        ("src/app.py:2-2", "stop"),
        ("src/app.py:1-2\nsrc/other.py:1-1</s>", "stop"),
        ("I think it is src/app.py:2-2", "stop"),
        ('[TOOL_CALLS]read[ARGS]{"path": "src/app.py"}', "stop"),
    ],
    "qwen": [
        ("src/app.py:2-2", "stop"),
        ("src/app.py:1-2\nsrc/other.py:1-1<|im_end|>", "stop"),
        (
            "More.\n\n<tool_call>\n<function=read>\n<parameter=path>\nsrc/app.py\n</parameter>\n"
            "<parameter=start>\n1\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=glob>\n"
            '<parameter=patterns>\n["src/*", "lib/*"]\n</parameter>\n</function>\n</tool_call>',
            "stop",
        ),
        (
            "<tool_call>\n<function=read>\n<parameter=path>\nsrc/app.py\n</parameter>\n</function>\n"
            "</tool_call><|im_end|>",
            "stop",
        ),
    ],
}


def _rows_through_halo(tmp_path, rows, halo_tok):
    """Write rows as JSONL, load them as Halo does, and render each with Halo's code."""
    import datasets

    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    loaded = datasets.load_dataset("json", data_files=str(path), split="train")
    return [(dict(r), halo_shim.render_offline_row(dict(r), halo_tok)) for r in loaded]


@pytest.mark.parametrize("family", ["gpt-oss", "ministral", "qwen"])
def test_halo_renders_the_rollout_text(tmp_path, family, families):
    adapter, halo_tok = families[family]
    chat_render, _, _ = halo_shim.load()
    # Halo keeps a call's argument text as written for gpt-oss and Ministral; Qwen3.5's template writes one block
    # per argument, so Halo parses the text into a mapping, as the adapter does
    assert chat_render.supports_wire_form_arguments(halo_tok, with_tools=True) == (family != "qwen")
    prompt = prompt_for(family)
    gen_prompt = adapter.render(prompt, TOOL_SPECS, add_generation_prompt=True)
    rollouts, comps, raws = [], [], []
    for text, finish in RAW[family]:
        msg = neutral_message(adapter.parse(text, finish == "stop"))
        rollouts.append(gen_prompt + adapter.closed_text(text, finish == "stop"))  # what the policy saw and wrote
        comps.append([msg])
        raws.append({"text": text, "finish_reason": finish})
    row, rep = make_row(adapter, prompt, comps, [0.9, 0.4, 0.4, 0.0], raws=raws, meta={"task_id": "t1"})
    assert rep["dropped"] == [] and row["canonical"] == [True] * 4 and row["n_distinct_rewards"] == 3
    other, _ = make_row(adapter, prompt[:2] + [prompt[-1]], comps[:2], [1.0, 0.0])  # rows of another shape
    (loaded, (p_text, c_texts)), _ = _rows_through_halo(tmp_path, [row, other], halo_tok)
    assert loaded["prompt"] == row["prompt"] and loaded["completions"] == row["completions"]  # keys kept exactly
    for rollout, c_text in zip(rollouts, c_texts, strict=False):
        assert p_text + c_text == rollout
    assert p_text == adapter.render(prompt, TOOL_SPECS, add_generation_prompt=False)


# final answers as a server returns them after the forced final-phase prompt
FORCED = {
    "gpt-oss": [
        ("src/app.py:2-2", "stop"),
        ("src/app.py:1-2\nsrc/other.py:1-1<|return|>", "stop"),
        ("src/app.py:1-", "length"),
    ],
    "ministral": [
        ("src/app.py:2-2", "stop"),
        ("src/app.py:1-2\nsrc/other.py:1-1</s>", "stop"),
        ("src/app.py:1-", "length"),
    ],
    "qwen": [
        ("src/app.py:2-2", "stop"),
        ("src/app.py:1-2\nsrc/other.py:1-1<|im_end|>", "stop"),
        ("src/app.py:1-", "length"),
    ],
}


@pytest.mark.parametrize("family", ["gpt-oss", "ministral", "qwen"])
def test_forced_final_rows_render_as_the_rollout_in_halo(tmp_path, family, families):
    """The final phase forces the answer (gpt-oss: the final header is in the prompt; Ministral:
    no tools declared). The row of those finals is a plain row, and Halo renders it back to the
    exact text the model saw and wrote."""
    from scout.backends import TextChatClient

    adapter, halo_tok = families[family]
    client = TextChatClient(None, adapter)  # only its response() is used: no backend call
    prompt = prompt_for(family)
    tools = adapter.final_tools(TOOL_SPECS)
    sent = adapter.render_final(prompt, TOOL_SPECS)  # what the policy was given
    finals, rollouts = [], []
    for i, (text, finish) in enumerate(FORCED[family]):
        resp = client.response(
            prompt, tools, sent, {"text": text, "finish_reason": finish}, {}, prefix=adapter.final_prefix
        )
        finals.append({"message": resp["choices"][0]["message"], "raw": resp["raw"], "reward": [1.0, 0.5, 0.0][i]})
        closed = adapter.closed_text(adapter.final_prefix + text, finish == "stop")[len(adapter.final_prefix) :]
        rollouts.append(sent + closed)  # what the policy saw, then what it wrote
    assert [f["raw"]["canonical"] for f in finals] == [True, True, False]  # cut answers lack their stop token
    assert finals[0]["message"] == {"role": "assistant", "content": "src/app.py:2-2"}
    row, rep = row_from_group(adapter, {"task_id": "t1", "prompt": prompt, "finals": finals[:2]})
    assert rep["dropped"] == [] and row["canonical"] == [True, True]
    if family == "gpt-oss":
        assert json.loads(row["tools"]) == TOOL_SPECS and sent.endswith("<|channel|>final<|message|>")
    else:
        assert row["tools"] is None and "[AVAILABLE_TOOLS]" not in sent and "<tools>" not in sent
    other, _ = make_row(adapter, prompt, [[f["message"]] for f in finals[:2]], [1.0, 0.0])  # a row with tools
    (loaded, (p_text, c_texts)), (_, (p_other, _)) = _rows_through_halo(tmp_path, [row, other], halo_tok)
    assert loaded["tools"] == row["tools"]
    for rollout, c_text in zip(rollouts, c_texts, strict=False):
        assert p_text + c_text == rollout
    if family == "gpt-oss":  # Halo trains on the forced header as part of the completion, as on <|start|>assistant
        assert all(c.startswith("<|start|>assistant<|channel|>final<|message|>") for c in c_texts)
    elif family == "ministral":  # the row without tools renders without the tools block, the row with tools with it
        assert "[AVAILABLE_TOOLS]" not in p_text and "[AVAILABLE_TOOLS]" in p_other
    else:
        assert "<tools>" not in p_text and "<tools>" in p_other and "<function=read>" in p_text
        # the completion Halo trains on opens the assistant turn with the closed empty think block the prompt wrote
        assert all(c.startswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") for c in c_texts)


def test_mistral_completions_the_template_refuses_are_dropped(ministral):
    adapter, _ = ministral
    prompt = prompt_for("ministral")
    comps = [
        [{"role": "assistant", "content": ""}],
        [{"role": "assistant", "content": "src/app.py:1-1"}],
        [{"role": "user", "content": "x"}],
    ]
    row, rep = make_row(adapter, prompt, comps, [0.0, 1.0, 0.5])
    assert rep["dropped"] == [(0, "empty"), (2, "not_assistant")]
    assert row["rewards"] == [1.0] and len(row["completions"]) == 1
    with pytest.raises(ValueError):
        make_row(adapter, prompt, comps[:1], [float("nan")])
    assert make_row(adapter, prompt, comps[:1], [0.0])[0] is None


@pytest.mark.parametrize("check", [True, False])
def test_cut_completions_never_enter_a_row(check, families):
    """A completion the length limit cut has no end of turn; Halo would append an EOS where the text went on."""
    adapter, _ = families["qwen"]
    prompt = prompt_for("qwen")
    comps = [[{"role": "assistant", "content": "src/app.py:1-2"}]] * 3
    raws = [
        {"text": "src/app.py:1-2", "finish_reason": "stop"},
        {"text": "src/app.py:1-", "finish_reason": "length"},
        {"text": "src/app.py:1-", "finish_reason": None, "truncated": True},
    ]
    row, rep = make_row(adapter, prompt, comps, [1.0, 0.5, 0.0], raws=raws, check=check)
    assert rep["dropped"] == [(1, "truncated"), (2, "truncated")] and row["rewards"] == [1.0]


def test_noncanonical_completion_is_flagged(gptoss):
    adapter, _ = gptoss
    prompt = prompt_for("gpt-oss")
    text = '<|channel|>commentary to=functions.read <|constrain|>json<|message|>{"path": "src/app.py"}'
    msg = neutral_message(adapter.parse(text, True))
    row, _ = make_row(adapter, prompt, [[msg]], [0.0], raws=[{"text": text, "finish_reason": "stop"}])
    assert row["canonical"] == [False]  # the template writes the recipient before the channel


def test_rows_without_rendering(gptoss):
    adapter, _ = gptoss
    row, _ = make_row(
        adapter, prompt_for("gpt-oss"), [[{"role": "assistant", "content": "a.py:1"}]], [1.0], check=False
    )
    assert "canonical" not in row and json.loads(row["tools"]) == TOOL_SPECS
    assert row["completions"] == [[{"role": "assistant", "content": "a.py:1", "thinking": ""}]]


@pytest.mark.skipif(not os.environ.get("SCOUT_REAL_EPISODES"), reason="set SCOUT_REAL_EPISODES to an episodes file")
def test_real_episodes_render_identically_in_halo(tmp_path, gptoss):
    adapter, halo_tok = gptoss
    rows, rollouts, n_canonical = [], [], 0
    for line in open(os.environ["SCOUT_REAL_EPISODES"]):
        ep = json.loads(line)
        st = ep["state"]
        if not st["responses"] or "raw" not in st["responses"][-1]["response"]:
            continue
        row, rep = row_from_episode(adapter, st, ep["metrics"]["reward"])
        assert rep["dropped"] == []
        raw = st["responses"][-1]["response"]["raw"]
        n = st["responses"][-1]["n_sent"]
        rows.append(row)
        rollouts.append(
            (
                adapter.render(st["messages"][:n], TOOL_SPECS, True)
                + adapter.closed_text(raw["text"], raw["finish_reason"] == "stop"),
                adapter.render(st["messages"][: n + 1], TOOL_SPECS, False),
                row["canonical"][0],
            )
        )
    assert rows
    for (loaded, (p_text, (c_text,))), (rollout, ours, canonical) in zip(
        _rows_through_halo(tmp_path, rows, halo_tok), rollouts, strict=False
    ):
        assert p_text + c_text == ours  # Halo's render is the adapter's, always
        assert (p_text + c_text == rollout) == canonical
        n_canonical += canonical
    print(f"{len(rows)} real rows, {n_canonical} canonical")


@pytest.mark.skipif(not os.environ.get("SCOUT_REAL_GROUPS"), reason="set SCOUT_REAL_GROUPS to a gpt-oss groups file")
def test_real_forced_finals_render_identically_in_halo(tmp_path, gptoss):
    """Groups of scout.train.sample_finals with the forced final prompt: the row of the
    canonical finals, rendered by Halo, is the text the model was given plus what it wrote."""
    from scout.train.sample_finals import final_prompt

    adapter, halo_tok = gptoss
    rows, rollouts = [], []
    for line in open(os.environ["SCOUT_REAL_GROUPS"]):
        g = json.loads(line)
        finals = [f for f in g["finals"] if f["raw"].get("canonical")]
        if g.get("error_kind") or not finals:
            continue
        assert all(f["raw"]["prefix"] == adapter.final_prefix for f in finals)
        prompt = final_prompt(g["state"])
        sent = adapter.render_final(prompt, TOOL_SPECS)
        row, rep = row_from_group(adapter, {"task_id": g["task_id"], "prompt": prompt, "finals": finals})
        assert rep["dropped"] == [] and all(row["canonical"])
        rows.append(row)
        rollouts.append(
            [
                sent + adapter.closed_text(adapter.final_prefix + f["raw"]["text"], True)[len(adapter.final_prefix) :]
                for f in finals
            ]
        )
    assert rows
    for (_, (p_text, c_texts)), want in zip(_rows_through_halo(tmp_path, rows, halo_tok), rollouts, strict=False):
        assert [p_text + c for c in c_texts] == want
    print(f"{len(rows)} real groups, {sum(map(len, rollouts))} finals identical in Halo")


QWEN_EPISODES = os.environ.get(
    "SCOUT_QWEN_EPISODES", os.path.expanduser("~/.cache/halo-scout/checks/v5_qwen_qwen3_5-9b.episodes.jsonl")
)


@pytest.mark.skipif(not os.path.isfile(QWEN_EPISODES), reason="no stored qwen/qwen3.5-9b episodes")
def test_real_qwen_episodes_render_identically_in_halo(tmp_path, qwen):
    """Every model call of the stored OpenRouter episodes of qwen/qwen3.5-9b (native tool calling, so the
    sampled text itself is not stored): the row of that call, rendered by Halo, is the adapter's render
    of the same messages, and the turn rendered back parses to the message the provider returned."""
    from scout.chat.base import normalized_tool_calls

    adapter, halo_tok = qwen
    rows, ours, n_calls, n_multi, n_in_text = [], [], 0, 0, 0
    for line in open(QWEN_EPISODES):
        st = json.loads(line)["state"]
        tools = E.tool_specs_for(st["config"])
        for r in st["responses"]:
            n = r["n_sent"]
            prompt, msg = st["messages"][:n], st["messages"][n]
            call_tools = adapter.final_tools(tools) if r.get("tool_choice") == "none" else tools
            row, rep = make_row(adapter, prompt, [[msg]], [0.0], tools=call_tools)
            assert rep["dropped"] == []
            rows.append(row)
            full = adapter.render(prompt + [msg], call_tools, add_generation_prompt=False)
            gen_prompt = adapter.render(prompt, call_tools, add_generation_prompt=True)
            assert full.startswith(gen_prompt)
            ours.append(full)
            if "<tool_call>" in msg["content"]:  # a call the provider's parser left in the text: ours reads it
                n_in_text += 1
                continue
            # the turn as the template writes it reads back as the provider's message
            back = neutral_message(adapter.parse(full[len(gen_prompt) :].removesuffix("\n"), True))
            assert back["content"] == msg["content"].strip()
            want = [
                (c["function"]["name"], json.loads(c["function"]["arguments"])) for c in normalized_tool_calls(msg)
            ]
            assert [
                (c["function"]["name"], json.loads(c["function"]["arguments"])) for c in back.get("tool_calls", [])
            ] == want
            n_calls += len(want)
            n_multi += len(want) > 1
    for (_, (p_text, (c_text,))), full in zip(_rows_through_halo(tmp_path, rows, halo_tok), ours, strict=False):
        assert p_text + c_text == full
    assert len(rows) > 1000 and n_multi > 100
    print(
        f"{len(rows)} real qwen rows identical in Halo; {n_calls} tool calls read back, {n_multi} turns with "
        f"several; {n_in_text} replies with a call left in the text by the provider"
    )


# exploration turns as the server returns them for Qwen3.5, with the tools declared
QWEN_TURNS = [
    (
        '<tool_call>\n<function=grep>\n<parameter=patterns>\n["broken", "handler"]\n</parameter>\n<parameter=glob>\n'
        "src/**/*.py\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read>\n<parameter=ranges>\n"
        '[{"path": "src/app.py", "start": 1, "end": 40}, "src/main.py"]\n</parameter>\n</function>\n'
        "</tool_call>",
        "stop",
    ),
    (
        "Looking at the caller.\n\n<tool_call>\n<function=read>\n<parameter=path>\nsrc/main.py\n</parameter>\n"
        "<parameter=start>\n1\n</parameter>\n<parameter=end>\n20\n</parameter>\n</function>\n</tool_call><|im_end|>",
        "stop",
    ),
    ("<tool_call>\n<function=glob>\n<parameter=pattern>\nsrc/**\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("I have enough to answer.", "stop"),
]


def test_exploration_rows_render_as_the_rollout_in_halo(tmp_path, qwen):
    """Rows of scout.train.sample_explore: the conversation before a turn, and K sampled turns with
    their tool calls, the tools declared. Halo renders prompt + completion back to the very text the
    policy was given and wrote, for the first turn and a later one, and these rows load in one file
    with final-answer rows (tools null, no turn column)."""
    from scout.backends import TextChatClient
    from scout.train.rows import row_from_turn_group

    adapter, halo_tok = qwen
    client = TextChatClient(None, adapter)  # only its response() is used: no backend call
    full = prompt_for("qwen")[:-1]  # the exploration so far, without the final-answer prompt
    rows, rollouts = [], []
    for turn, prompt in ((1, full[:2]), (3, full)):
        sent = adapter.render(prompt, TOOL_SPECS, add_generation_prompt=True)
        branches, texts = [], []
        for i, (text, finish) in enumerate(QWEN_TURNS):
            resp = client.response(prompt, TOOL_SPECS, sent, {"text": text, "finish_reason": finish}, {})
            assert resp["raw"]["canonical"]
            branches.append({"message": resp["choices"][0]["message"], "raw": resp["raw"], "reward": i / 4})
            texts.append(sent + adapter.closed_text(text, finish == "stop"))
        row, rep = row_from_turn_group(
            adapter, {"task_id": "t1", "turn": turn, "prompt": prompt, "branches": branches}
        )
        assert rep["dropped"] == [] and row["canonical"] == [True] * 4 and row["turn"] == turn
        assert json.loads(row["tools"]) == TOOL_SPECS
        assert [len(c[0].get("tool_calls") or []) for c in row["completions"]] == [2, 1, 1, 0]
        rows.append(row)
        rollouts.append(texts)
    final, _ = row_from_group(
        adapter,
        {
            "task_id": "t1",
            "prompt": prompt_for("qwen"),
            "finals": [
                {"message": {"role": "assistant", "content": "src/app.py:2-2"}, "raw": None, "reward": 1.0},
                {"message": {"role": "assistant", "content": "src/main.py:1-3"}, "raw": None, "reward": 0.0},
            ],
        },
    )
    loaded = _rows_through_halo(tmp_path, rows + [final], halo_tok)
    for (got, (p_text, c_texts)), row, want in zip(loaded, rows, rollouts, strict=False):
        assert got["prompt"] == row["prompt"] and got["completions"] == row["completions"]
        assert [p_text + c for c in c_texts] == want
        assert all(c.startswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") for c in c_texts)
    got_final, (p_final, _) = loaded[2]
    assert got_final["tools"] is None and got_final["turn"] is None and "<tools>" not in p_final
