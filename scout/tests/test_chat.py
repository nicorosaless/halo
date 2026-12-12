"""Chat adapters: rendering with the real tokenizers' templates, parsing generations back.

The rendering tests download the three tokenizers from Hugging Face (no token needed)
and skip when transformers is not installed or the download fails.
"""

import json
import random
import subprocess
import sys

import pytest

from scout.chat import GptOssAdapter, MinistralAdapter, QwenAdapter, family_of, get_adapter, neutral_message
from scout.chat.harmony import parse_harmony, template_text
from scout.chat.mistral import parse_mistral
from scout.chat.qwen import parse_qwen
from scout.tools import TOOL_SPECS


def _tokenizer(model_id):
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_id)
    except Exception as e:  # offline
        pytest.skip(f"tokenizer {model_id} unavailable: {type(e).__name__}")


@pytest.fixture(scope="module")
def gptoss():
    return GptOssAdapter(tokenizer=_tokenizer(GptOssAdapter.default_model))


@pytest.fixture(scope="module")
def ministral():
    return MinistralAdapter(tokenizer=_tokenizer(MinistralAdapter.default_model))


@pytest.fixture(scope="module")
def qwen_tok():
    return _tokenizer(QwenAdapter.default_model)


@pytest.fixture(scope="module")
def qwen(qwen_tok):
    return QwenAdapter(tokenizer=qwen_tok)


@pytest.fixture(scope="module")
def qwen_thinking(qwen_tok):
    return QwenAdapter(tokenizer=qwen_tok, thinking=True)


@pytest.fixture
def adapters(gptoss, ministral, qwen, qwen_thinking):
    return {"gpt-oss": gptoss, "ministral": ministral, "qwen": qwen, "qwen-thinking": qwen_thinking}


def call(i, name, args):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


SYSTEM = {"role": "system", "content": "You are a code scout."}
USER = {"role": "user", "content": 'Issue:\nThe handler returns `broken` when "x" is set.\n'}


def harmony_conversation():
    return [
        SYSTEM,
        USER,
        {
            "role": "assistant",
            "content": "",
            "reasoning": "Search for the handler first.",
            "tool_calls": [call(0, "grep", {"patterns": ["def handler", "broken"], "glob": "src/**/*.py"})],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": '=== grep "x" ===\nsrc/app.py:2:     return "broken"'},
        {
            "role": "assistant",
            "content": "",
            "reasoning": "Read it.",
            "tool_calls": [call(0, "read", {"ranges": [{"path": "src/app.py", "start": 1, "end": 9}]})],
        },
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "content": "1: def handler():\n2:     return broken\n[lines 1-2 of 2]",
        },
        {"role": "user", "content": "Give your final answer now."},
        {"role": "assistant", "content": "src/app.py:1-2", "reasoning": "It is line 2."},
    ]


def mistral_conversation():
    return [
        SYSTEM,
        USER,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                call(0, "grep", {"patterns": ["def handler", "broken"]}),
                call(1, "glob", {"pattern": "src/**"}),
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "src/app.py:2:     return broken"},
        {"role": "tool", "tool_call_id": "call_1", "content": "src/app.py"},
        {
            "role": "assistant",
            "content": "Reading the file.",
            "tool_calls": [call(0, "read", {"path": "src/app.py", "start": 1, "end": 9})],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "1: def handler():\n2:     return broken"},
        {"role": "user", "content": "Give your final answer now."},
        {"role": "assistant", "content": "src/app.py:1-2"},
    ]


def qwen_conversation(thinking=False):
    """Several calls in one turn, a turn with content before its calls, a turn with only calls."""

    def r(text):
        return {"reasoning": text} if thinking else {}

    return [
        SYSTEM,
        USER,
        {
            "role": "assistant",
            "content": "",
            **r("Search for the handler."),
            "tool_calls": [
                call(0, "grep", {"patterns": ["def handler", "broken"], "glob": "src/**/*.py"}),
                call(1, "glob", {"pattern": "src/**"}),
                call(2, "read", {"ranges": [{"path": "src/app.py", "start": 1, "end": 9}]}),
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": '=== grep "x" ===\nsrc/app.py:2:     return "broken"'},
        {"role": "tool", "tool_call_id": "call_1", "content": "src/app.py"},
        {"role": "tool", "tool_call_id": "call_2", "content": "1: def handler():\n2:     return broken"},
        {
            "role": "assistant",
            "content": "Reading the caller too.",
            **r("The caller may matter."),
            "tool_calls": [call(0, "read", {"path": "src/main.py", "start": 10, "end": 40})],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "10: handler()"},
        {"role": "user", "content": "Give your final answer now."},
        {"role": "assistant", "content": "src/app.py:1-2\nsrc/main.py:10-10", **r("It is line 2.")},
    ]


CONVERSATIONS = {
    "gpt-oss": harmony_conversation,
    "ministral": mistral_conversation,
    "qwen": qwen_conversation,
    "qwen-thinking": lambda: qwen_conversation(thinking=True),
}


def _strip_ids(m):
    m = dict(m)
    if m.get("tool_calls"):
        m["tool_calls"] = [dict(tc, id="call_0") for tc in m["tool_calls"]]
    return m


def _generation(adapter, prompt, msg):
    """The text the model writes for `msg` after `prompt`, as the template writes it."""
    gen_prompt = adapter.render(prompt, TOOL_SPECS, add_generation_prompt=True)
    full = adapter.render(prompt + [msg], TOOL_SPECS, add_generation_prompt=False)
    assert full.startswith(gen_prompt)
    return full[len(gen_prompt) :], full


@pytest.mark.parametrize("fam", sorted(CONVERSATIONS))
def test_render_then_parse_gives_back_every_assistant_message(fam, adapters):
    adapter, conv = adapters[fam], CONVERSATIONS[fam]()
    turns = [i for i, m in enumerate(conv) if m["role"] == "assistant"]
    assert len(turns) == 3
    for i in turns:
        prompt, msg = conv[:i], conv[i]
        raw, full = _generation(adapter, prompt, msg)
        if raw.endswith("<|im_end|>\n"):  # Qwen's template writes a newline after the turn; the model does not
            raw = raw[:-1]
        term = next(t for t in adapter.stop if raw.endswith(t))
        stripped = raw[: -len(term)]  # what a server returns when it strips the stop token
        for text, finished in ((raw, None), (raw, True), (stripped, True)):
            parsed = adapter.parse(text, finished)
            assert parsed["issues"] == [] and not parsed["truncated"], (text, parsed)
            back = neutral_message(parsed)
            want = {k: v for k, v in msg.items() if k != "reasoning" or v}
            assert _strip_ids(back) == _strip_ids(want)
            # the parsed message renders to the very text the rollout produced
            assert adapter.render(prompt + [back], TOOL_SPECS, add_generation_prompt=False) == full
            gen_prompt = adapter.render(prompt, TOOL_SPECS, add_generation_prompt=True)
            assert gen_prompt + adapter.closed_text(text, finished) == full


def test_gptoss_reads_the_header_order_the_model_writes(gptoss):
    raw = (
        "<|channel|>analysis<|message|>We need to search.<|end|><|start|>assistant<|channel|>commentary "
        'to=functions.grep <|constrain|>json<|message|>{"pattern":"parse_answer"}'
    )
    p = gptoss.parse(raw, True)
    assert p["issues"] == [] and p["reasoning"] == "We need to search."
    assert p["tool_calls"][0]["function"] == {"name": "grep", "arguments": '{"pattern":"parse_answer"}'}
    # the template writes the recipient before the channel: the rendered turn differs from the sampled one
    assert gptoss.closed_text(raw, True).endswith("<|call|>")


MALFORMED_HARMONY = {
    "broken_json": (
        "<|channel|>analysis<|message|>x<|end|><|start|>assistant to=functions.grep<|channel|>commentary "
        'json<|message|>{"pattern": "a<|call|>',
        True,
        [],
        False,
    ),
    "unknown_channel": (
        "<|channel|>thoughts<|message|>hmm<|end|><|start|>assistant<|channel|>final<|message|>a.py:1<|return|>",
        True,
        ["unknown_channel"],
        False,
    ),
    "unclosed_call": (
        "<|channel|>analysis<|message|>x<|end|><|start|>assistant to=functions.read<|channel|>"
        'commentary json<|message|>{"path": "a',
        False,
        ["unclosed_call"],
        True,
    ),
    "text_after_call": (
        ' to=functions.glob<|channel|>commentary json<|message|>{"pattern": "*"}<|call|>and then I will read it',
        True,
        ["trailing_text"],
        False,
    ),
    "text_after_end": (
        "<|channel|>analysis<|message|>x<|end|>stray words",
        True,
        ["text_outside_message", "no_answer"],
        False,
    ),
    "fake_tool_turn": (
        "<|channel|>analysis<|message|>x<|end|><|start|>functions.grep to=assistant<|channel|>"
        'commentary<|message|>"made up"<|end|>',
        True,
        ["bad_role", "no_answer"],
        False,
    ),
    "cut_in_header": ("<|channel|>analysis<|message|>x<|end|><|start|>assistant<|chan", False, [], True),
    "no_channel": ("<|message|>a.py:1-2<|return|>", True, ["missing_channel"], False),
    "two_finals": (
        "<|channel|>final<|message|>a<|end|><|start|>assistant<|channel|>final<|message|>b<|return|>",
        True,
        ["multiple_final"],
        False,
    ),
    "empty": ("", True, ["empty"], False),
    "missing_end": (
        "<|channel|>analysis<|message|>x<|start|>assistant<|channel|>final<|message|>a<|return|>",
        True,
        ["missing_end"],
        False,
    ),
}


@pytest.mark.parametrize("case", sorted(MALFORMED_HARMONY))
def test_malformed_harmony_never_raises(case):
    text, finished, issues, truncated = MALFORMED_HARMONY[case]
    p = parse_harmony(text, finished)
    assert p["issues"] == issues and p["truncated"] == truncated, p
    if case == "broken_json":  # kept as written: the episode answers the model with "not valid JSON"
        assert p["tool_calls"][0]["function"]["arguments"] == '{"pattern": "a'


MALFORMED_MISTRAL = {
    "broken_json": ('[TOOL_CALLS]grep[ARGS]{"pattern": "a</s>', True, ["bad_json"], False),
    "unclosed_call": ('[TOOL_CALLS]read[ARGS]{"path": "a', False, ["bad_json", "unclosed_call"], True),
    "text_after_call": ('[TOOL_CALLS]glob[ARGS]{"pattern": "*"} then I read</s>', True, ["trailing_text"], False),
    "text_after_eos": ("a.py:1-2</s>more", True, ["trailing_text"], False),
    "bad_name": ("[TOOL_CALLS]gr ep!![ARGS]{}</s>", True, ["bad_tool_name"], False),
    "no_args_marker": ("[TOOL_CALLS]grep</s>", True, ["bad_tool_call"], False),
    "old_format": (
        '[TOOL_CALLS][{"name": "grep", "arguments": {"pattern": "x"}}]</s>',
        True,
        ["old_tool_call_format"],
        False,
    ),
    "empty": ("</s>", True, ["empty"], False),
    "cut": ("src/a.py:1-", False, [], True),
    "unclosed_think": ("[THINK]hmm", False, ["unclosed_think"], True),
}


@pytest.mark.parametrize("case", sorted(MALFORMED_MISTRAL))
def test_malformed_mistral_never_raises(case):
    text, finished, issues, truncated = MALFORMED_MISTRAL[case]
    p = parse_mistral(text, finished)
    assert p["issues"] == issues and p["truncated"] == truncated, p


def test_trailing_text_after_mistral_call_is_dropped_but_json_kept():
    p = parse_mistral('[TOOL_CALLS]glob[ARGS] {"pattern": "*"}  then</s>', True)
    assert p["tool_calls"][0]["function"]["arguments"] == ' {"pattern": "*"}'
    p = parse_mistral('[TOOL_CALLS]glob[ARGS]{"pattern": "*"}\n</s>', True)
    assert p["issues"] == [] and p["tool_calls"][0]["function"]["arguments"] == '{"pattern": "*"}\n'


@pytest.mark.parametrize(
    "parse", [parse_harmony, parse_mistral, parse_qwen, lambda t, f=None: parse_qwen(t, f, thinking=True)]
)
def test_parse_fuzz_never_raises(parse):
    pieces = [
        "<|start|>",
        "<|end|>",
        "<|message|>",
        "<|channel|>",
        "<|constrain|>",
        "<|call|>",
        "<|return|>",
        "assistant",
        " to=functions.grep",
        " to=",
        "analysis",
        "final",
        "commentary",
        " json",
        "[TOOL_CALLS]",
        "[ARGS]",
        "</s>",
        "[THINK]",
        "[/THINK]",
        "{",
        "}",
        '"',
        "[" * 50,
        "\ud800",
        "\x00",
        "a.py:1-2",
        "\n",
        " ",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<function=",
        "<function=read>",
        "</function>",
        "<parameter=",
        "<parameter=start>",
        "<parameter=patterns>",
        "</parameter>",
        ">",
        "12",
        '["a"]',
        "-",
    ]
    rng = random.Random(7)
    for _ in range(3000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 25)))
        for finished in (None, True, False):
            p = parse(text, finished)
            assert set(p) == {"role", "content", "reasoning", "tool_calls", "issues", "truncated"}
            assert isinstance(p["content"], str) and isinstance(p["tool_calls"], list)
            for tc in p["tool_calls"]:
                if parse not in (parse_harmony, parse_mistral):  # qwen arguments are always an object
                    assert isinstance(json.loads(tc["function"]["arguments"]), dict)
    assert parse(None)["issues"]
    assert parse("[" * 100_000 + "</s>", True) is not None


def test_stop_strings_per_family():
    assert GptOssAdapter.stop == ("<|call|>", "<|return|>")
    assert MinistralAdapter.stop == ("</s>",)
    assert QwenAdapter.stop == ("<|im_end|>",)
    assert family_of("openai/gpt-oss-20b") == "gpt-oss" and family_of("mistralai/ministral-8b-2512") == "ministral"
    assert family_of("Qwen/Qwen3.5-9B") == "qwen" == family_of("qwen/qwen3.5-9b")
    with pytest.raises(ValueError):
        family_of("google/gemma-4-26b")
    with pytest.raises(ValueError):
        get_adapter("ministral", thinking=True)


def test_parsing_needs_only_the_standard_library():
    code = (
        "import sys; import scout.chat as c; c.parse_harmony('<|channel|>final<|message|>x'); "
        "c.parse_mistral('x'); c.parse_qwen('<tool_call>\\n<function=read>\\n<parameter=start>\\n1\\n</parameter>'); "
        "assert not {'transformers', 'jinja2', 'torch'} & set(sys.modules), sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_scout_template_is_halos_except_date_and_empty_analysis(gptoss):
    import datetime

    tok = gptoss.tokenizer
    today = datetime.date.today().strftime("%Y-%m-%d")

    def both(messages):
        conv = gptoss.template_messages(messages)
        ours = gptoss.render(messages, TOOL_SPECS, add_generation_prompt=False)
        assert ours == tok.apply_chat_template(conv, tools=TOOL_SPECS, tokenize=False)
        halo = tok.apply_chat_template(conv, chat_template=template_text("halo"), tools=TOOL_SPECS, tokenize=False)
        assert "Current date: 2026-12-06\n" in ours and f"Current date: {today}\n" in halo
        return ours.replace("Current date: 2026-12-06\n", f"Current date: {today}\n", 1), halo

    ours, halo = both(harmony_conversation())
    assert ours == halo  # with reasoning in the last turn the two agree everywhere but the date
    conv = harmony_conversation()
    conv[-1] = {"role": "assistant", "content": "src/app.py:1-2"}  # answered with no analysis
    ours, halo = both(conv)
    tail = "<|start|>assistant<|channel|>final<|message|>src/app.py:1-2<|return|>"
    assert ours.endswith("<|start|>user<|message|>Give your final answer now.<|end|>" + tail)
    assert halo == ours[: -len(tail)] + "<|start|>assistant<|channel|>analysis<|message|><|end|>" + tail
    # a final answer with no analysis round-trips
    raw, full = _generation(gptoss, conv[:-1], conv[-1])
    assert raw == "<|channel|>final<|message|>src/app.py:1-2<|return|>"
    assert neutral_message(gptoss.parse(raw)) == conv[-1]


def test_ministral_render_does_not_depend_on_the_day(ministral):
    import datetime

    a = ministral.render(mistral_conversation(), TOOL_SPECS, False)
    assert "[SYSTEM_PROMPT]You are a code scout.[/SYSTEM_PROMPT]" in a
    assert datetime.date.today().strftime("%Y-%m-%d") not in a and "Le Chat" not in a


def test_ministral_leaves_out_empty_assistant_turns(ministral):
    conv = [SYSTEM, USER, {"role": "assistant", "content": ""}, {"role": "user", "content": "Use the tools."}]
    text = ministral.render(conv, TOOL_SPECS, True)
    assert text.endswith("[INST]" + USER["content"] + "\n\nUse the tools.[/INST]")


def test_fingerprint_names_template_and_stops(gptoss):
    fp = gptoss.fingerprint()
    assert fp["family"] == "gpt-oss" and fp["stop"] == ["<|call|>", "<|return|>"] and len(fp["template_sha256"]) == 16
    assert (
        get_adapter("gpt-oss", template="halo", tokenizer=gptoss.tokenizer).fingerprint()["template_sha256"]
        != fp["template_sha256"]
    )


@pytest.mark.parametrize("fam", sorted(CONVERSATIONS))
def test_final_prompt_leaves_only_the_answer_to_write(fam, adapters):
    adapter, conv = adapters[fam], CONVERSATIONS[fam]()
    prompt, answer = conv[:-1], {"role": "assistant", "content": "src/app.py:1-2"}
    if fam == "qwen-thinking":
        answer["reasoning"] = "Line 2 returns it."
    final = adapter.render_final(prompt, TOOL_SPECS)
    full = adapter.render(prompt + [answer], adapter.final_tools(TOOL_SPECS), add_generation_prompt=False)
    if fam == "gpt-oss":  # the final channel's header is written; the tools stay declared
        assert final == adapter.render(prompt, TOOL_SPECS, add_generation_prompt=True) + "<|channel|>final<|message|>"
        assert final.endswith("<|start|>assistant<|channel|>final<|message|>") and "namespace functions" in final
    elif fam == "ministral":  # no tools block; the calls and results already made are still written
        assert adapter.final_tools(TOOL_SPECS) is None
        assert final == adapter.render(prompt, None, add_generation_prompt=True)
        assert "[AVAILABLE_TOOLS]" not in final and "[TOOL_CALLS]grep[ARGS]" in final
        assert "[AVAILABLE_TOOLS]" in adapter.render(prompt, TOOL_SPECS, add_generation_prompt=True)
    else:  # Qwen: the same, without the "# Tools" system block
        assert adapter.final_tools(TOOL_SPECS) is None and adapter.final_prefix == ""
        assert final == adapter.render(prompt, None, add_generation_prompt=True)
        assert "<tools>" not in final and "<function=grep>" in final and "<tool_response>" in final
        assert final.startswith("<|im_start|>system\nYou are a code scout.<|im_end|>\n")
        assert "<tools>" in adapter.render(prompt, TOOL_SPECS, add_generation_prompt=True)
        assert final.endswith(
            "<|im_start|>assistant\n" + ("<think>\n" if adapter.thinking else "<think>\n\n</think>\n\n")
        )
    # what the model writes after the forced prompt, read with the prefix, renders back to the rollout text
    gen = full[len(final) :]
    parsed = adapter.parse(adapter.final_prefix + gen, True)
    assert parsed["issues"] == [] and neutral_message(parsed) == answer
    if fam == "qwen-thinking":
        assert gen == "Line 2 returns it.\n</think>\n\nsrc/app.py:1-2<|im_end|>\n"
    elif fam == "qwen":
        assert gen == "src/app.py:1-2<|im_end|>\n" == adapter.closed_text("src/app.py:1-2", True)
    else:
        assert gen == "src/app.py:1-2" + adapter.stop[-1]


def test_fingerprint_names_the_final_phase(gptoss, ministral):
    assert gptoss.fingerprint()["final_prefix"] == "<|channel|>final<|message|>"
    assert ministral.fingerprint()["final_has_tools"] is False and ministral.fingerprint()["final_prefix"] == ""


# --- Qwen3.5 ---------------------------------------------------------------------------------------------------


def _qcall(name, *params, close=True):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params)
    return (
        f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"
        if close
        else f"<tool_call>\n<function={name}>\n{body}"
    )


MALFORMED_QWEN = {  # text, finished, issues, truncated
    "broken_json": (_qcall("grep", ("patterns", '["a", "b"')) + "<|im_end|>", True, ["bad_json"], False),
    "bad_int": (_qcall("read", ("path", "a.py"), ("start", "ten")) + "<|im_end|>", True, ["bad_argument"], False),
    "scalar_for_an_array": (_qcall("read", ("ranges", "a.py")) + "<|im_end|>", True, ["bad_json"], False),
    "cut_mid_call": (_qcall("read", ("path", "src/a"), close=False)[:-14], False, ["unclosed_call"], True),
    "cut_mid_value": ("<tool_call>\n<function=read>\n<parameter=path>\nsrc/a", False, ["unclosed_call"], True),
    "unclosed_tool_call": (
        "<tool_call>\n<function=glob>\n<parameter=pattern>\n*\n</parameter>\n</function>\n<|im_end|>",
        True,
        ["unclosed_tool_call"],
        False,
    ),
    "text_after_call": (
        _qcall("glob", ("pattern", "*")) + "\nthen I read it<|im_end|>",
        True,
        ["trailing_text"],
        False,
    ),
    "text_between_calls": (
        _qcall("glob", ("pattern", "*")) + " and " + _qcall("glob", ("pattern", "b")) + "<|im_end|>",
        True,
        ["text_between_calls"],
        False,
    ),
    "text_after_eos": ("a.py:1-2<|im_end|>more", True, ["trailing_text"], False),
    "eot_after_eos": ("a.py:1-2<|im_end|><|endoftext|>", True, [], False),
    "bad_name": (_qcall("gr ep!!", ("pattern", "x")) + "<|im_end|>", True, ["bad_tool_name"], False),
    "no_function": ("<tool_call>\ngrep x\n</tool_call><|im_end|>", True, ["bad_tool_call"], False),
    "hermes_json": (
        '<tool_call>\n{"name": "grep", "arguments": {"pattern": "x"}}\n</tool_call><|im_end|>',
        True,
        ["json_tool_call"],
        False,
    ),
    "duplicate_parameter": (
        _qcall("glob", ("pattern", "a"), ("pattern", "b")) + "<|im_end|>",
        True,
        ["duplicate_parameter"],
        False,
    ),
    "unclosed_parameter": (
        "<tool_call>\n<function=read>\n<parameter=path>\na.py\n<parameter=start>\n3\n"
        "</parameter>\n</function>\n</tool_call><|im_end|>",
        True,
        ["unclosed_parameter"],
        False,
    ),
    "think_with_thinking_off": ("<think>\nhmm\n</think>\n\na.py:1-2<|im_end|>", True, ["unexpected_think"], False),
    "empty": ("<|im_end|>", True, ["empty"], False),
    "cut": ("src/a.py:1-", False, [], True),
}


@pytest.mark.parametrize("case", sorted(MALFORMED_QWEN))
def test_malformed_qwen_never_raises(case):
    text, finished, issues, truncated = MALFORMED_QWEN[case]
    p = parse_qwen(text, finished)
    assert p["issues"] == issues and p["truncated"] == truncated, p
    for tc in p["tool_calls"]:  # whatever was written, the arguments are an object the template can render
        assert isinstance(json.loads(tc["function"]["arguments"]), dict)
    if case == "broken_json":  # kept as written: the episode answers the model with a type error
        assert json.loads(p["tool_calls"][0]["function"]["arguments"]) == {"patterns": '["a", "b"'}
    if case == "scalar_for_an_array":  # kept as text: the tool says what it expected
        assert json.loads(p["tool_calls"][0]["function"]["arguments"]) == {"ranges": "a.py"}
    if case == "hermes_json":
        assert p["tool_calls"][0]["function"] == {"name": "grep", "arguments": '{"pattern": "x"}'}
    if case == "duplicate_parameter":
        assert json.loads(p["tool_calls"][0]["function"]["arguments"]) == {"pattern": "a"}


def test_qwen_thinking_parse():
    p = parse_qwen("Look at line 2.\n</think>\n\nsrc/app.py:2-2<|im_end|>", True, thinking=True)
    assert p["issues"] == [] and p["reasoning"] == "Look at line 2." and p["content"] == "src/app.py:2-2"
    p = parse_qwen("Still thinking about it", None, thinking=True)
    assert p["truncated"] and p["issues"] == [] and p["content"] == "" and p["reasoning"] == "Still thinking about it"
    p = parse_qwen("Thinking, then the turn ends<|im_end|>", True, thinking=True)
    assert p["issues"] == ["unclosed_think"] and p["content"] == ""
    # a call written inside the reasoning is not a call
    p = parse_qwen(_qcall("glob", ("pattern", "*")) + "</think>\n\nsrc/a.py:1-2<|im_end|>", True, thinking=True)
    assert p["tool_calls"] == [] and p["content"] == "src/a.py:1-2"


def test_qwen_reads_every_call_of_a_turn_with_its_types():
    text = (
        "Two searches and a read.\n\n"
        + _qcall("grep", ("patterns", '["def handler", "broken"]'), ("glob", "src/**/*.py"))
        + "\n"
        + _qcall("glob", ("pattern", "src/**"))
        + "\n"
        + _qcall("read", ("path", "src/app.py"), ("start", "1"), ("end", "40"))
        + "\n"
        + _qcall("read", ("ranges", '[{"path": "a.py", "start": 1, "end": 9}, {"path": "b.py"}]'))
        + "<|im_end|>"
    )
    p = parse_qwen(text, True)
    assert p["issues"] == [] and p["content"] == "Two searches and a read."
    got = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in p["tool_calls"]]
    assert got == [
        ("grep", {"patterns": ["def handler", "broken"], "glob": "src/**/*.py"}),
        ("glob", {"pattern": "src/**"}),
        ("read", {"path": "src/app.py", "start": 1, "end": 40}),
        ("read", {"ranges": [{"path": "a.py", "start": 1, "end": 9}, {"path": "b.py"}]}),
    ]
    assert [c["id"] for c in p["tool_calls"]] == ["call_0", "call_1", "call_2", "call_3"]
    # a string parameter stays a string even when it looks like a number or holds newlines
    p = parse_qwen(_qcall("grep", ("pattern", "404"), ("glob", "a\nb")) + "<|im_end|>", True)
    assert json.loads(p["tool_calls"][0]["function"]["arguments"]) == {"pattern": "404", "glob": "a\nb"}


def test_qwen_template_is_the_hub_one_and_halos_native(qwen):
    """The adapter renders with the tokenizer's template, which is the body of Halo's
    jinja-templates/qwen3/qwen3.5-native.jinja (its leading Jinja comment renders nothing)."""
    import halo_shim

    src = halo_shim.halo_src()
    if src is None:
        pytest.skip("no Halo checkout (HALO_SRC)")
    native = (src / "jinja-templates/qwen3/qwen3.5-native.jinja").read_text()
    body = native[native.index("{%- set image_count") :]
    assert qwen.chat_template == body
    tok = qwen.tokenizer
    for conv in (qwen_conversation(), qwen_conversation(thinking=True)):
        shaped = qwen.template_input(qwen.template_messages(conv))
        for tools in (TOOL_SPECS, None):
            ours = qwen.render(conv, tools, add_generation_prompt=False)
            kw = {} if tools is None else {"tools": TOOL_SPECS}
            assert ours == tok.apply_chat_template(shaped, chat_template=native, tokenize=False, **kw)
    assert "2026" not in qwen.render(qwen_conversation(), TOOL_SPECS, False)  # no date anywhere


def test_qwen_history_keeps_reasoning_only_where_the_template_writes_it(qwen_thinking, qwen):
    conv = qwen_conversation(thinking=True)
    explore = qwen_thinking.render(conv[:7], TOOL_SPECS, add_generation_prompt=True)
    # during the exploration (after the issue, the last user query) each turn carries its own reasoning
    assert "<think>\nSearch for the handler.\n</think>\n\n<tool_call>" in explore
    assert explore.endswith("<|im_start|>assistant\n<think>\n")
    final = qwen_thinking.render_final(conv[:-1], TOOL_SPECS)
    # after the final-answer request the template drops every earlier block
    assert "<think>" not in final[: -len("<think>\n")] and "Search for the handler." not in final
    # thinking off: the generation prompt closes an empty block, and the history carries none
    off = qwen.render(qwen_conversation()[:7], TOOL_SPECS, add_generation_prompt=True)
    assert off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>" in off


def test_qwen_arguments_go_to_the_template_as_a_mapping(qwen):
    shaped = qwen.template_messages(qwen_conversation())
    assert isinstance(shaped[2]["tool_calls"][0]["function"]["arguments"], str)  # rows keep the JSON text
    mapped = qwen.template_input(shaped)
    assert mapped[2]["tool_calls"][0]["function"]["arguments"] == {
        "patterns": ["def handler", "broken"],
        "glob": "src/**/*.py",
    }
    bad = [
        dict(shaped[2], tool_calls=[{"id": "c", "type": "function", "function": {"name": "grep", "arguments": "[1]"}}])
    ]
    with pytest.raises(ValueError):  # Halo refuses arguments that are not an object
        qwen.template_input(bad)
    empty = [
        dict(shaped[2], tool_calls=[{"id": "c", "type": "function", "function": {"name": "glob", "arguments": ""}}])
    ]
    assert qwen.template_input(empty)[0]["tool_calls"][0]["function"]["arguments"] == {}


def test_qwen_compact_json_is_read_but_not_canonical(qwen):
    prompt = qwen_conversation()[:2]
    raw = _qcall("grep", ("patterns", '["a","b"]')) + "<|im_end|>"
    p = qwen.parse(raw, True)
    assert p["issues"] == [] and json.loads(p["tool_calls"][0]["function"]["arguments"]) == {"patterns": ["a", "b"]}
    full = qwen.render(prompt + [neutral_message(p)], TOOL_SPECS, add_generation_prompt=False)
    gen_prompt = qwen.render(prompt, TOOL_SPECS, add_generation_prompt=True)
    assert full != gen_prompt + qwen.closed_text(raw, True)  # the template writes ["a", "b"]
    assert '["a", "b"]' in full


def test_qwen_fingerprint_names_thinking(qwen, qwen_thinking):
    assert qwen.fingerprint()["template_kwargs"] == {"enable_thinking": False}
    assert qwen_thinking.fingerprint()["template_kwargs"] == {"enable_thinking": True}
    assert qwen.fingerprint()["final_has_tools"] is False and qwen.fingerprint()["stop"] == ["<|im_end|>"]
    assert get_adapter(model_id="Qwen/Qwen3.5-9B", tokenizer=qwen.tokenizer, thinking=True).thinking
