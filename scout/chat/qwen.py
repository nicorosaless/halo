"""Qwen3.5 adapter (Qwen3 XML tool-call format, <think> blocks).

Rendering uses the tokenizer's own chat template, as Halo does when a recipe sets no
chat_template. For Qwen/Qwen3.5-9B it is, byte for byte, the body of Halo's
jinja-templates/qwen3/qwen3.5-native.jinja (the Qwen3.5-35B-A3B hub template); it
writes no date. How it writes the neutral messages:

  system      "<|im_start|>system\\n" + the tools block (when tools are declared) + content
  user        "<|im_start|>user\\ncontent<|im_end|>\\n"
  assistant   "<|im_start|>assistant\\n" + "<think>\\nreasoning\\n</think>\\n\\n" (only for turns
              after the last user query; an empty block when the turn carries no reasoning)
              + content + one "<tool_call>\\n<function=name>\\n<parameter=p>\\nvalue\\n</parameter>\\n
              </function>\\n</tool_call>" per call (joined by "\\n", after "\\n\\n" when there is
              content) + "<|im_end|>\\n"
  tool        consecutive results in one user turn, each "\\n<tool_response>\\ncontent\\n</tool_response>"

Contents, reasoning and tool results are written stripped of surrounding whitespace.
A parameter value is written as text when it is a string or a number, as JSON when it
is a list or an object. The template iterates a call's arguments, so it takes them as a
mapping: rows keep the JSON text the scout stores, and Halo parses it before rendering
(halo/data/conversation.py parse_tool_call_arguments; json.loads, empty text as no
arguments, anything but an object refused). `template_input` does the same.

Thinking. The generation prompt ends with "<think>\\n" when thinking is on and with the
closed empty block "<think>\\n\\n</think>\\n\\n" when it is off (`enable_thinking=False`).
Off is the default: in the measured OpenRouter episodes of qwen/qwen3.5-9b, 1,952 of
1,999 replies (all of the main provider's) came without reasoning. With thinking on, a
turn's reasoning is kept in the conversation (`reasoning_content`): the template writes
a <think> block for every turn after the last user query anyway, and an empty one there
is not what the model wrote (Halo's qwen3.5-reasoning-effort.jinja notes that a history
of empty blocks leads the model to end its turn inside its reasoning). Turns before the
last user query lose their reasoning in the template itself: in the final phase, after
the "final answer" user message, the whole exploration is written without it. Halo's
offline GRPO renders a row's messages as stored and passes the template only tools and
reasoning_effort, never enable_thinking; that switch only touches the generation
prompt, which a training row never renders.

A generation continues the generation prompt and ends with <|im_end|>.

Final answer: like Ministral, the final-phase prompt is rendered without the tools
block, so no tool is offered; the calls and results already in the conversation are
written as usual. A final-phase training row has no tools either.
"""

from __future__ import annotations

import json
import re

from scout.chat.base import ChatAdapter, normalized_tool_calls, text_of, tool_call

IM_START, IM_END, EOT = "<|im_start|>", "<|im_end|>", "<|endoftext|>"
THINK, END_THINK = "<think>", "</think>"
TOOL_CALL, END_TOOL_CALL = "<tool_call>", "</tool_call>"
FUNCTION, END_FUNCTION = "<function=", "</function>"
PARAMETER, END_PARAMETER = "<parameter=", "</parameter>"
_NAME_RX = re.compile(r"[A-Za-z0-9_.\-]{1,64}")
_INT_RX = re.compile(r"-?\d{1,18}")


class QwenAdapter(ChatAdapter):
    family = "qwen"
    stop = (IM_END,)
    default_model = "Qwen/Qwen3.5-9B"
    final_has_tools = False

    def __init__(self, tokenizer=None, model_id: str | None = None, thinking: bool = False):
        super().__init__(tokenizer, model_id)
        self.thinking = bool(thinking)

    def template_kwargs(self) -> dict:
        return {"enable_thinking": self.thinking}

    def template_messages(self, messages: list) -> list:
        out = []
        for m in messages:
            role = m.get("role")
            if role == "assistant":
                tcs = normalized_tool_calls(m)
                msg = {"role": "assistant", "content": text_of(m.get("content"))}
                reasoning = m.get("reasoning")
                if isinstance(reasoning, str) and reasoning.strip():
                    msg["reasoning_content"] = reasoning
                if tcs:
                    msg["tool_calls"] = tcs
                out.append(msg)
            elif role == "tool":
                out.append(
                    {"role": "tool", "tool_call_id": m.get("tool_call_id") or "", "content": text_of(m.get("content"))}
                )
            else:
                out.append({"role": role, "content": text_of(m.get("content"))})
        return out

    def template_input(self, shaped: list) -> list:
        return parse_arguments(shaped)

    def parse(self, text: str, finished: bool | None = None) -> dict:
        return parse_qwen(text, finished, thinking=self.thinking)

    def closed_text(self, text: str, finished: bool | None) -> str:
        """The generation as the template writes the turn: <|im_end|> put back when the
        backend stripped it, and the newline the template writes after it."""
        if finished and IM_END not in text:
            text += IM_END
        return text + "\n" if text.endswith(IM_END) else text


def parse_arguments(shaped: list) -> list:
    """Messages with every tool call's JSON-text arguments parsed into a mapping, as Halo's
    parse_tool_call_arguments does: empty text is no arguments, other text must be a JSON object."""
    out = []
    for m in shaped:
        if not m.get("tool_calls"):
            out.append(m)
            continue
        calls = []
        for tc in m["tool_calls"]:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                value = json.loads(args) if args.strip() else {}
                if not isinstance(value, dict):
                    raise ValueError(f"tool call {fn.get('name')!r}: arguments are not a JSON object")
                tc = {**tc, "function": {**fn, "arguments": value}}
            calls.append(tc)
        out.append({**m, "tool_calls": calls})
    return out


def _param_types(tools) -> dict:
    """{tool name: {parameter: JSON schema type}} of tool declarations."""
    out = {}
    for t in tools or ():
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        out[fn["name"]] = {k: v.get("type") for k, v in props.items() if isinstance(v, dict)}
    return out


_DEFAULT_TYPES: dict = {}


def _default_types() -> dict:
    if not _DEFAULT_TYPES:
        from scout.tools import TOOL_SPECS  # standard library only

        _DEFAULT_TYPES.update(_param_types(TOOL_SPECS))
    return _DEFAULT_TYPES


def _convert(value: str, kind) -> tuple:
    """(value, issue or None): a parameter's text as the type its declaration gives, the way the
    template wrote it (strings and numbers as text, lists and objects as JSON)."""
    if kind == "string":
        return value, None
    if kind == "integer":
        v = value.strip()
        return (int(v), None) if _INT_RX.fullmatch(v) else (value, "bad_argument")
    if kind == "number":
        try:
            num = json.loads(value)
        except (ValueError, RecursionError):
            num = None
        return (num, None) if isinstance(num, (int, float)) and not isinstance(num, bool) else (value, "bad_argument")
    if kind == "boolean":
        v = value.strip().lower()
        return (v == "true", None) if v in ("true", "false") else (value, "bad_argument")
    if kind in ("array", "object") or (kind is None and value.lstrip()[:1] in ("[", "{")):
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            return value, "bad_json"
        if kind == "array" and not isinstance(parsed, list) or kind == "object" and not isinstance(parsed, dict):
            return value, "bad_argument"
        return parsed, None
    return value, None


def _parse_function(block: str, types: dict, truncated: bool) -> tuple:
    """(name, arguments dict, issues) of the inside of one <tool_call> block."""
    issues = []
    body = block.strip()
    if body.startswith("{"):  # the Qwen3 (hermes) form: {"name": ..., "arguments": {...}}
        try:
            item = json.loads(body)
            name, args = item["name"], item.get("arguments", {})
            if not isinstance(name, str) or not isinstance(args, dict):
                raise TypeError
            return name, args, ["json_tool_call"]
        except (ValueError, TypeError, KeyError, RecursionError):
            return "", {}, ["bad_tool_call"]
    start = block.find(FUNCTION)
    if start == -1:
        return "", {}, ["bad_tool_call"]
    if block[:start].strip():
        issues.append("text_in_call")
    gt = block.find(">", start)
    if gt == -1 or "\n" in block[start + len(FUNCTION) : gt]:
        return "", {}, issues + ([] if truncated else ["bad_tool_call"])
    name = block[start + len(FUNCTION) : gt]
    if not _NAME_RX.fullmatch(name):
        issues.append("bad_tool_name")
    kinds = types.get(name) or {}
    end_fn = block.find(END_FUNCTION, gt)
    inner = block[gt + 1 : end_fn if end_fn != -1 else len(block)]
    if end_fn == -1:
        if not truncated:
            issues.append("unclosed_function")
    elif block[end_fn + len(END_FUNCTION) :].strip():
        issues.append("text_in_call")
    args, pos = {}, 0
    while True:
        p = inner.find(PARAMETER, pos)
        if p == -1:
            if inner[pos:].strip():
                issues.append("text_in_call")
            break
        if inner[pos:p].strip():
            issues.append("text_in_call")
        pgt = inner.find(">", p)
        if pgt == -1 or "\n" in inner[p + len(PARAMETER) : pgt]:
            if not truncated:
                issues.append("bad_parameter")
            break
        pname = inner[p + len(PARAMETER) : pgt]
        vstart = pgt + 1 + (inner.startswith("\n", pgt + 1))
        close = inner.find(END_PARAMETER, vstart)
        nxt = inner.find(PARAMETER, vstart)
        if close == -1 or (nxt != -1 and nxt < close):
            vend = nxt if nxt != -1 else len(inner)
            if nxt != -1 or not truncated:
                issues.append("unclosed_parameter")
            pos = vend
        else:
            vend = close
            pos = close + len(END_PARAMETER)
        raw = inner[vstart:vend]
        if close != -1 and vend == close and raw.endswith("\n"):
            raw = raw[:-1]
        value, issue = _convert(raw, kinds.get(pname))
        if issue:
            issues.append(issue)
        if pname in args:
            issues.append("duplicate_parameter")
        else:
            args[pname] = value
    return name, args, issues


def parse_qwen(text, finished: bool | None = None, thinking: bool = False, tools=None) -> dict:
    """Neutral assistant message from a Qwen3.5 generation. Never raises.

    `thinking` says whether the generation prompt left the <think> block open. `tools`
    gives the parameter types (default: the scout's tools); a parameter is read as the
    type its declaration names. Arguments always come out as the JSON text of an object.

    Issue codes: empty, trailing_text, unclosed_think, unexpected_think, unclosed_call,
    unclosed_tool_call, unclosed_function, text_in_call, text_between_calls, bad_tool_call,
    bad_tool_name, bad_parameter, unclosed_parameter, duplicate_parameter, bad_argument,
    bad_json, json_tool_call.
    """
    text = text if isinstance(text, str) else ""
    issues, truncated = [], False
    end = text.find(IM_END)
    if end != -1:
        if text[end + len(IM_END) :].replace(EOT, "").strip():
            issues.append("trailing_text")
        text = text[:end]
    elif finished is not True:
        truncated = True
    reasoning = ""
    if thinking:
        body, sep, rest = text.partition(END_THINK)
        if sep:
            reasoning, text = body, rest
        else:
            reasoning, text = text, ""
            if not truncated:
                issues.append("unclosed_think")
    elif END_THINK in text:  # the prompt closed the block; the model opened another
        issues.append("unexpected_think")
        body, _, text = text.partition(END_THINK)
        reasoning = body.split(THINK, 1)[-1]
    try:
        types = _param_types(tools) if tools is not None else _default_types()
    except Exception:
        types = {}
    first = text.find(TOOL_CALL)
    content = text if first == -1 else text[:first]
    calls, pos = [], first
    while pos != -1:
        start = pos + len(TOOL_CALL)
        close = text.find(END_TOOL_CALL, start)
        nxt = text.find(TOOL_CALL, start)
        if close == -1 or (nxt != -1 and nxt < close):  # never closed before the next call or the end
            block_end = nxt if nxt != -1 else len(text)
            if nxt == -1 and truncated:
                issues.append("unclosed_call")
            else:
                issues.append("unclosed_tool_call")
            after = block_end
        else:
            block_end, after = close, close + len(END_TOOL_CALL)
        cut = truncated and close == -1 and nxt == -1
        name, args, call_issues = _parse_function(text[start:block_end], types, cut)
        issues.extend(call_issues)
        calls.append(tool_call(len(calls), name, json.dumps(args, ensure_ascii=False)))
        pos = text.find(TOOL_CALL, after)
        gap = text[after : pos if pos != -1 else len(text)]
        if gap.replace(EOT, "").strip():
            issues.append("text_between_calls" if pos != -1 else "trailing_text")
    content, reasoning = content.strip(), reasoning.strip()
    if not content and not calls and not reasoning:
        issues.append("empty")
    return {
        "role": "assistant",
        "content": content,
        "reasoning": reasoning,
        "tool_calls": calls,
        "issues": issues,
        "truncated": truncated,
    }
