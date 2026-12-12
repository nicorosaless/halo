"""Ministral 3 adapter (Mistral v13 tool-call format).

Rendering uses the tokenizer's own chat template, as Halo does for this family.
The template writes a turn as "[INST]user[/INST]", an assistant turn as
"content[TOOL_CALLS]name[ARGS]{json}...</s>" (several calls in a row), a tool
result as "[TOOL_RESULTS]output[/TOOL_RESULTS]", and merges consecutive
assistant or user messages. It refuses an empty assistant turn, so one with no
content and no tool calls is left out of the render. The default system prompt
(which states the day's date) is used only when the conversation has none; the
scout always sends its own.

A generation is the assistant turn itself, ended by </s>.

Final answer: the final-phase prompt is rendered without the tools block
([AVAILABLE_TOOLS]), so no tool is offered; the calls and results already in the
conversation are written as usual. A final-phase training row has no tools either.
"""

from __future__ import annotations

import json
import re

from scout.chat.base import ChatAdapter, normalized_tool_calls, text_of, tool_call

TOOL_CALLS, ARGS, EOS = "[TOOL_CALLS]", "[ARGS]", "</s>"
THINK, END_THINK = "[THINK]", "[/THINK]"
_NAME_RX = re.compile(r"[A-Za-z0-9_.\-]{1,64}")


class MinistralAdapter(ChatAdapter):
    family = "ministral"
    stop = (EOS,)
    default_model = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    final_has_tools = False

    def template_messages(self, messages: list) -> list:
        out = []
        for m in messages:
            role = m.get("role")
            if role == "assistant":
                content, tcs = text_of(m.get("content")), normalized_tool_calls(m)
                if not content and not tcs:
                    continue  # the template raises on an empty assistant turn
                out.append({"role": "assistant", "content": content, **({"tool_calls": tcs} if tcs else {})})
            elif role == "tool":
                out.append(
                    {"role": "tool", "tool_call_id": m.get("tool_call_id") or "", "content": text_of(m.get("content"))}
                )
            else:
                out.append({"role": role, "content": text_of(m.get("content"))})
        return out

    def parse(self, text: str, finished: bool | None = None) -> dict:
        return parse_mistral(text, finished)

    def closed_text(self, text: str, finished: bool | None) -> str:
        return text + EOS if finished and EOS not in text else text


def _split_args(seg: str) -> tuple:
    """(argument text, issue or None): the JSON value at the start of `seg`, keeping surrounding
    whitespace when nothing else follows it, so the template writes the text back unchanged."""
    lead = len(seg) - len(seg.lstrip())
    try:
        _, end = json.JSONDecoder().raw_decode(seg, lead)
    except (ValueError, RecursionError):
        return seg, "bad_json"
    if seg[end:].strip():
        return seg[:end], "trailing_text"
    return seg, None


def parse_mistral(text, finished: bool | None = None) -> dict:
    """Neutral assistant message from a Ministral generation. Never raises.

    Issue codes: empty, trailing_text, bad_json, bad_tool_name, bad_tool_call,
    unclosed_think, unclosed_call.
    """
    text = text if isinstance(text, str) else ""
    issues, truncated = [], False
    eos = text.find(EOS)
    if eos != -1:
        if text[eos + len(EOS) :].strip():
            issues.append("trailing_text")
        text = text[:eos]
    elif finished is not True:
        truncated = True
    reasoning = ""
    if text.startswith(THINK):
        body, sep, rest = text[len(THINK) :].partition(END_THINK)
        reasoning, text = body, rest
        if not sep:
            issues.append("unclosed_think")
    parts = text.split(TOOL_CALLS)
    content, calls = parts[0], []
    for k, seg in enumerate(parts[1:]):
        if ARGS in seg:
            name, args = seg.split(ARGS, 1)
            name = name.strip()
            if not _NAME_RX.fullmatch(name):
                issues.append("bad_tool_name")
            args, issue = _split_args(args)
            if issue:
                issues.append(issue)
            calls.append(tool_call(k, name, args))
            continue
        try:  # the older format: [TOOL_CALLS][{"name": ..., "arguments": {...}}]
            items = json.loads(seg)
            items = items if isinstance(items, list) else [items]
            for it in items:
                calls.append(tool_call(len(calls), str(it["name"]), json.dumps(it.get("arguments", {}))))
            issues.append("old_tool_call_format")
        except (ValueError, TypeError, KeyError, RecursionError):
            issues.append("bad_tool_call")
            calls.append(tool_call(k, "", seg))
    if truncated and calls:
        issues.append("unclosed_call")
    if not content.strip() and not calls and not reasoning:
        issues.append("empty")
    return {
        "role": "assistant",
        "content": content,
        "reasoning": reasoning,
        "tool_calls": calls,
        "issues": issues,
        "truncated": truncated,
    }
