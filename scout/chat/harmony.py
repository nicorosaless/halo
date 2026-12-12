"""gpt-oss (OpenAI harmony format) adapter.

Rendering uses Halo's pinned harmony template (templates/gpt-oss-harmony.jinja) or,
by default, the scout copy of it (templates/gpt-oss-harmony-scout.jinja), with a fixed
date so a row renders alike on any day, and no empty analysis message before a final
answer the model gave without one. How that template writes the neutral messages:

  assistant with tool calls  {"content": reasoning, "tool_calls": [first call]}: the
                             reasoning is the analysis message before the call
  assistant without calls    {"content": answer, "thinking": reasoning}: a final-channel
                             message; the analysis is written only for the last turn
                             of a training row (and, in the scout copy, only when not empty)
  tool                       its content as a JSON string, addressed from the last call

The template writes one tool call per assistant turn, and generation stops at
<|call|>, so gpt-oss makes at most one call per turn.

Final answer: the final-phase prompt ends with the final channel's header,
"<|start|>assistant<|channel|>final<|message|>", so the model can only write the
answer (what Halo's rollout_reasoning_end_token forces at a reasoning cap). The
tools stay declared, so the prompt is the exploration's prefix. The answer it writes
has no reasoning, and the template writes such a last turn as exactly that header,
the answer and <|return|>: the row of a forced answer is an ordinary row.

A generation continues the prompt's "<|start|>assistant": a sequence of messages
"[header]<|message|>body<|end|>" joined by "<|start|>", the last one ending in
<|call|> (a tool call) or <|return|> (the answer). The header carries the channel
(analysis, commentary, final), the recipient ("to=functions.grep", before or after
the channel) and a content type ("json", "<|constrain|>json").
"""

from __future__ import annotations

from pathlib import Path

from scout.chat.base import ChatAdapter, normalized_tool_calls, text_of, tool_call

START, END, MESSAGE, CHANNEL, CONSTRAIN = "<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|constrain|>"
CALL, RETURN, EOT = "<|call|>", "<|return|>", "<|endoftext|>"
CHANNELS = ("analysis", "commentary", "final")
TEMPLATES = {"scout": "gpt-oss-harmony-scout.jinja", "halo": "gpt-oss-harmony.jinja"}
TEMPLATE_DIR = Path(__file__).with_name("templates")


def template_text(name: str = "scout") -> str:
    return (TEMPLATE_DIR / TEMPLATES[name]).read_text(encoding="utf-8")


class GptOssAdapter(ChatAdapter):
    family = "gpt-oss"
    stop = (CALL, RETURN)
    default_model = "unsloth/gpt-oss-20b-BF16"
    final_prefix = CHANNEL + "final" + MESSAGE

    def __init__(
        self, tokenizer=None, model_id: str | None = None, template: str = "scout", reasoning_effort: str | None = None
    ):
        super().__init__(tokenizer, model_id, template_text(template))
        self.template_name = template
        self.reasoning_effort = reasoning_effort

    def template_kwargs(self) -> dict:
        return {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}

    def template_messages(self, messages: list) -> list:
        out = []
        for m in messages:
            role = m.get("role")
            if role == "assistant":
                tcs = normalized_tool_calls(m)
                reasoning = m.get("reasoning") if isinstance(m.get("reasoning"), str) else ""
                if tcs:
                    out.append(
                        {"role": "assistant", "content": reasoning or text_of(m.get("content")), "tool_calls": tcs[:1]}
                    )
                else:
                    out.append({"role": "assistant", "content": text_of(m.get("content")), "thinking": reasoning})
            elif role == "tool":
                out.append(
                    {"role": "tool", "tool_call_id": m.get("tool_call_id") or "", "content": text_of(m.get("content"))}
                )
            else:
                out.append({"role": role, "content": text_of(m.get("content"))})
        return out

    def parse(self, text: str, finished: bool | None = None) -> dict:
        return parse_harmony(text, finished)

    def closed_text(self, text: str, finished: bool | None) -> str:
        if not finished or text.endswith((CALL, RETURN)):
            return text
        return text + (CALL if parse_harmony(text, True)["tool_calls"] else RETURN)


def _header(header: str, first: bool) -> tuple:
    """(role, channel, recipient) of a message header; role is None when the header names none."""
    role_part, _, ch_part = header.partition(CHANNEL)
    has_channel = CHANNEL in header
    role, recipient = ("assistant" if first else None), None
    for tok in role_part.replace(CONSTRAIN, " ").split():
        if tok.startswith("to="):
            recipient = tok[3:]
        elif role is None:
            role = tok
    channel = None
    if has_channel:
        toks = ch_part.replace(CONSTRAIN, " ").split()
        channel = toks[0] if toks and not toks[0].startswith("to=") else ""
        for tok in toks:
            if tok.startswith("to="):
                recipient = tok[3:]
    return role, channel, recipient


def parse_harmony(text, finished: bool | None = None) -> dict:
    """Neutral assistant message from a gpt-oss generation (see the module docstring). Never raises.

    Issue codes: empty, bad_header, bad_role, missing_channel, unknown_channel,
    missing_end, text_outside_message, trailing_text, multiple_final, no_answer,
    unclosed_call.
    """
    text = text if isinstance(text, str) else ""
    issues, reasoning, final, calls = [], [], [], []
    truncated = False
    pos, n, first = 0, len(text), True
    if not text.strip():
        return _result("", "", [], ["empty"], finished is not True)
    while first or pos < n:
        if not first:
            if not text.startswith(START, pos):
                if text[pos:].replace(EOT, "").strip():
                    issues.append("text_outside_message")
                break
            pos += len(START)
        m = text.find(MESSAGE, pos)
        if m == -1:  # the header never reaches <|message|>
            if finished is not True:
                truncated = True
            else:
                issues.append("bad_header")
            break
        header = text[pos:m]
        if START in header or any(t in header for t in (END, CALL, RETURN)):
            issues.append("bad_header")
            break
        role, channel, recipient = _header(header, first)
        first = False
        body_at = m + len(MESSAGE)
        ends = [(i, t) for t in (END, CALL, RETURN, START) if (i := text.find(t, body_at)) != -1]
        i, term = min(ends) if ends else (n, None)
        body = text[body_at:i]
        if role != "assistant":  # the model writing a tool's or the user's turn: nothing of it is the model's
            issues.append("bad_role")
            break
        if term is None:
            if finished is not True:
                truncated = True
                if recipient:
                    issues.append("unclosed_call")
            pos = n
        elif term == START:
            issues.append("missing_end")
            pos = i
        else:
            pos = i + len(term)
        if recipient:
            name = recipient[len("functions.") :] if recipient.startswith("functions.") else recipient
            calls.append(tool_call(0, name, body))
            break  # harmony stops at the call
        if channel is None:
            issues.append("missing_channel")
            final.append(body)
        elif channel == "final":
            final.append(body)
        else:
            if channel not in CHANNELS:
                issues.append("unknown_channel")
            reasoning.append(body)
        if term == RETURN:
            break
    if pos < n and (calls or text[:pos].endswith(RETURN)) and text[pos:].replace(EOT, "").strip():
        issues.append("trailing_text")
    if len(final) > 1:
        issues.append("multiple_final")
    if not final and not calls and not truncated:
        issues.append("no_answer")
    return _result("\n".join(final), "\n\n".join(reasoning), calls, issues, truncated)


def _result(content, reasoning, calls, issues, truncated) -> dict:
    out = {
        "role": "assistant",
        "content": content,
        "reasoning": reasoning,
        "tool_calls": calls,
        "issues": issues,
        "truncated": bool(truncated),
    }
    return out
