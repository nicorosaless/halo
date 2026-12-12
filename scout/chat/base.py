"""Shared interface of the chat adapters: render a conversation as text, parse a generation back.

The harness keeps conversations in one neutral shape:

  system / user  {"role", "content"}
  assistant      {"role": "assistant", "content", "reasoning" (optional), "tool_calls" (optional)}
  tool           {"role": "tool", "tool_call_id", "content"}

with tool-call arguments as the JSON text the model wrote. Each adapter maps that
shape to the message dicts its chat template reads (`template_messages`), renders
them with the same `apply_chat_template` call Halo makes (`render`), and reads a
raw generation back into a neutral assistant message (`parse`, standard library
only). `render(prompt + [parse(generation)])` equals the rollout text
`render(prompt, add_generation_prompt=True) + generation` whenever the model wrote
its turn the way the template writes it (`canonical`).

Final answer: raw text has no `tool_choice`, so the final-phase prompt
(`render_final`) leaves the model only the answer to write. Each family sets how:
`final_prefix` is the start of the assistant turn written into the prompt (gpt-oss:
the final channel's header), and `final_has_tools` says whether the tools stay
declared (Ministral: no). A final-phase row is still a plain row: its tools are
`final_tools(tools)`, and the forced prefix is part of the completion text Halo
renders.
"""

from __future__ import annotations

import copy
import hashlib
import json


class ChatAdapter:
    """Base class; subclasses set `family`, `stop`, `default_model` and implement the hooks."""

    family = ""
    stop: tuple = ()
    default_model = ""
    version = 2  # bump when template_messages, parse or the final-phase prompt change what an episode sees
    final_prefix = ""  # start of the final answer's turn that the final-phase prompt already writes
    final_has_tools = True  # whether the final-phase prompt still declares the tools

    def __init__(self, tokenizer=None, model_id: str | None = None, template: str | None = None):
        self.model_id = model_id or self.default_model
        self._tokenizer = tokenizer
        self._template = template  # chat template text overriding the tokenizer's, or None

    # -- rendering -------------------------------------------------------
    @property
    def tokenizer(self):
        """The model's tokenizer (loaded on first use), its chat template set as Halo sets it."""
        if self._tokenizer is None:
            from transformers import AutoTokenizer  # only rendering needs transformers

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self._template is not None and self._tokenizer.chat_template != self._template:
            self._tokenizer.chat_template = self._template  # what Halo's force_chat_template does
        return self._tokenizer

    @property
    def chat_template(self) -> str:
        t = self.tokenizer.chat_template
        return t if isinstance(t, str) else str(t)

    def template_kwargs(self) -> dict:
        """Extra template variables; Halo passes only tools and reasoning_effort."""
        return {}

    def template_messages(self, messages: list) -> list:
        """Neutral messages as the chat template reads them (a deep copy)."""
        raise NotImplementedError

    def template_input(self, shaped: list) -> list:
        """What Halo hands the template for messages in the template's shape: they as they are,
        unless the family's template takes a tool call's arguments as a mapping (Halo's
        resolve_template_conversation parses the JSON text then)."""
        return shaped

    def render(self, messages: list, tools=None, add_generation_prompt: bool = True) -> str:
        """The chat template's text, through the call Halo's render_chat_template makes."""
        kw = self.template_kwargs()
        if tools is not None:
            kw["tools"] = copy.deepcopy(tools)
        return self.tokenizer.apply_chat_template(
            self.template_input(self.template_messages(messages)),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **kw,
        )

    def final_tools(self, tools):
        """The tools the final-phase prompt (and a final-phase training row) declares."""
        return tools if self.final_has_tools else None

    def render_final(self, messages: list, tools=None) -> str:
        """Generation prompt of the final answer: the conversation rendered with
        `final_tools(tools)`, then `final_prefix`, so the model can only write the answer.
        A generation after it is parsed as `final_prefix + generation`."""
        return self.render(messages, self.final_tools(tools), add_generation_prompt=True) + self.final_prefix

    # -- parsing -----------------------------------------------------------
    def parse(self, text: str, finished: bool | None = None) -> dict:
        """Neutral assistant message from a raw generation (never raises).

        `finished` says how the generation ended: True for a stop token or stop
        string (possibly stripped from `text`), False for the length limit, None
        when unknown (then a missing terminator means truncated). Besides
        role/content/reasoning/tool_calls the result has `issues` (codes of what
        was malformed) and `truncated`.
        """
        raise NotImplementedError

    def closed_text(self, text: str, finished: bool | None) -> str:
        """The generation with the terminator the backend may have stripped put back."""
        raise NotImplementedError

    # -- identity ----------------------------------------------------------
    def fingerprint(self) -> dict:
        """What decides the text the model sees, for run signatures."""
        return {
            "family": self.family,
            "model_id": self.model_id,
            "version": self.version,
            "stop": list(self.stop),
            "template_sha256": hashlib.sha256(self.chat_template.encode()).hexdigest()[:16],
            "template_kwargs": self.template_kwargs(),
            "final_prefix": self.final_prefix,
            "final_has_tools": self.final_has_tools,
        }


def neutral_message(parsed: dict) -> dict:
    """The neutral assistant message stored in a conversation, without parse diagnostics."""
    out = {"role": "assistant", "content": parsed.get("content") or ""}
    if parsed.get("reasoning"):
        out["reasoning"] = parsed["reasoning"]
    if parsed.get("tool_calls"):
        out["tool_calls"] = copy.deepcopy(parsed["tool_calls"])
    return out


def tool_call(i: int, name: str, arguments: str) -> dict:
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": arguments}}


def text_of(content) -> str:
    """Message content as text: a string, or the text parts of a content list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def normalized_tool_calls(m: dict) -> list:
    """A message's tool calls as {id, type, function: {name, arguments as JSON text}}."""
    tcs = m.get("tool_calls")
    if not tcs:
        return []
    tcs = tcs if isinstance(tcs, list) else [tcs]
    out = []
    for tc in tcs:
        tc = tc if isinstance(tc, dict) else {}
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            try:
                args = json.dumps(args if args is not None else {}, ensure_ascii=False)
            except (TypeError, ValueError):
                args = "{}"
        out.append(
            {
                "id": tc.get("id") if isinstance(tc.get("id"), str) else "call_0",
                "type": "function",
                "function": {"name": fn.get("name") if isinstance(fn.get("name"), str) else "", "arguments": args},
            }
        )
    return out
