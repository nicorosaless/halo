"""Chat adapters: render a conversation with the chat template Halo trains with, and parse
a raw generation back into a message. One adapter per model family, same interface
(scout.chat.base.ChatAdapter)."""

from __future__ import annotations

from scout.chat.base import ChatAdapter, neutral_message
from scout.chat.harmony import GptOssAdapter, parse_harmony
from scout.chat.mistral import MinistralAdapter, parse_mistral
from scout.chat.qwen import QwenAdapter, parse_qwen

ADAPTERS = {"gpt-oss": GptOssAdapter, "ministral": MinistralAdapter, "qwen": QwenAdapter}


def family_of(model_id: str) -> str:
    """Adapter family for a model id ("unsloth/gpt-oss-20b-BF16" -> "gpt-oss", "Qwen/Qwen3.5-9B" -> "qwen")."""
    low = (model_id or "").lower()
    if "gpt-oss" in low:
        return "gpt-oss"
    if "ministral" in low or "mistral" in low:
        return "ministral"
    if "qwen" in low:
        return "qwen"
    raise ValueError(f"no chat adapter for {model_id!r}; known families: {', '.join(ADAPTERS)}")


def get_adapter(
    family: str | None = None, model_id: str | None = None, tokenizer=None, thinking: bool | None = None, **kw
) -> ChatAdapter:
    """The adapter of `family` (or of the family `model_id` belongs to). `thinking` (Qwen only)
    opens the <think> block in the generation prompt; None keeps the family's default."""
    family = family or family_of(model_id)
    if family not in ADAPTERS:
        raise ValueError(f"unknown chat adapter family {family!r}; known: {', '.join(ADAPTERS)}")
    if thinking is not None:
        if family != "qwen":
            raise ValueError(f"thinking is a switch of the qwen adapter, not of {family!r}")
        kw["thinking"] = thinking
    return ADAPTERS[family](tokenizer=tokenizer, model_id=model_id, **kw)


__all__ = [
    "ADAPTERS",
    "ChatAdapter",
    "GptOssAdapter",
    "MinistralAdapter",
    "QwenAdapter",
    "family_of",
    "get_adapter",
    "neutral_message",
    "parse_harmony",
    "parse_mistral",
    "parse_qwen",
]
