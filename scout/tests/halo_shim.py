"""Load Halo's own rendering code on CPU, from a Halo checkout, for the row tests.

`import halo` runs halo/__init__.py, which imports torch, sets up logging and binds
GPU kernel dispatch. The renderer itself (halo.data.chat_render,
halo.data.conversation, halo.data.pipeline.prompt_completion) needs only
transformers and datasets, plus `halo.runtime.ranks.is_global_main_process`, which
imports torch.distributed. So the `halo` package is registered with its real path
but without running its __init__, and `halo.runtime.ranks` is replaced by a stub
whose only function says "rank 0". Every other module is Halo's file as it is.

The checkout is $HALO_SRC; without it, the Halo checkout this file sits in (the fork the project is
staged into), if any.
"""

from __future__ import annotations

import os
import sys
import types
from functools import partial
from pathlib import Path


def _is_halo(path: Path) -> bool:
    return (path / "halo" / "data" / "chat_render.py").is_file()


def halo_src() -> Path | None:
    if "HALO_SRC" in os.environ:
        path = Path(os.environ["HALO_SRC"])
        return path if _is_halo(path) else None
    return next((p for p in Path(__file__).resolve().parents if _is_halo(p)), None)


def load():
    """(chat_render, conversation, prompt_completion) modules of the Halo checkout."""
    src = halo_src()
    if src is None:
        raise FileNotFoundError("no Halo checkout; set HALO_SRC")
    if "halo" not in sys.modules:
        pkg = types.ModuleType("halo")
        pkg.__path__ = [str(src / "halo")]
        sys.modules["halo"] = pkg
        runtime = types.ModuleType("halo.runtime")
        runtime.__path__ = [str(src / "halo" / "runtime")]
        sys.modules["halo.runtime"] = runtime
        ranks = types.ModuleType("halo.runtime.ranks")
        ranks.is_global_main_process = lambda: True
        sys.modules["halo.runtime.ranks"] = ranks
    import halo.data.chat_render as chat_render
    import halo.data.conversation as conversation
    import halo.data.pipeline.prompt_completion as prompt_completion

    return chat_render, conversation, prompt_completion


def render_offline_row(row: dict, tokenizer, tools_field: str | None = "tools", reasoning_effort_field=None):
    """What scripts/training/grpo/offline.py's render_offline_grpo_row does to a row:
    (prompt text, [completion text]). Same calls, same arguments; that script itself
    imports the trainer (torch), so its body is repeated here."""
    chat_render, conversation, prompt_completion = load()
    conversation.reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    template_kwargs = conversation.chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    return prompt_completion.render_prompt_completions(
        partial(chat_render.render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", c) for c in row["completions"]],
    )
