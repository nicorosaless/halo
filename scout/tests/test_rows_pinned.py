"""Final-answer rows stay as they were when exploration rows were added.

scout/tests/fixtures/final_rows_pinned.json holds, per family, a final-answer group as
scout.train.sample_finals writes it and the row and report scout.train.rows built from
it on 2026-12-07, before rows.py learned exploration groups. Needs the tokenizers
(Hugging Face, no token); skips without transformers or network.
"""

import json
from pathlib import Path

import pytest

from scout.chat import GptOssAdapter, QwenAdapter
from scout.train.rows import row_from_group

PINNED = json.loads((Path(__file__).parent / "fixtures" / "final_rows_pinned.json").read_text())


@pytest.mark.parametrize("family,cls", [("qwen", QwenAdapter), ("gpt-oss", GptOssAdapter)])
def test_final_rows_are_unchanged(family, cls):
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    try:
        adapter = cls(tokenizer=AutoTokenizer.from_pretrained(cls.default_model))
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {type(e).__name__}")
    pinned = PINNED[family]
    row, rep = row_from_group(adapter, pinned["group"])
    assert json.loads(json.dumps(row)) == pinned["row"]
    assert {"dropped": [list(d) for d in rep["dropped"]], "canonical": rep["canonical"]} == pinned["report"]
