"""Write infra/modal/configs/v9-*.yaml from the v8 recipes and the v9 build reports.

  python scout/scripts/v9_configs.py ~/.cache/halo-scout/v9

Qwen: the v8 recipe on qwen9b_v9.rows.jsonl, one pass (no max_steps), so the step count follows the file.
Ministral: the v8 recipe on ministral_v9.rows.jsonl with max_steps scaled by completions, so it keeps v8's fraction
of a pass (600 of 1,192 steps); a checkpoint every quarter of it. Everything else is unchanged.
"""

import json
import re
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scout" / "__init__.py").is_file()) / "infra" / "modal" / "configs"
V8_MINISTRAL_STEPS, V8_MINISTRAL_COMPLETIONS = 600, 38147


def header(lines: list) -> str:
    return "".join(f"# {x}\n" for x in lines)


def body(text: str) -> str:
    """The v8 config without its first comment block (up to the 'Offline GRPO, ...' line, kept)."""
    i = text.index("# Offline GRPO,")
    return text[i:]


def main(argv=None) -> int:
    v9 = Path((argv or sys.argv[1:])[0])
    q = json.loads((v9 / "qwen9b_v9.report.json").read_text())
    m = json.loads((v9 / "ministral_v9.report.json").read_text())
    # Qwen
    src = (ROOT / "v8-qwen3.5-9b.yaml").read_text()
    n, steps = q["completions"]["file"], q["completions"]["file"] // 32
    head = header([
        "v9 qwen: the v8 qwen recipe unchanged (offline GRPO, prob_weighted, quantile_norm, kl_beta 0, LoRA r32 alpha 64,",
        "learning rate 2e-5, 32 completion rows per step, one pass, a checkpoint every 200 steps, eval off) on the v8 rows",
        f"byte for byte plus {q['new_groups_used']} new groups ({q['new_share_of_file'] * 100:.1f} % of the file) that teach resistance to notes of",
        "other goals (scout.train.v9_rows: turn groups with the touch rule, final groups; research/2026-12-10/v9-data.md).",
        f"One pass: {steps:,} steps on one GPU ({n:,} completions / 32).",
        "Rows: ~/.cache/halo-scout/v9/qwen9b_v9.rows.jsonl",
    ])
    out = head + body(src)
    out = out.replace("/mnt/halo/data/qwen9b_v8.rows.jsonl", "/mnt/halo/data/qwen9b_v9.rows.jsonl")
    out = out.replace("/mnt/halo/checkpoints/v8-qwen3.5-9b", "/mnt/halo/checkpoints/v9-qwen3.5-9b")
    out = out.replace("--config v8-qwen3.5-9b.yaml", "--config v9-qwen3.5-9b.yaml")
    assert "v8" not in re.sub(r"#.*", "", out), "a v8 value is left outside the comments"
    (ROOT / "v9-qwen3.5-9b.yaml").write_text(out)
    # Ministral
    src = (ROOT / "v8-ministral3-8b.yaml").read_text()
    n = m["completions"]["file"]
    one_pass = n // 32
    ms = round(V8_MINISTRAL_STEPS * n / V8_MINISTRAL_COMPLETIONS)
    save = max(1, round(ms / 4))
    head = header([
        "v9 ministral: the v8 ministral recipe unchanged (offline GRPO, prob_weighted, quantile_norm, kl_beta 0.02, LoRA r32",
        "alpha 64, learning rate 1e-5, 32 completion rows per step, eval off) on the v8 rows byte for byte plus",
        f"{m['new_groups_used']} new groups ({m['new_share_of_file'] * 100:.1f} % of the file; scout.train.v9_rows; research/2026-12-10/v9-data.md).",
        f"max_steps {ms}: v8's 600 of 1,192 steps scaled by completions ({n:,}; one pass would be {one_pass:,} steps),",
        f"a checkpoint every {save} steps (all kept).",
        "Rows: ~/.cache/halo-scout/v9/ministral_v9.rows.jsonl",
    ])
    out = head + body(src)
    out = out.replace("/mnt/halo/data/ministral_v8.rows.jsonl", "/mnt/halo/data/ministral_v9.rows.jsonl")
    out = out.replace("/mnt/halo/checkpoints/v8-ministral3-8b", "/mnt/halo/checkpoints/v9-ministral3-8b")
    out = out.replace("--config v8-ministral3-8b.yaml", "--config v9-ministral3-8b.yaml")
    out = re.sub(r"max_steps: 600 +# checkpoints at 150, 300, 450, 600", f"max_steps: {ms}", out)
    out = re.sub(r"save_steps: 150 ", f"save_steps: {save} ", out)
    assert f"max_steps: {ms}" in out and f"save_steps: {save}" in out
    assert "v8" not in re.sub(r"#.*", "", out), "a v8 value is left outside the comments"
    (ROOT / "v9-ministral3-8b.yaml").write_text(out)
    print(json.dumps({"qwen_steps_one_pass": steps, "ministral_max_steps": ms, "ministral_save_steps": save}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
