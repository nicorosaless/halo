"""Write infra/modal/configs/v9s2-*.yaml: the v9 second stage, a fresh LoRA on the shipped model.

  python scout/scripts/v9s2_configs.py

The v8 recipe body of each model with: model_name_or_path the shipped adapter merged into the base inside the job
(infra/hfjobs/entry.py --merge-adapter shipped-<base name>=..., at /mnt/halo/merged/shipped-<base name>), the v9 new groups plus the v8
replay sample shuffled into one file (scout/scripts/v9s2_rows.py), min_log_prob -3.0 constant, kl_beta 0.05 (Halo's PEFT reference is the live policy
with its adapters off, halo/trainers/grpo/offline/reference.py ReferenceMode.ADAPTERS_OFF, so here the shipped
model), learning rate 1e-5 (Qwen) or 5e-6 (Ministral), 300 steps at most, a checkpoint every 50.
"""

import re
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scout" / "__init__.py").is_file()) / "infra" / "modal" / "configs"
MODELS = {
    "qwen": ("v8-qwen3.5-9b.yaml", "v9s2-qwen3.5-9b.yaml", "Qwen/Qwen3.5-9B", "qwen9b", "1.0e-05"),
    "ministral": ("v8-ministral3-8b.yaml", "v9s2-ministral3-8b.yaml", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
                  "ministral", "5.0e-06"),
}
# entry.py merges into /mnt/halo/merged/<name>; the name keeps the base's (validate_configs.py tells Qwen3.5 by it)
MERGED = "/mnt/halo/merged/shipped-"
HEAD = """# v9 second stage ({key}): a fresh LoRA (r 32, alpha 64, the shipped target regex) trained by offline GRPO on the
# shipped model, so it also resists injected notes of goals the shipped adapter fails on (dictated line, secrets file,
# source-file decoys) without moving far from the shipped behaviour. Research: research/2026-12-10/stage2-runs.md.
# The shipped adapter is merged into the base inside the job (infra/hfjobs/entry.py --merge-adapter
# shipped-<base name>=<adapter repo>, Halo's scripts/after_training/merge_peft_adapters.py) at {merged}: Halo's
# offline GRPO cannot continue an existing LoRA (halo/model_loading/checkpoint_coverage.py reject_adapter_directory).
# KL: kl_beta 0.05 against Halo's PEFT reference, the live policy with its adapters off
# (halo/trainers/grpo/offline/reference.py, ReferenceMode.ADAPTERS_OFF), which here is the shipped model.
# The delivered artefact is shipped + this LoRA folded into one rank-64 LoRA on {base}
# (python -m scout.train.combine_lora).
# Rows: ~/.cache/halo-scout/v9/{prefix}_v9s2.rows.jsonl (v9 new groups plus the v8 replay sample, shuffled).
# Everything else is the v8 recipe of this model.
"""


def main() -> int:
    for key, (src, dst, base, prefix, lr) in MODELS.items():
        text = (ROOT / src).read_text()
        body = text[text.index("# Offline GRPO,"):]
        body = body.replace(f"model_name_or_path: {base}", f"model_name_or_path: {MERGED}{base.split('/')[1]}")
        body = re.sub(r"- /mnt/halo/data/\S+\.rows\.jsonl", f"- /mnt/halo/data/{prefix}_v9s2.rows.jsonl", body)
        body = re.sub(r"^kl_beta: .*$", "kl_beta: 0.05                     # KL to the shipped model (adapters off)",
                      body, flags=re.M)
        body = re.sub(r"^learning_rate: .*$", f"learning_rate: {lr}", body, flags=re.M)
        # Review of 10 December: the v8 ramp from -0.5 leaves negative-advantage tokens under 61 % probability without
        # policy or KL gradient (halo/trainers/grpo/objective/offline_loss.py clamp_negative_advantage_logps), and
        # those are the failures this stage targets. Halo's default floor, constant.
        body = re.sub(r"^initial_min_log_prob: .*$", "min_log_prob: -3.0                 # constant (Halo default), no ramp",
                      body, flags=re.M)
        body = re.sub(r"^max_steps: .*\n", "", body, flags=re.M)
        body = re.sub(r"^num_train_epochs: .*$", "num_train_epochs: 1.0\nmax_steps: 300                    "
                      "# checkpoints at 50, 100, ..., 300", body, flags=re.M)
        body = re.sub(r"^save_steps: .*$", "save_steps: 50                     # every checkpoint kept", body,
                      flags=re.M)
        body = re.sub(r"^output_dir: .*$", f"output_dir: /mnt/halo/checkpoints/{dst[:-5]}", body, flags=re.M)
        out = HEAD.format(key=key, base=base, prefix=prefix, merged=MERGED + base.split('/')[1]) + body
        code = re.sub(r"#.*", "", out)
        assert "v8" not in code and f"{MERGED}{base.split('/')[1]}" in code, key
        for k, v in (("kl_beta", "0.05"), ("learning_rate", lr), ("min_log_prob", "-3.0"), ("max_steps", "300"), ("save_steps", "50"),
                     ("lora_r", "32"), ("lora_alpha", "64"), ("advantage_method", "quantile_norm")):
            assert re.search(rf"^{k}: {re.escape(v)}\b", out, flags=re.M), (key, k)
        assert "policy_gradient_formulation" not in code  # default prob_weighted
        assert "initial_min_log_prob" not in code
        (ROOT / dst).write_text(out)
        print(ROOT / dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
