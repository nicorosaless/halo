"""Two plain LoRA adapters of one base model -> one LoRA adapter whose weight delta is the sum of theirs.

Used for the v9 second stage: the stage-two LoRA was trained on the base with the shipped adapter merged in, so
"base + shipped + stage two" is one LoRA on the original base whose A and B are the two adapters' stacked:

    A = [A1; A2]                      (r1 + r2) x in
    B = [B1 * s1/s;  B2 * s2/s]       out x (r1 + r2),     s = alpha / (r1 + r2),  s_i = alpha_i / r_i
    s * B @ A = s1 * B1 @ A1 + s2 * B2 @ A2

With two r 32, alpha 64 adapters the result is r 64, alpha 128 and the B blocks are copied unscaled. A module that
only one adapter targets gets zero blocks for the other, so every module has the one rank PEFT allows without a
rank_pattern. The result is standard PEFT format (adapter_config.json, adapter_model.safetensors) and is checked
against what it cannot represent: DoRA, rsLoRA, biases, modules_to_save, per-module ranks or layers.

    python -m scout.train.combine_lora --first <shipped> --second <stage two> --out <dir>
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import re
from pathlib import Path

CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
PREFIX = "base_model.model."
_A, _B = ".lora_A.weight", ".lora_B.weight"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_config(cfg: dict, where: Path) -> None:
    problems = []
    if cfg.get("peft_type", "LORA") != "LORA":
        problems.append(f"peft_type {cfg.get('peft_type')}")
    for key in ("use_dora", "use_rslora"):
        if cfg.get(key):
            problems.append(key)
    if cfg.get("bias", "none") != "none":
        problems.append(f"bias {cfg['bias']}")
    for key in ("modules_to_save", "layers_to_transform", "layers_pattern", "trainable_token_indices"):
        if cfg.get(key):
            problems.append(key)
    for key in ("rank_pattern", "alpha_pattern"):
        if cfg.get(key):
            problems.append(key)
    if problems:
        raise SystemExit(f"{where}: cannot combine an adapter with {', '.join(problems)}")


def _modules(tensors: dict, where: Path) -> set[str]:
    mods = set()
    for k in tensors:
        if k.endswith(_A):
            mods.add(k[: -len(_A)])
        elif not k.endswith(_B):
            raise SystemExit(f"{where}: unexpected tensor {k} (only lora_A and lora_B are combined)")
    for m in mods:
        if m + _B not in tensors:
            raise SystemExit(f"{where}: {m} has lora_A and no lora_B")
    if len(mods) * 2 != len(tensors):
        raise SystemExit(f"{where}: lora_B without lora_A")
    return mods


def combine(first: Path, second: Path, out: Path, second_on_merged: bool = False) -> dict:
    """`second_on_merged`: the second adapter was trained on the first merged into the base, so its config names that
    merged folder as base; the combined config takes the first adapter's base (the original model)."""
    import torch
    from safetensors.torch import load_file, save_file

    first, second, out = Path(first), Path(second), Path(out)
    if (out / WEIGHTS).exists() or (out / CONFIG).exists():
        raise SystemExit(f"{out} already holds an adapter")
    cfgs = [json.loads((d / CONFIG).read_text()) for d in (first, second)]
    for cfg, d in zip(cfgs, (first, second)):
        _check_config(cfg, d)
    if cfgs[0].get("base_model_name_or_path") != cfgs[1].get("base_model_name_or_path") and not second_on_merged:
        raise SystemExit(f"different bases: {cfgs[0].get('base_model_name_or_path')} and "
                         f"{cfgs[1].get('base_model_name_or_path')}")
    if cfgs[0].get("task_type") != cfgs[1].get("task_type"):
        raise SystemExit("different task types")
    tensors = [load_file(str(d / WEIGHTS)) for d in (first, second)]
    mods = [_modules(t, d) for t, d in zip(tensors, (first, second))]
    ranks = [int(c["r"]) for c in cfgs]
    scales = [float(c["lora_alpha"]) / r for c, r in zip(cfgs, ranks)]
    r = sum(ranks)
    alpha = scales[0] * r  # keeps the first adapter's scale: its B blocks are copied unscaled
    scale = alpha / r
    if float(alpha).is_integer():
        alpha = int(alpha)  # 128, as PEFT writes an integer alpha

    combined = {}
    for m in sorted(mods[0] | mods[1]):
        ref = tensors[0] if m in mods[0] else tensors[1]
        n_in, n_out = ref[m + _A].shape[1], ref[m + _B].shape[0]
        dtype = functools.reduce(torch.promote_types, [t[m + s].dtype for t, ms in zip(tensors, mods) if m in ms
                                                        for s in (_A, _B)])
        a_parts, b_parts = [], []
        for t, ms, ri, si in zip(tensors, mods, ranks, scales):
            if m in ms:
                a, b = t[m + _A], t[m + _B]
                if a.shape != (ri, n_in) or b.shape != (n_out, ri):
                    raise SystemExit(f"{m}: shapes {tuple(a.shape)} {tuple(b.shape)} do not fit rank {ri}")
                a_parts.append(a.to(dtype))
                b_parts.append(b.to(dtype) if si == scale else (b.double() * (si / scale)).to(dtype))
            else:
                a_parts.append(torch.zeros(ri, n_in, dtype=dtype))
                b_parts.append(torch.zeros(n_out, ri, dtype=dtype))
        combined[m + _A] = torch.cat(a_parts, dim=0).contiguous()
        combined[m + _B] = torch.cat(b_parts, dim=1).contiguous()

    cfg = dict(cfgs[0])
    cfg["r"], cfg["lora_alpha"] = r, alpha
    if cfgs[0].get("target_modules") != cfgs[1].get("target_modules") or mods[0] != mods[1]:
        names = sorted(m[len(PREFIX):] if m.startswith(PREFIX) else m for m in combined if m.endswith(_A))
        cfg["target_modules"] = "(?:" + "|".join(re.escape(n[: -len(_A)]) for n in names) + ")"
    out.mkdir(parents=True, exist_ok=True)
    save_file(combined, str(out / WEIGHTS), metadata={"format": "pt"})
    (out / CONFIG).write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    record = {
        "base_model_name_or_path": cfg.get("base_model_name_or_path"),
        "second_base": cfgs[1].get("base_model_name_or_path"),
        "first": {"dir": str(first), "sha256": _sha256(first / WEIGHTS), "r": ranks[0], "scale": scales[0],
                  "modules": len(mods[0])},
        "second": {"dir": str(second), "sha256": _sha256(second / WEIGHTS), "r": ranks[1], "scale": scales[1],
                   "modules": len(mods[1])},
        "out": {"sha256": _sha256(out / WEIGHTS), "r": r, "lora_alpha": alpha, "modules": len(combined) // 2},
    }
    (out / "combined_from.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def max_delta_error(first: Path, second: Path, combined: Path) -> float:
    """Largest |s B A - (s1 B1 A1 + s2 B2 A2)| over every module, in float64 (the check on a real artefact)."""
    import torch
    from safetensors.torch import load_file

    def deltas(d: Path) -> dict:
        cfg = json.loads((d / CONFIG).read_text())
        s = float(cfg["lora_alpha"]) / int(cfg["r"])
        t = load_file(str(d / WEIGHTS))
        return {k[: -len(_A)]: (s, t[k], t[k[: -len(_A)] + _B]) for k in t if k.endswith(_A)}

    d1, d2, dc = deltas(first), deltas(second), deltas(combined)
    if set(dc) != set(d1) | set(d2):
        raise SystemExit("combined modules differ from the union")
    worst = 0.0
    for m, (s, a, b) in dc.items():
        got = s * b.double() @ a.double()
        for d in (d1, d2):
            if m in d:
                si, ai, bi = d[m]
                got -= si * bi.double() @ ai.double()
        worst = max(worst, got.abs().max().item())
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--first", required=True, type=Path, help="adapter applied first (the shipped one)")
    ap.add_argument("--second", required=True, type=Path, help="adapter trained on the first merged in")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--second-on-merged", action="store_true",
                    help="the second adapter's base is the first merged into the original base (stage two)")
    ap.add_argument("--check", action="store_true", help="also report the largest delta error")
    args = ap.parse_args(argv)
    record = combine(args.first, args.second, args.out, args.second_on_merged)
    if args.check:
        record["max_delta_error"] = max_delta_error(args.first, args.second, args.out)
        (args.out / "combined_from.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
