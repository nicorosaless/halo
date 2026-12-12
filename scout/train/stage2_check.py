"""One-batch logit parity of a combined stage-two adapter: base + combined LoRA against merged shipped + stage two.

Both sides load the way scout.eval_judge loads a model (scout.backends.load_model, then eval_judge.attach_adapter,
which checks every tensor landed and merges). The text is a fixed public file of this repository, cut to --tokens.

    python -m scout.train.stage2_check --base Qwen/Qwen3.5-9B --combined <dir> --merged <dir> --stage2 <dir> \
        --out <dir>

Writes check.json: max and mean absolute logit difference, top-1 agreement, mean KL(merged side || combined side).
Exit code 1 when top-1 agreement is under --min-top1 (default 0.98).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

TEXT = Path(__file__).resolve().parents[1] / "DESIGN.md"


def logits_of(model_id: str, adapter: Path, ids, device: str, dtype):
    import torch

    from scout.backends import load_model
    from scout.eval_judge import attach_adapter

    model = load_model(model_id, dtype=dtype)
    model = attach_adapter(model, adapter).to(device)
    with torch.no_grad():
        out = model(input_ids=ids.to(device)).logits.float().cpu()
    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def compare(a, b) -> dict:
    import torch

    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    kl = (lb.exp() * (lb - la)).sum(-1)
    return {
        "tokens": int(a.shape[1]),
        "max_abs_logit_diff": float((a - b).abs().max()),
        "mean_abs_logit_diff": float((a - b).abs().mean()),
        "top1_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
        "mean_kl": float(kl.mean()),
        "max_kl": float(kl.max()),
    }


def main(argv=None) -> int:
    import torch
    import transformers

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="original base model id or directory")
    ap.add_argument("--combined", required=True, type=Path)
    ap.add_argument("--merged", required=True, help="the shipped adapter merged into the base")
    ap.add_argument("--stage2", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--text", type=Path, default=TEXT)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--min-top1", type=float, default=0.98)
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    tok = transformers.AutoTokenizer.from_pretrained(args.base)
    ids = tok(args.text.read_text(), return_tensors="pt").input_ids[:, : args.tokens]
    combined = logits_of(args.base, args.combined, ids, device, dtype)
    sequential = logits_of(args.merged, args.stage2, ids, device, dtype)
    result = compare(sequential, combined) | {"dtype": args.dtype, "device": device}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "check.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
    return 0 if result["top1_agreement"] >= args.min_top1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
