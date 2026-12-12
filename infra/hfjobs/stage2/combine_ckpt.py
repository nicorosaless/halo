"""combine_ckpt.py MODEL STEP: checkpoint-STEP of run v9s2-MODEL (MODEL qwen|ministral) -> combined rank-64 adapter.

Downloads the stage-two adapter, runs scout.train.combine_lora with --check (max delta error over every module),
uploads adapter_config.json, adapter_model.safetensors and combined_from.json to the run's private repo as
combined-STEP/. Local copies under ~/.cache/halo-scout/v9s2/MODEL/. Run from the worktree with HF_TOKEN set."""
import json, subprocess, sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
model, step = sys.argv[1], int(sys.argv[2])
run = f"v9s2-{model}" if len(sys.argv) < 4 else sys.argv[3]
repo = f"nicorosales/halo-scout-jobs-ckpt-{run}"
shipped = Path.home() / ".cache/halo-scout/publish" / {"qwen": "halo-scout-qwen3.5-9b-lora",
                                                     "ministral": "halo-scout-ministral3-8b-lora"}[model]
root = Path.home() / f".cache/halo-scout/v9s2/{run}"
dl = Path(snapshot_download(repo, allow_patterns=[f"checkpoint-{step}/adapter_*"], local_dir=str(root / "dl")))
s2 = dl / f"checkpoint-{step}"
out = root / f"combined-{step}"
if not (out / "adapter_model.safetensors").exists():
    r = subprocess.run([sys.executable, "-m", "scout.train.combine_lora", "--first", str(shipped), "--second", str(s2),
                        "--out", str(out), "--second-on-merged", "--check"], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr[-2000:])
rec = json.loads((out / "combined_from.json").read_text())
assert rec["max_delta_error"] < 1e-3, rec["max_delta_error"]
HfApi().upload_folder(repo_id=repo, folder_path=str(out), path_in_repo=f"combined-{step}",
                      commit_message=f"combined-{step} (shipped + stage two, rank 64)")
print(json.dumps({"combined": str(out), "repo": f"{repo}:combined-{step}", "max_delta_error": rec["max_delta_error"],
                  "r": rec["out"]["r"], "modules": rec["out"]["modules"], "sha256": rec["out"]["sha256"][:16]}))
