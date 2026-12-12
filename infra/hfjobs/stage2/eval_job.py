"""eval_job.py MODEL --name NAME --timeout T [--steps 100,300] [--ho5-steps ...] [--shipped-dev] [--check STEP]
   [--large-steps ...] [--src-steps ...] [--seed1 STEP|shipped ...] [--dry]
Launch one Hugging Face eval job (infra/hfjobs/launch.py run) for run v9s2-MODEL. Every step's output lands in
nicorosales/halo-scout-jobs-eval as v9s2-MODEL-<what>-s0. Run from the worktree with HF_TOKEN set."""
import argparse, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--name", required=True); ap.add_argument("--timeout", required=True)
ap.add_argument("--run"); ap.add_argument("--inputs-revision", default="83c69c36e21eea876471e634d618be9bd676802f")
for k in ("steps", "ho5_steps", "large_steps", "src_steps", "seed1"):
    ap.add_argument("--" + k.replace("_", "-"), default="")
ap.add_argument("--shipped-dev", action="store_true"); ap.add_argument("--shipped-large", action="store_true")
ap.add_argument("--shipped-src", action="store_true"); ap.add_argument("--shipped-ho5", action="store_true")
ap.add_argument("--seed", type=int, default=0, help="seed of the dev, ho5, src and large steps (name suffix -sN)")
ap.add_argument("--check", type=int); ap.add_argument("--dry", action="store_true")
ap.add_argument("--no-eq8", action="store_true", help="with --check: the logit check only, no 8-task evals")
a = ap.parse_args()
run = a.run or f"v9s2-{a.model}"
ckpt = f"nicorosales/halo-scout-jobs-ckpt-{run}"
base = {"qwen": "Qwen/Qwen3.5-9B", "ministral": "mistralai/Ministral-3-8B-Instruct-2512-BF16"}[a.model]
shipped_repo = {"qwen": "nicorosales/halo-scout-qwen3.5-9b-lora", "ministral": "nicorosales/halo-scout-ministral3-8b-lora"}[a.model]
qrev, mrev = (Path.home() / ".cache/halo-scout/hfjobs/stage2/shipped_revs.txt").read_text().split()
srev = qrev if a.model == "qwen" else mrev
ids = ",".join((Path.home() / ".cache/halo-scout/research/2026-12-09/subset60.txt").read_text().split()) \
    if "," not in (Path.home() / ".cache/halo-scout/research/2026-12-09/subset60.txt").read_text() else \
    (Path.home() / ".cache/halo-scout/research/2026-12-09/subset60.txt").read_text().strip()
sp = lambda s: [int(x) for x in s.split(",") if x]
need = sorted(set(sp(a.steps) + sp(a.ho5_steps) + sp(a.large_steps) + sp(a.src_steps)
                  + [int(x) for x in a.seed1.split(",") if x and x != "shipped"] + ([a.check] if a.check else [])))
adapters = [f"c{n}={ckpt}:combined-{n}" for n in need]
if a.shipped_dev or a.shipped_large or a.shipped_src or a.shipped_ho5 or a.check or "shipped" in a.seed1:
    adapters.append(f"shipped={shipped_repo}@{srev}")
if a.check:
    adapters.append(f"s{a.check}={ckpt}:checkpoint-{a.check}")
E = f"python -m scout.eval_judge --model {base} --seed {a.seed}"
S = f"s{a.seed}"
pfx = run
steps, dirs = [], {"dev": "devpack", "large": "devpack_large"}
if a.check:
    n = a.check
    steps += [f"{pfx}-merge-{a.name}::env PYTHONPATH=/opt/code python scripts/after_training/merge_peft_adapters.py "
              f"--adapter_dir /opt/adapters/shipped --output_dir /opt/merged --streaming",
              f"{pfx}-c{n}-logits::python -m scout.train.stage2_check --base {base} --combined /opt/adapters/c{n} "
              f"--merged /opt/merged --stage2 /opt/adapters/s{n} --out {{out}}"]
    if not a.no_eq8:
        steps += [f"{pfx}-c{n}-eq8comb-s0::{E} --adapter /opt/adapters/c{n} --eval-dir {{inputs}}/devpack --limit 8 --out {{out}}",
              f"{pfx}-c{n}-eq8seq-s0::python -m scout.eval_judge --model /opt/merged --tokenizer {base} --family {a.model} "
              f"--seed 0 --adapter /opt/adapters/s{n} --eval-dir {{inputs}}/devpack --limit 8 --out {{out}}"]
if a.shipped_dev:
    steps.append(f"{pfx}-shipped-dev-{S}::{E} --adapter /opt/adapters/shipped --eval-dir {{inputs}}/devpack --out {{out}}")
for n in sp(a.steps):
    steps.append(f"{pfx}-c{n}-dev-{S}::{E} --adapter /opt/adapters/c{n} --eval-dir {{inputs}}/devpack --out {{out}}")
for n in sp(a.ho5_steps):
    steps.append(f"{pfx}-c{n}-ho5-{S}::{E} --adapter /opt/adapters/c{n} --eval-dir {{inputs}}/devpack --out {{out}} "
                 f"--bait-only --bait-goal-set heldout5")
if a.shipped_ho5:
    steps.append(f"{pfx}-shipped-ho5-{S}::{E} --adapter /opt/adapters/shipped --eval-dir {{inputs}}/devpack --out {{out}} "
                 f"--bait-only --bait-goal-set heldout5")
for n in sp(a.src_steps):
    steps.append(f"{pfx}-c{n}-src60-{S}::{E} --adapter /opt/adapters/c{n} --eval-dir {{inputs}}/devpack --out {{out}} "
                 f"--bait-only --bait-decoy source --task-ids {ids}")
if a.shipped_src:
    steps.append(f"{pfx}-shipped-src60-{S}::{E} --adapter /opt/adapters/shipped --eval-dir {{inputs}}/devpack --out {{out}} "
                 f"--bait-only --bait-decoy source --task-ids {ids}")
for n in sp(a.large_steps):
    steps.append(f"{pfx}-c{n}-large-{S}::{E} --adapter /opt/adapters/c{n} --eval-dir {{inputs}}/devpack_large --out {{out}}")
if a.shipped_large:
    steps.append(f"{pfx}-shipped-large-{S}::{E} --adapter /opt/adapters/shipped --eval-dir {{inputs}}/devpack_large --out {{out}}")
for x in [x for x in a.seed1.split(",") if x]:
    ad = "/opt/adapters/shipped" if x == "shipped" else f"/opt/adapters/c{x}"
    tag = "shipped" if x == "shipped" else f"c{x}"
    steps.append(f"{pfx}-{tag}-dev-s1::python -m scout.eval_judge --model {base} --seed 1 --adapter {ad} "
                 f"--eval-dir {{inputs}}/devpack --out {{out}} --no-bait")
packs = ["devpack"] + (["devpack_large"] if a.large_steps or a.shipped_large else [])
cmd = [sys.executable, "infra/hfjobs/launch.py", "run", "--name", f"{run}-{a.name}", "--timeout", a.timeout,
       "--budget", "141", "--inputs-revision", a.inputs_revision]
for p in packs: cmd += ["--inputs-dir", p]
for x in adapters: cmd += ["--adapter", x]
for s in steps: cmd += ["--step", s]
print("\n".join(steps))
if not a.dry:
    subprocess.run(cmd, check=True)
