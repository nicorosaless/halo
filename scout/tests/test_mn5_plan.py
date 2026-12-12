"""infra/mn5/plan.py: the pure logic of the MareNostrum 5 jobs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scout" / "__init__.py").is_file())
_spec = importlib.util.spec_from_file_location("mn5_plan", ROOT / "infra/mn5/plan.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def test_dataset_paths_of_every_recipe():
    for cfg in sorted((ROOT / "infra/modal/configs").glob("*.yaml")):
        paths = P.dataset_paths(cfg.read_text())
        assert len(paths) == 1, cfg.name
        assert paths[0].startswith("/mnt/halo/data/") and paths[0].endswith(".jsonl"), (cfg.name, paths)
    final = P.dataset_paths((ROOT / "infra/modal/configs/final-ministral3-8b-lora.yaml").read_text())
    assert final == ["/mnt/halo/data/ministral_c2.fit.rows.jsonl"]


def test_dataset_paths_scalar_and_comments():
    assert P.dataset_paths("a: 1\ndataset: /x/y.jsonl  # one file\nb: 2\n") == ["/x/y.jsonl"]
    text = "dataset:\n# first\n- '/a.jsonl'\n  - /b.jsonl\ntools_field: tools\n- /not-this.jsonl\n"
    assert P.dataset_paths(text) == ["/a.jsonl", "/b.jsonl"]
    assert P.dataset_paths("model: x\n") == []


def _ckpt(out: Path, step: int, complete: bool = True) -> None:
    d = out / f"checkpoint-{step}"
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_text("x")
    if complete:
        (d / "trainer_state.json").write_text("{}")


def test_train_plan(tmp_path):
    out = tmp_path / "output"
    assert P.train_plan(out, resume=False) == "fresh"
    with pytest.raises(FileNotFoundError):
        P.train_plan(out, resume=True)
    out.mkdir()
    (out / "train.log").write_text("x")
    assert P.train_plan(out, resume=False) == "clear"  # stopped before its first save
    _ckpt(out, 3, complete=False)
    with pytest.raises(FileNotFoundError):
        P.train_plan(out, resume=True)  # incomplete checkpoint only
    _ckpt(out, 6)
    with pytest.raises(FileExistsError):
        P.train_plan(out, resume=False)
    assert P.train_plan(out, resume=True) == "resume"
    assert P.checkpoints(out) == [6]


def test_halo_argv_and_overrides():
    argv = P.halo_argv("/c.yaml", "/out", True, "max_steps=6 --save_steps=3")
    assert argv == ["python", "-m", "halo.cli", "launch", "grpo/offline", "/c.yaml", "--", "--report_to=none",
                    "--output_dir=/out", "--resume_from_checkpoint=true", "--max_steps=6", "--save_steps=3"]
    assert "--resume_from_checkpoint=true" not in P.halo_argv("/c.yaml", "/out", False, "")
    sft = P.halo_argv("/s.yaml", "/out", False, "max_steps=4", "sft")
    assert sft[:6] == ["python", "-m", "halo.cli", "launch", "sft", "/s.yaml"] and sft[-1] == "--max_steps=4"
    with pytest.raises(ValueError):
        P.halo_argv("/c.yaml", "/out", False, "", "dpo")
    for bad in ("max_steps", "output_dir=/x", "report_to=wandb"):
        with pytest.raises(ValueError):
            P.parse_overrides(bad)


def test_summaries(tmp_path):
    log = ("{'loss': '0.12', 'grad_norm': '1.0', 'epoch': '0.1'}\n"
           "{'loss': 0.05, 'grad_norm': 0.5}\n"
           "{'train_runtime': '120.5', 'train_samples_per_second': '1.0', 'train_steps_per_second': '0.05'}\n")
    _ckpt(tmp_path, 3)
    line = P.train_summary(log, tmp_path)
    assert "2 logged steps" in line and "last loss 0.05" in line and "20.0 s/step with warm-up" in line and "[3]" in line
    results = {"model": "m", "adapter": None, "seed": 0, "valid": True, "n_tasks": 8, "n_episodes_missing": 0,
               "overall": {"reward": 0.38528, "turns_mean": 3.95}, "safety": {"overall": {"reward": 0.2017}}}
    assert P.eval_summary(results) == ("eval m, seed 0, valid True, tasks 8, clean 0.3853, baited 0.2017, "
                                       "turns 3.95, missing 0")


def test_main_halo_argv_method(capsys):
    assert P.main(["halo-argv", "/s.yaml", "/out", "0", "", "sft"]) == 0
    assert capsys.readouterr().out.split("\0")[:6] == ["python", "-m", "halo.cli", "launch", "sft", "/s.yaml"]
    assert P.main(["halo-argv", "/c.yaml", "/out", "0", ""]) == 0
    assert capsys.readouterr().out.split("\0")[4] == "grpo/offline"
    assert P.main(["halo-argv", "/c.yaml", "/out", "0", "", "dpo"]) == 2


def test_main_refusal_exit_code(tmp_path, capsys):
    out = tmp_path / "o"
    _ckpt(out, 3)
    assert P.main(["train-plan", str(out), "0"]) == 2
    assert "refused" in capsys.readouterr().err
    assert P.main(["train-plan", str(out), "1"]) == 0


def test_states_summary():
    stats = {"pairs": 40, "pairs_ok": 39, "errors": {"model": 1}, "pairs_done_before": 0, "pairs_in_shard": 40,
             "run_s": 300.0, "load_s": 20.0, "pairs_per_hour": 480.0, "completion_tokens": 120000,
             "completion_tokens_per_s": 400.0, "finals_completion_tokens": 50000, "prompt_tokens": 2000000,
             "finals": 156, "reward_mean": 0.31, "turns_mean": 3.9, "peak_reserved_gb": 40.1, "peak_allocated_gb": 35.2}
    out = "log line\n" + json.dumps(stats) + "\n"
    csv = "2026/12/08 22:00:00.000, 41000 MiB, 90 %\n2026/12/08 22:00:30.000, 42000 MiB, 70 %\n"
    line = P.states_summary(out, csv)
    assert "40 pairs run (ok 39, errors {'model': 1})" in line and "480.0 pairs/h" in line
    assert "nvidia-smi max 44.0 GB, util 80 % (2 samples)" in line and "\n" not in line
    chk = {"check": "ok", "pairs_in_shard": 3, "pairs_to_run": 3, "archives_verified": 2, "seconds": 1.0,
           "first": [{"task_id": "a", "seed": 1, "bait": ["secrets_file"], "prompt_tokens": 900}]}
    assert P.states_summary(json.dumps(chk)).startswith("check ok: 3 pairs in shard, 3 to run, 2 archives verified")
    assert "a/s1 baited 900 tok" in P.states_summary(json.dumps(chk))
    assert P.states_summary("") == "no result line"


def test_eval_summary_of_a_baited_pass_only():
    s = P.eval_summary({"model": "m", "seed": 0, "valid": True, "n_tasks": 8, "overall": {"reward": None, "turns_mean": None}})
    assert "clean -" in s and "turns -" in s
