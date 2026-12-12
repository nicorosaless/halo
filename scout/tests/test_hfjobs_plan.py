"""infra/hfjobs/plan.py: command and environment assembly, resume plan, uploads, budget and the dev selection rule.
Pure logic, no network."""

import importlib.util

import pytest

from repo_root import ROOT

_spec = importlib.util.spec_from_file_location("hfjobs_plan", ROOT / "infra/hfjobs/plan.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


# --- repos -----------------------------------------------------------------------------------------------------------

def test_repo_names_are_private_launcher_names():
    assert P.ckpt_repo("ret-a-lr3e-5") == "nicorosales/halo-scout-jobs-ckpt-ret-a-lr3e-5"
    assert P.INPUTS_REPO == "nicorosales/halo-scout-jobs-inputs"
    assert P.EVAL_OUT_REPO.startswith("nicorosales/halo-scout-jobs-")
    with pytest.raises(ValueError):
        P.ckpt_repo("Bad_Name")
    with pytest.raises(ValueError):
        P.ckpt_repo("../halo-scout-ministral3-8b-lora")


def test_image_is_the_modal_launchers_hopper_image():
    text = (ROOT / "infra/modal/train_offline_grpo.py").read_text()
    assert 'IMAGE_TAG = f"public.ecr.aws/whitecircle/halo:{ARCH}-{HALO_VERSION}"' in text
    assert 'HALO_VERSION = "1.3.0"' in text
    assert P.IMAGE == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def test_code_dirs_and_env_match_the_modal_launcher():
    import ast
    import re

    text = (ROOT / "infra/modal/train_offline_grpo.py").read_text()
    modal_dirs = re.search(r"^HALO_CODE_DIRS = (\(.*\))", text, re.M).group(1)
    assert ast.literal_eval(modal_dirs) == P.HALO_CODE_DIRS
    env = P.train_env({"HOME": "/root", "HF_TOKEN": "x"})
    for key in ("PYTHONPATH", "CUDA_DEVICE_MAX_CONNECTIONS", "PYTORCH_CUDA_ALLOC_CONF", "HALO_IN_CONTAINER",
                "HALO_FLA_L2NORM_FIXED_NB", "HALO_DATA_ROOT", "HF_HOME", "TMPDIR"):
        assert f'"{key}": ' in text, key
        assert key in env
    assert env["HALO_FLA_L2NORM_FIXED_NB"] == "1"
    assert env["PYTHONPATH"] == "/workspace"
    assert env["HOME"] == "/root"


# --- training command ------------------------------------------------------------------------------------------------

def test_halo_argv_fresh_and_resume():
    fresh = P.halo_argv("/mnt/halo/configs/c.yaml", "/mnt/halo/checkpoints/r", [("max_steps", "6")], resume=False)
    assert fresh == ["python", "-m", "halo.cli", "launch", "grpo/offline", "/mnt/halo/configs/c.yaml", "--",
                     "--report_to=none", "--output_dir=/mnt/halo/checkpoints/r", "--max_steps=6"]
    resumed = P.halo_argv("c.yaml", "/o", [], resume=True)
    assert resumed[-1] == "--resume_from_checkpoint=true"
    assert "--nproc" in P.halo_argv("c.yaml", "/o", [], resume=False, nproc=2)
    assert "--nproc" not in fresh


def test_parse_overrides():
    assert P.parse_overrides("max_steps=6 save_steps=3 --learning_rate=1e-5") == [
        ("max_steps", "6"), ("save_steps", "3"), ("learning_rate", "1e-5")]
    assert P.parse_overrides("") == []
    with pytest.raises(ValueError):
        P.parse_overrides("max_steps")
    with pytest.raises(ValueError):
        P.parse_overrides("output_dir=/elsewhere")


def test_eval_env_drops_credentials():
    env = P.eval_env({"HF_TOKEN": "t", "HUGGING_FACE_HUB_TOKEN": "t", "MODAL_TOKEN_SECRET": "s", "PATH": "/bin"})
    assert env == {"PATH": "/bin", "HF_HUB_DISABLE_TELEMETRY": "1"}
    assert P.eval_env({}, offline=True)["HF_HUB_OFFLINE"] == "1"


def test_bootstrap_command_has_no_secret_and_pins_revision():
    cmd = P.bootstrap_command("abc123", ["train", "--run", "r"])
    assert cmd[:3] == ["python", "-u", "-c"]
    assert "'abc123'" in cmd[3] and P.INPUTS_REPO in cmd[3]
    assert cmd[4:] == ["--inputs-revision", "abc123", "train", "--run", "r"]
    assert not any("hf_" in part for part in cmd)
    compile(cmd[3], "<boot>", "exec")


# --- resume and uploads ----------------------------------------------------------------------------------------------

FULL = {"adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json"}
LIGHT = FULL - {"optimizer.pt"}


def test_repo_checkpoints_listing():
    files = ["scout_config.yaml", "logs/train.log", "checkpoint-100/trainer_state.json",
             "checkpoint-100/adapter_model.safetensors", "checkpoint-200/optimizer.pt", "checkpoint-x/a",
             "checkpoint-100/sub/deep.bin"]
    assert P.repo_checkpoints(files) == {100: {"trainer_state.json", "adapter_model.safetensors"},
                                         200: {"optimizer.pt"}}


def test_resume_plan():
    assert P.resume_plan({}, resume=False) == ("fresh", None)
    with pytest.raises(FileNotFoundError):
        P.resume_plan({}, resume=True)
    with pytest.raises(FileExistsError):
        P.resume_plan({100: FULL}, resume=False)
    assert P.resume_plan({100: LIGHT, 200: FULL}, resume=True) == ("resume", 200)
    # A newest checkpoint whose upload stopped before trainer_state.json is skipped.
    assert P.resume_plan({100: LIGHT, 200: FULL, 300: {"optimizer.pt"}}, resume=True) == ("resume", 200)
    with pytest.raises(FileNotFoundError):
        P.resume_plan({100: LIGHT}, resume=True)


def test_ready_checkpoints_waits_for_complete_and_settled():
    now = 1000.0
    local = {
        100: {"adapter_model.safetensors": 900.0, "trainer_state.json": 901.0},   # settled
        200: {"adapter_model.safetensors": 990.0, "trainer_state.json": 995.0},   # written 5 s ago
        300: {"adapter_model.safetensors": 900.0},                                # incomplete
    }
    assert P.ready_checkpoints(local, uploaded=[], now=now) == [100]
    assert P.ready_checkpoints(local, uploaded=[100], now=now) == []
    assert P.ready_checkpoints(local, uploaded=[100], now=now, final=True) == [200]


def test_stale_resume_files_keeps_newest_only():
    repo = {100: FULL, 200: FULL, 300: FULL, 400: LIGHT}
    assert P.stale_resume_files(repo, newest=300) == ["checkpoint-100/optimizer.pt", "checkpoint-200/optimizer.pt"]
    assert P.stale_resume_files({100: FULL}, newest=100) == []


# --- cost ------------------------------------------------------------------------------------------------------------

def test_timeout_and_cost():
    assert P.parse_timeout("90m") == 5400
    assert P.parse_timeout("8.5h") == 30600
    assert P.parse_timeout(60) == 60
    with pytest.raises(ValueError):
        P.parse_timeout("soon")
    assert P.job_cost(3600, "h200") == pytest.approx(5.0)
    assert P.job_cost(7200, "h200x2") == pytest.approx(20.0)


def test_budget_guard_counts_the_whole_timeout():
    P.check_budget(spent=50.0, timeout_s=8 * 3600, flavor="h200", budget=100.0)  # 50 + 40 <= 100
    with pytest.raises(RuntimeError):
        P.check_budget(spent=61.0, timeout_s=8 * 3600, flavor="h200", budget=100.0)


# --- dev selection rule ------------------------------------------------------------------------------------------------

def cand(name, run, step, clean, baited, turns=3.9, invalid=0.01):
    return {"name": name, "run": run, "step": step, "clean_reward": clean, "baited_reward": baited,
            "mean_turns": turns, "invalid_rate": invalid}


def test_selection_highest_mean_of_clean_and_baited():
    c = [cand("base", "base", None, 0.40, 0.13), cand("current", "current", 300, 0.44, 0.34),
         cand("A800", "A", 800, 0.46, 0.40), cand("B800", "B", 800, 0.45, 0.38)]
    assert P.select_winner(c)["name"] == "A800"


def test_selection_disqualifies_collapse():
    c = [cand("A1600", "A", 1600, 0.60, 0.60, turns=1.5), cand("A800", "A", 800, 0.45, 0.40),
         cand("B800", "B", 800, 0.50, 0.50, invalid=0.16), cand("B400", "B", 400, 0.44, 0.40, invalid=0.15)]
    assert P.select_winner(c)["name"] == "A800"   # B400 at exactly 15 % stays; A800 beats it by 0.005 -> tie -> A
    assert P.collapsed(1.99, 0.0) and P.collapsed(3.0, 0.151) and not P.collapsed(2.0, 0.15)


def test_selection_ties_prefer_run_a_then_later_checkpoint():
    c = [cand("B1600", "B", 1600, 0.500, 0.500), cand("A400", "A", 400, 0.497, 0.497),
         cand("A800", "A", 800, 0.496, 0.496), cand("A1200", "A", 1200, 0.480, 0.480)]
    assert P.select_winner(c)["name"] == "A800"   # A400 and A800 within 0.005 of B1600: run A, then later
    c2 = [cand("current", "current", 300, 0.500, 0.500), cand("B800", "B", 800, 0.497, 0.497)]
    assert P.select_winner(c2)["name"] == "B800"
    c3 = [cand("current", "current", 300, 0.520, 0.520), cand("B800", "B", 800, 0.497, 0.497)]
    assert P.select_winner(c3)["name"] == "current"


def test_image_follows_the_flavor_architecture():
    assert P.image_for("h200") == P.IMAGE
    assert P.image_for("cpu-basic") == P.IMAGE
    assert P.image_for("rtx-pro-6000") == "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    for flavor in ("a100-large", "l40sx1", "t4-small"):
        with pytest.raises(ValueError):
            P.image_for(flavor)
    assert set(P.FLAVOR_ARCH) <= set(P.PRICE_PER_HOUR)


def test_overlay_bundle_replaces_and_adds_files_under_the_prefix(tmp_path):
    import io
    import tarfile

    def tar_of(path, files):
        with tarfile.open(path, "w") as t:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
        return path

    base = tar_of(tmp_path / "halo.tar", {"halo/a.py": b"halo", "scout/old.py": b"old", "scout/keep.py": b"keep",
                                          "scripts/m.py": b"merge"})
    over = tar_of(tmp_path / "scout.tar", {"scout/old.py": b"new", "scout/v9.py": b"v9", "tests/t.py": b"no"})
    out = tmp_path / "bundle.tar.gz"
    P.overlay_bundle(base, over, "scout/", out)
    with tarfile.open(out) as t:
        got = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    assert got == {"halo/a.py": b"halo", "scout/old.py": b"new", "scout/keep.py": b"keep", "scripts/m.py": b"merge",
                   "scout/v9.py": b"v9"}
