"""restart_plan of the Modal training launcher: what a container does with its output directory at start."""

import importlib.util
import sys

import pytest

pytest.importorskip("modal")

from repo_root import ROOT  # noqa: E402


@pytest.fixture(scope="module")
def launcher(tmp_path_factory):
    checkout = tmp_path_factory.mktemp("halo")
    for name in ("halo", "scripts", "launcher-configs", "jinja-templates", "examples"):
        (checkout / name).mkdir()
    import os

    os.environ["SCOUT_HALO_CHECKOUT"] = str(checkout)
    spec = importlib.util.spec_from_file_location("train_offline_grpo_t", ROOT / "infra/modal/train_offline_grpo.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _dirs(tmp_path):
    out, rec = tmp_path / "checkpoints" / "run", tmp_path / "runs" / "run"
    out.mkdir(parents=True)
    rec.mkdir(parents=True)
    return out, rec


def test_an_empty_directory_starts_fresh(launcher, tmp_path):
    out, rec = _dirs(tmp_path)
    assert launcher.restart_plan(out, rec, "abc", resume=False) == "fresh"


def test_a_restart_of_the_same_launch_resumes_from_its_checkpoint(launcher, tmp_path):
    out, rec = _dirs(tmp_path)
    (out / "checkpoint-50").mkdir()
    (rec / "launch_id").write_text("abc")
    assert launcher.restart_plan(out, rec, "abc", resume=False) == "resume"


def test_a_restart_before_the_first_checkpoint_clears_its_own_logs(launcher, tmp_path):
    out, rec = _dirs(tmp_path)
    (out / "log").mkdir()
    (rec / "launch_id").write_text("abc")
    assert launcher.restart_plan(out, rec, "abc", resume=False) == "clear"


def test_another_launch_on_a_used_name_is_refused(launcher, tmp_path):
    out, rec = _dirs(tmp_path)
    (out / "checkpoint-50").mkdir()
    (rec / "launch_id").write_text("abc")
    with pytest.raises(FileExistsError):
        launcher.restart_plan(out, rec, "other", resume=False)
    with pytest.raises(FileExistsError):
        launcher.restart_plan(out, rec, "", resume=False)


def test_an_explicit_resume_needs_a_checkpoint(launcher, tmp_path):
    out, rec = _dirs(tmp_path)
    (out / "log").mkdir()
    with pytest.raises(FileNotFoundError):
        launcher.restart_plan(out, rec, "other", resume=True)
    (out / "checkpoint-100").mkdir()
    assert launcher.restart_plan(out, rec, "other", resume=True) == "resume"
