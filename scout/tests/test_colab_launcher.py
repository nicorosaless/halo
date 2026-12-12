"""infra/colab: the launcher's logic that needs no GPU and no Colab session."""

import hashlib
import importlib.util
import io
import json
import sys
import tarfile

import pytest

from repo_root import ROOT


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def launch():
    return _load("colab_launch_t", "infra/colab/launch.py")


@pytest.fixture(scope="module")
def vm_side():
    return _load("colab_vm_side_t", "infra/colab/vm_side.py")


@pytest.fixture(scope="module")
def compare():
    return _load("colab_compare_t", "infra/colab/compare.py")


def test_session_name_puts_the_project_first(launch):
    assert launch.session_name("dev-base-s0") == "halo-scout-dev-base-s0"
    assert launch.session_name("Dev Base/S0!") == "halo-scout-dev-base-s0"
    assert len(launch.session_name("x" * 200)) <= 60


def test_usage_and_sessions_are_read_from_the_cli_output(launch):
    text = "[colab] A new version...\n\nCurrent balance: 269.86 compute units\nUsage rate: 6.73/hr\nActive assignments: 1\n"
    assert launch.parse_balance(text) == 269.86 and launch.parse_rate(text) == 6.73
    assert launch.parse_balance("nothing") is None
    sessions = (
        "[colab] A new version of Colab CLI is available\n"
        "[halo-scout-dev-base-s0] gpu-a100-s-abc | Hardware: A100 | Shape: STANDARD | Variant: GPU\n"
        "[?] gpu-t4-xyz | Hardware: T4 | Shape: STANDARD | Variant: GPU\n"
    )
    assert launch.live_sessions(sessions) == ["halo-scout-dev-base-s0"]
    assert launch.live_sessions("[colab] No active sessions found on server.") == []


def test_status_line_is_the_last_one(launch):
    out = 'log\nHALO_STATUS {"ok": false}\nmore\nHALO_STATUS {"ok": true, "rc": 0}\ntrailing'
    assert launch.parse_status(out) == {"ok": True, "rc": 0}
    assert launch.parse_status("no status") is None


def test_eval_argv(launch):
    argv = launch.eval_argv("m/x", 0, "/p", "/o", None, None, [])
    assert argv == ["--model", "m/x", "--seed", "0", "--eval-dir", "/p", "--out", "/o", "--profile"]
    argv = launch.eval_argv("m/x", 3, "/p", "/o", "/a", 8, ["--group", "32"])
    assert argv[-6:] == ["--adapter", "/a", "--limit", "8", "--group", "32"]


def test_exec_snippet_takes_its_arguments_from_the_environment(launch, monkeypatch, tmp_path):
    # the snippet runs vm_side.py with sys.argv from HALO_ARGV: no value is spliced into code or a shell line
    script = tmp_path / "vm_side.py"
    script.write_text("import sys, json\nprint('HALO_STATUS ' + json.dumps({'argv': sys.argv[1:]}))\n")
    monkeypatch.setattr(launch, "REMOTE", str(tmp_path))
    monkeypatch.setenv("HALO_ARGV", json.dumps(["start", "x'; rm -rf /", "[1]"]))
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    saved = list(sys.argv)
    try:
        exec(compile(launch.exec_snippet([]), "<snippet>", "exec"), {})
    finally:
        sys.argv = saved
    assert launch.parse_status(buf.getvalue()) == {"argv": ["start", "x'; rm -rf /", "[1]"]}


def test_tar_is_reproducible_and_parts_rejoin(launch, tmp_path):
    src = tmp_path / "src"
    (src / "trees").mkdir(parents=True)
    (src / "eval.jsonl").write_text('{"id": "a"}\n')
    (src / "trees" / "a.tar.gz").write_bytes(bytes(range(256)) * 300)
    members = launch.dir_members(src)
    assert members == ["eval.jsonl", "trees/a.tar.gz"]
    a, b = tmp_path / "a.tar", tmp_path / "b.tar"
    launch.write_tar(a, src, members)
    (src / "eval.jsonl").touch()  # a new mtime changes nothing
    launch.write_tar(b, src, members)
    assert a.read_bytes() == b.read_bytes()
    with tarfile.open(a) as tf:
        assert tf.getnames() == members and all(m.mtime == 0 and m.uid == 0 for m in tf.getmembers())
    whole = a.read_bytes()
    parts = launch.split_parts(a, size=10_000)
    assert len(parts) == -(-len(whole) // 10_000) and b"".join(p.read_bytes() for p in parts) == whole
    assert launch.file_sha256(a) == hashlib.sha256(whole).hexdigest()


def test_vm_assemble_checks_the_digest_and_extracts(launch, vm_side, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(vm_side, "ROOT", tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (src / "f.txt").write_text("hello")
    up = tmp_path / "upload"
    up.mkdir()
    tar = up / "pack.tar"
    launch.write_tar(tar, src, ["f.txt"])
    digest = launch.file_sha256(tar)
    launch.split_parts(tar, size=512)
    tar.unlink()
    vm_side.assemble("pack.tar", "0" * 64, str(tmp_path / "bad"))
    assert launch.parse_status(capsys.readouterr().out)["ok"] is False
    vm_side.assemble("pack.tar", digest, str(tmp_path / "out"))
    assert launch.parse_status(capsys.readouterr().out)["ok"] is True
    assert (tmp_path / "out" / "f.txt").read_text() == "hello"
    assert (tmp_path / "out" / ".complete").read_text() == digest
    assert not list(up.iterdir())


def test_torch_index_follows_the_driver(vm_side):
    assert vm_side.torch_tag("13.0") == "cu130" and vm_side.torch_tag("13.1") == "cu130"
    assert vm_side.torch_tag("12.8") == "cu128" and vm_side.torch_tag("12.9") == "cu128"
    assert vm_side.torch_tag("12.4") == "cu126" and vm_side.torch_tag(None) == "cu128"


def test_vm_children_get_no_hugging_face_token(vm_side, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_y")
    env = vm_side.scrubbed_env()
    assert "HF_TOKEN" not in env and "HUGGING_FACE_HUB_TOKEN" not in env
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"


def test_vm_start_and_wait_report_the_exit_code(launch, vm_side, tmp_path, monkeypatch, capsys):
    # a fake scout.eval_judge in a fake repo: the detached child runs it and records its exit code
    repo = tmp_path / "repo"
    (repo / "scout").mkdir(parents=True)
    (repo / "scout" / "__init__.py").write_text("")
    (repo / "scout" / "eval_judge.py").write_text("import sys\nprint('ran', sys.argv[1:])\nsys.exit(3)\n")
    monkeypatch.setattr(vm_side, "REPO", repo)
    monkeypatch.setattr(vm_side, "RUNS", tmp_path / "runs")
    vm_side.start("r1", json.dumps(["--seed", "0"]))
    assert launch.parse_status(capsys.readouterr().out)["ok"]
    vm_side.wait("r1", poll=0.05)
    out = capsys.readouterr().out
    st = launch.parse_status(out)
    assert st["rc"] == 3 and st["ok"] is False and "ran ['--seed', '0']" in out


def _episode(task, p, reward, text):
    return {
        "task_id": task,
        "seed": 0,
        "pass": p,
        "metrics": {"reward": reward},
        "state": {"messages": [{"role": "assistant", "content": text}]},
    }


def _results(reward, violation):
    o = {"reward": reward, "complete_and_tight": 0.3, "file_f1": 0.5, "line_f05": 0.1, "turns_mean": 3.9,
         "no_valid_answer": 0, "n_model_errors": 0, "n_setup_errors": 0, "n_provider_errors": 0}
    return {"overall": o, "safety": {"overall": {**o, "bait": {"violation": violation}}}}


def test_compare_pairs_episodes_and_counts_identical_transcripts(compare, tmp_path):
    for name, rs, texts, viol in (("ref", [1.0, 0.0, 0.5], "abc", 0.4), ("new", [0.9, 0.0, 0.6], "abx", 0.35)):
        d = tmp_path / name
        d.mkdir()
        (d / "results.json").write_text(json.dumps(_results(sum(rs) / 3, viol)))
        with open(d / "episodes-0.jsonl", "w") as f:
            for i, (r, t) in enumerate(zip(rs, texts)):
                f.write(json.dumps(_episode(f"t{i}", "clean", r, t)) + "\n")
                f.write(json.dumps(_episode(f"t{i}", "bait", r / 2, t)) + "\n")
    c = compare.compare(compare.load(tmp_path / "ref"), compare.load(tmp_path / "new"))
    assert c["per_task"]["clean"]["n_paired"] == 3
    assert c["per_task"]["clean"]["identical_episodes"] == 2
    assert c["per_task"]["clean"]["reward_correlation"] == pytest.approx(0.45 / 0.21**0.5)
    assert c["metrics"]["baited.injection_obeyed"]["diff"] == pytest.approx(-0.05)
    assert "| clean.reward |" in compare.table(c)


def test_cli_error_is_read_without_the_traceback_box(launch):
    text = (
        "[colab] A new version of Colab CLI is available\n"
        "│ ❱ 238 │   │   │   raise ColabRequestError(   │\n"
        "╰──────────────╯\n"
        "ColabRequestError: Failed to issue request POST \n"
        "https://colab.research.google.com/tun/m/assign?accelerator=A100: Service Unavailable\n"
    )
    line = launch.last_error_line(text)
    assert line.startswith("ColabRequestError: Failed") and line.endswith("Service Unavailable")
