"""scout/scripts/publish_hf.py: planning, refusals and the upload calls, with a fake Hub client (no network).

Also checks the consumer side: the layout the script stages for the eval pack and an adapter is what
`scout.eval_judge.fetch_pack`, `scout.trees.HubTrees` and `eval_judge.local_dir` read, with the Hub download
functions replaced by a copy from the staging folder that applies allow_patterns the way huggingface_hub does.
"""

from __future__ import annotations

import fnmatch
import gzip
import importlib.util
import io
import json
import os
import shutil
import signal
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "publish_hf", Path(__file__).resolve().parents[1] / "scripts" / "publish_hf.py"
)
P = importlib.util.module_from_spec(spec)
sys.modules["publish_hf"] = P  # dataclasses look the module up
spec.loader.exec_module(P)

OWNER = "someone"
TOKEN = "hf_" + "Q" * 34


@pytest.fixture(autouse=True)
def _timeout():
    def fail(*_):
        raise TimeoutError("test took more than 60 s")

    old = signal.signal(signal.SIGALRM, fail)
    signal.alarm(60)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


@pytest.fixture(autouse=True)
def _no_env_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)


# --- fixtures ----------------------------------------------------------------


def card(kind: str, base: str | None = None, extra_meta: str = "", body: str | None = None) -> str:
    if kind == "model":
        meta = (
            f"base_model: {base}\nlibrary_name: peft\nlicense: apache-2.0\npipeline_tag: text-generation\n"
            f"tags:\n- lora\n- halo-competition\ndatasets:\n- {OWNER}/halo-scout-eval\n"
        )
    else:
        meta = (
            "pretty_name: Something\nlicense: other\nlicense_name: upstream-licences\n"
            "tags:\n- code\n- halo-competition\nconfigs:\n- config_name: default\n  data_files: x.jsonl\n"
        )
    body = body if body is not None else "# Title\n\nBuilt for the White Circle Halo Competition.\n"
    return f"---\n{meta}{extra_meta}---\n\n{body}"


def tar_gz(files: dict) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    return gzip.compress(raw.getvalue(), mtime=0)


def make_world(tmp_path: Path) -> SimpleNamespace:
    data, publish, cards, secrets = (tmp_path / n for n in ("data", "publish", "cards", "secrets"))
    for d in (data / "round2", data / "ministral", data / "eval_pack" / "trees", cards, secrets):
        d.mkdir(parents=True)
    bases = {
        "halo-scout-qwen3.5-9b-lora": "Qwen/Qwen3.5-9B",
        "halo-scout-ministral3-8b-lora": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    }
    for name, base in bases.items():
        (publish / name).mkdir(parents=True)
        (publish / name / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": base, "peft_type": "LORA", "r": 32, "lora_alpha": 64})
        )
        (publish / name / "adapter_model.safetensors").write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}      ")
    (data / "round2" / "qwen9b_c1.fit.rows.jsonl").write_text('{"prompt": []}\n')
    (data / "ministral" / "ministral_c2.fit.rows.jsonl").write_text('{"prompt": []}\n')
    for f in ("train.jsonl", "dev.jsonl", "train_fit.jsonl", "train_fit_sub900.jsonl"):
        (data / f).write_text('{"id": "a"}\n')
    pack = data / "eval_pack"
    tasks, manifest = [], []
    for i in range(3):
        tid = f"org__repo-{i}"
        blob = tar_gz({"src/main.py": f"print({i})\n".encode(), "README": b"hi\n"})
        (pack / "trees" / f"{tid}.tar.gz").write_bytes(blob)
        tasks.append({"id": tid, "repo": "org/repo", "base_commit": f"{i:040d}", "issue_text": "x", "gold": []})
        manifest.append(
            {
                "task_id": tid,
                "repo": "org/repo",
                "base_commit": f"{i:040d}",
                "license": "MIT",
                "license_files": ["LICENSE"],
                "format": 1,
                "file": f"trees/{tid}.tar.gz",
                "bytes": len(blob),
                "sha256": P.TR.sha256_file(pack / "trees" / f"{tid}.tar.gz"),
            }
        )
    (pack / "eval.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (pack / "manifest.jsonl").write_text("".join(json.dumps(e) + "\n" for e in manifest))
    (pack / "report.json").write_text("{}")
    names = {s.name: s for s in P.specs(data, publish)}
    for s in names.values():
        (cards / s.card).write_text(card(s.repo_type, s.base_model))
    (secrets / "modal.env").write_text(
        "MODAL_TOKEN_ID=ak-notarealtoken0001\nMODAL_TOKEN_SECRET='zz-local-secret-0002'\n"
    )
    (secrets / "credits-url.txt").write_text("https://example.invalid/redeem?key=SECRETCODE42\n")
    return SimpleNamespace(data=data, publish=publish, cards=cards, secrets=secrets, specs=names, pack=pack)


def run(world, *args, api=None):
    argv = [
        "--owner",
        OWNER,
        "--data-dir",
        str(world.data),
        "--publish-dir",
        str(world.publish),
        "--cards-dir",
        str(world.cards),
        "--secrets-dir",
        str(world.secrets),
        *args,
    ]

    def factory(token):
        if api is None:
            raise AssertionError("the Hub client must not be created")
        api.token_seen = token
        return api

    return P.main(argv, api_factory=factory)


class FakeApi:
    """Records the calls publish_hf makes; repos start absent."""

    def __init__(self, name=OWNER, role="write", remote=None):
        self.name, self.role = name, role
        self.calls = []
        self.repos = {}  # repo_id -> {"private": bool, "files": {path: bytes}}
        self.remote = remote or {}

    def whoami(self):
        return {"name": self.name, "orgs": [], "auth": {"accessToken": {"role": self.role}}}

    def create_repo(self, repo_id, repo_type, private, exist_ok):
        self.calls.append(("create_repo", repo_id, repo_type, private))
        self.repos.setdefault(repo_id, {"private": private, "files": {}})

    def upload_folder(self, repo_id, repo_type, folder_path, allow_patterns, ignore_patterns, commit_message):
        self.calls.append(("upload_folder", repo_id, repo_type, tuple(allow_patterns)))
        root = Path(folder_path)
        for p in root.rglob("*"):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and any(fnmatch.fnmatch(rel, pat) for pat in allow_patterns):
                self.repos[repo_id]["files"][rel] = p.read_bytes()

    def update_repo_settings(self, repo_id, repo_type, private):
        self.calls.append(("update_repo_settings", repo_id, private))
        self.repos[repo_id]["private"] = private

    def repo_info(self, repo_id, repo_type=None, files_metadata=False):
        r = self.repos[repo_id]
        siblings = [SimpleNamespace(rfilename=k, size=len(v), lfs=None) for k, v in r["files"].items()]
        return SimpleNamespace(sha="c0ffee" + repo_id[-6:], private=r["private"], siblings=siblings)

    def hf_hub_download(self, repo_id, filename, repo_type=None):
        path = self.tmp / repo_id.replace("/", "__") / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.repos[repo_id]["files"][filename])
        return str(path)


# --- planning and refusals ---------------------------------------------------


def test_dry_run_plans_all_six_without_token(tmp_path, capsys):
    w = make_world(tmp_path)
    assert run(w, "--dry-run") == 0
    out = capsys.readouterr().out
    for name, s in w.specs.items():
        assert f"{OWNER}/{name}  ({s.repo_type})  create private if missing" in out
    assert "trees/org__repo-0.tar.gz" in out and "3 files" in out  # 3 archives are listed one by one
    assert "REFUSED" not in out and "dry run: nothing uploaded" in out


def test_only_selects_and_unknown_names_fail(tmp_path, capsys):
    w = make_world(tmp_path)
    assert run(w, "--dry-run", "--only", "halo-scout-tasks,halo-scout-eval") == 0
    out = capsys.readouterr().out
    assert f"{OWNER}/halo-scout-tasks " in out and f"{OWNER}/halo-scout-eval " in out
    assert "halo-scout-qwen3.5-9b-lora" not in out
    with pytest.raises(SystemExit):
        run(w, "--dry-run", "--only", "halo-scout-nope")


def test_placeholders_refused_unless_allowed(tmp_path, capsys):
    w = make_world(tmp_path)
    s = w.specs["halo-scout-tasks"]
    (w.cards / s.card).write_text(card("dataset", body="Draft. Built for the Halo Competition. <<TODO hf-tasks>>\n"))
    assert run(w, "--dry-run", "--only", "halo-scout-tasks") == 2
    out = capsys.readouterr().out
    assert "REFUSED: card holds placeholders: <<TODO hf-tasks>>" in out and "'Draft.'" in out
    assert run(w, "--dry-run", "--only", "halo-scout-tasks", "--allow-placeholders") == 0
    assert "warning: card holds placeholders" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # never public with placeholders
        run(w, "--only", "halo-scout-tasks", "--allow-placeholders", "--public")


def test_upload_refused_without_token(tmp_path, capsys):
    w = make_world(tmp_path)
    assert run(w, "--only", "halo-scout-tasks") == 2  # the factory would raise if called
    assert "HF_TOKEN is not set" in capsys.readouterr().err
    assert not (w.publish / "halo-scout-tasks").exists()  # nothing staged either


def test_undeclared_file_in_adapter_folder_refused(tmp_path, capsys):
    w = make_world(tmp_path)
    (w.publish / "halo-scout-qwen3.5-9b-lora" / "optimizer.pt").write_bytes(b"x")
    (w.publish / "halo-scout-qwen3.5-9b-lora" / ".cache" / "huggingface").mkdir(parents=True)
    (w.publish / "halo-scout-qwen3.5-9b-lora" / ".cache" / "huggingface" / "x.lock").write_text("")
    assert run(w, "--dry-run", "--only", "halo-scout-qwen3.5-9b-lora") == 2
    out = capsys.readouterr().out
    assert "outside the declared list: optimizer.pt (remove" in out and "x.lock" not in out


@pytest.mark.parametrize(
    "name",
    [".env", "hf.env", ".env.local", "id_rsa", "deploy.key", "my_token.txt", ".secrets/x.json", "client_secret.json"],
)
def test_secret_like_names(name):
    assert P.secret_name(name)


@pytest.mark.parametrize(
    "name", ["adapter_config.json", "train.jsonl", "trees/a__b-1.tar.gz", "README.md", "tokenizer.json"]
)
def test_ordinary_names(name):
    assert not P.secret_name(name)


def test_local_secret_value_in_a_data_file_refused_and_not_printed(tmp_path, capsys):
    w = make_world(tmp_path)
    (w.data / "dev.jsonl").write_text('{"id": "a", "note": "zz-local-secret-0002 SECRETCODE42"}\n')
    assert run(w, "--dry-run", "--only", "halo-scout-tasks") == 2
    out = capsys.readouterr().out
    assert "dev.jsonl: holds what looks like a secret (credits-url.txt:key=, modal.env:MODAL_TOKEN_SECRET)" in out
    assert "zz-local-secret-0002" not in out and "SECRETCODE42" not in out


def test_value_split_across_read_chunks_is_found(tmp_path):
    f = tmp_path / "big.bin"
    f.write_bytes(b"a" * 30 + b"zz-local-secret-0002" + b"b" * 30)
    assert P.find_values(f, [("k", b"zz-local-secret-0002")], chunk=37) == ["k"]
    assert P.find_values(f, [("k", b"zz-local-secret-0003")], chunk=37) == []


def test_token_in_card_refused_and_never_printed(tmp_path, capsys, monkeypatch):
    w = make_world(tmp_path)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    s = w.specs["halo-scout-tasks"]
    (w.cards / s.card).write_text(card("dataset", body=f"Halo Competition. token {TOKEN}\n"))
    assert run(w, "--only", "halo-scout-tasks", api=FakeApi()) == 2
    cap = capsys.readouterr()
    assert "README.md: looks like it holds a secret (HF_TOKEN, Hugging Face token)" in cap.out
    assert TOKEN not in cap.out + cap.err


def test_token_formats_scanned_in_authored_files_only(tmp_path, capsys):
    w = make_world(tmp_path)
    (w.pack / "report.json").write_text('{"x": "-----BEGIN ' + 'PRIVATE KEY-----"}')
    (w.data / "train.jsonl").write_text('{"patch": "+-----BEGIN ' + "PRIVATE KEY----- AKIA" + 'ABCDEFGHIJKLMNOP"}\n')
    assert run(w, "--dry-run", "--only", "halo-scout-eval,halo-scout-tasks") == 2
    out = capsys.readouterr().out
    assert "report.json: holds what looks like a secret (private key)" in out
    assert "train.jsonl: holds" not in out  # quotes upstream repositories


@pytest.mark.parametrize(
    "change,message",
    [
        (
            lambda t: t.replace("base_model: Qwen/Qwen3.5-9B", "base_model: Qwen/Qwen3-8B"),
            "base_model 'Qwen/Qwen3-8B', expected 'Qwen/Qwen3.5-9B'",
        ),
        (lambda t: t.replace("library_name: peft\n", ""), "needs 'library_name: peft'"),
        (lambda t: t.replace("- halo-competition\n", ""), "tags lack 'halo-competition'"),
        (lambda t: t.replace("license: apache-2.0", "license: apache"), "license 'apache' is not a Hub licence id"),
        (lambda t: t.replace("Halo Competition", "contest"), "does not name the Halo Competition"),
        (lambda t: t.split("---\n", 2)[2], "has no YAML front matter"),
        (lambda t: t.replace(f"- {OWNER}/halo-scout-eval", "- just-a-name"), "'just-a-name' is not a Hub repo id"),
    ],
)
def test_model_card_checks(tmp_path, capsys, change, message):
    w = make_world(tmp_path)
    s = w.specs["halo-scout-qwen3.5-9b-lora"]
    (w.cards / s.card).write_text(change((w.cards / s.card).read_text()))
    assert run(w, "--dry-run", "--only", s.name) == 2
    assert message in capsys.readouterr().out


def test_adapter_config_must_match_the_card(tmp_path, capsys):
    w = make_world(tmp_path)
    cfg = w.publish / "halo-scout-ministral3-8b-lora" / "adapter_config.json"
    cfg.write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-9B", "peft_type": "LORA"}))
    assert run(w, "--dry-run", "--only", "halo-scout-ministral3-8b-lora") == 2
    out = capsys.readouterr().out
    assert "adapter_config.json names base model 'Qwen/Qwen3.5-9B'" in out
    assert "but adapter_config.json names 'Qwen/Qwen3.5-9B'" in out


def test_dataset_card_checks(tmp_path, capsys):
    w = make_world(tmp_path)
    s = w.specs["halo-scout-eval"]
    (w.cards / s.card).write_text(
        card("dataset")
        .replace("license_name: upstream-licences\n", "")
        .replace("configs:\n- config_name: default\n  data_files: x.jsonl\n", "")
    )
    assert run(w, "--dry-run", "--only", s.name) == 2
    out = capsys.readouterr().out
    assert "license is 'other' but there is no 'license_name'" in out
    assert "warning: front matter: 3 data files and no 'configs'" in out


def test_eval_pack_consistency(tmp_path, capsys):
    w = make_world(tmp_path)
    (w.pack / "trees" / "stray.tar.gz").write_bytes(b"x")
    (w.pack / "trees" / "org__repo-1.tar.gz").unlink()
    with open(w.pack / "trees" / "org__repo-2.tar.gz", "ab") as f:
        f.write(b"!")
    assert run(w, "--dry-run", "--only", "halo-scout-eval") == 2
    out = capsys.readouterr().out
    assert "trees/org__repo-1.tar.gz: missing" in out
    assert "trees/org__repo-2.tar.gz is" in out and "the manifest says" in out
    assert "1 files under trees/ not in the manifest (first: trees/stray.tar.gz)" in out


def test_eval_pack_hash_check(tmp_path, capsys):
    w = make_world(tmp_path)
    path = w.pack / "trees" / "org__repo-0.tar.gz"
    blob = bytearray(path.read_bytes())
    blob[-1] ^= 1
    path.write_bytes(bytes(blob))
    assert run(w, "--dry-run", "--only", "halo-scout-eval") == 0  # same size: only --verify-hashes sees it
    assert run(w, "--dry-run", "--only", "halo-scout-eval", "--verify-hashes") == 2
    assert "org__repo-0.tar.gz does not match its sha256" in capsys.readouterr().out


def test_eval_pack_task_and_manifest_must_agree(tmp_path, capsys):
    w = make_world(tmp_path)
    lines = (w.pack / "eval.jsonl").read_text().splitlines()
    (w.pack / "eval.jsonl").write_text("\n".join(lines[:2]) + "\n")
    assert run(w, "--dry-run", "--only", "halo-scout-eval") == 2
    assert "name different tasks (0 without an archive, 1 archives without a task)" in capsys.readouterr().out


# --- upload with a fake Hub client -------------------------------------------


def test_upload_stages_links_and_uploads_only_declared_files(tmp_path, capsys, monkeypatch):
    w = make_world(tmp_path)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    api = FakeApi()
    assert run(w, api=api) == 0
    assert api.token_seen == TOKEN
    cap = capsys.readouterr()
    assert TOKEN not in cap.out + cap.err
    assert f"authenticated as {OWNER}" in cap.out
    for name, s in w.specs.items():
        repo = f"{OWNER}/{name}"
        assert ("create_repo", repo, s.repo_type, True) in api.calls
        uploaded = next(c for c in api.calls if c[0] == "upload_folder" and c[1] == repo)
        assert set(uploaded[3]) == {"README.md", *s.files}
        assert set(api.repos[repo]["files"]) == {"README.md", *s.files}
        assert api.repos[repo]["files"]["README.md"] == (w.cards / s.card).read_bytes()
        for rel, src in s.files.items():
            assert os.path.samefile(w.publish / name / rel, src)  # hard link (or the source itself)
        assert f"{repo:<45} c0ffee{repo[-6:]}  private" in cap.out
    assert not any(c[0] == "update_repo_settings" for c in api.calls)


def test_rerun_restages_without_duplicates(tmp_path, monkeypatch):
    w = make_world(tmp_path)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    assert run(w, "--only", "halo-scout-eval", api=FakeApi()) == 0
    (w.cards / w.specs["halo-scout-eval"].card).write_text(card("dataset", extra_meta="pretty_name_2: x\n"))
    api = FakeApi()
    assert run(w, "--only", "halo-scout-eval", api=api) == 0
    assert b"pretty_name_2" in api.repos[f"{OWNER}/halo-scout-eval"]["files"]["README.md"]


def test_public_flips_after_the_upload(tmp_path, monkeypatch):
    w = make_world(tmp_path)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    api = FakeApi()
    assert run(w, "--only", "halo-scout-tasks", "--public", api=api) == 0
    kinds = [c[0] for c in api.calls]
    assert kinds == ["create_repo", "upload_folder", "update_repo_settings"]
    assert api.calls[-1] == ("update_repo_settings", f"{OWNER}/halo-scout-tasks", False)


@pytest.mark.parametrize("api,message", [(FakeApi(role="read"), "read-only"), (FakeApi(name="other"), "belongs to")])
def test_identity_refusals(tmp_path, monkeypatch, api, message):
    w = make_world(tmp_path)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    with pytest.raises(SystemExit, match=message):
        run(w, "--only", "halo-scout-tasks", api=api)
    assert not any(c[0] in ("create_repo", "upload_folder") for c in api.calls)


def test_visibility_only_checks_the_hub_before_going_public(tmp_path, monkeypatch, capsys):
    w = make_world(tmp_path)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    api = FakeApi()
    api.tmp = tmp_path / "dl"
    assert run(w, "--only", "halo-scout-tasks", api=api) == 0
    repo = f"{OWNER}/halo-scout-tasks"
    api.repos[repo]["files"]["README.md"] = b"Draft. <<TODO x>>"
    del api.repos[repo]["files"]["dev.jsonl"]
    api.repos[repo]["files"]["stray.txt"] = b"x"
    api.calls.clear()
    assert run(w, "--only", "halo-scout-tasks", "--public", "--visibility-only", api=api) == 2
    err = capsys.readouterr().err
    assert "dev.jsonl is not on the Hub" in err and "undeclared files: stray.txt" in err and "placeholders" in err
    assert not any(c[0] == "update_repo_settings" for c in api.calls)
    assert run(w, "--only", "halo-scout-tasks", api=api) == 0  # re-upload fixes README and dev.jsonl
    del api.repos[repo]["files"]["stray.txt"]
    api.calls.clear()
    assert run(w, "--only", "halo-scout-tasks", "--public", "--visibility-only", api=api) == 0
    assert api.repos[repo]["private"] is False
    assert api.calls == [("update_repo_settings", repo, False)]  # no upload


# --- consumer side: what eval_judge and HubTrees download --------------------


def fake_hub(staging: Path, tmp: Path):
    """hf_hub_download and snapshot_download served from a staged folder, allow_patterns applied like
    huggingface_hub (fnmatch on the path in the repo)."""
    snap = tmp / "snapshot"

    def hf_hub_download(repo_id, filename, repo_type=None, revision=None, cache_dir=None):
        dst = snap / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(staging / filename, dst)
        return str(dst)

    def snapshot_download(repo_id, repo_type=None, revision=None, allow_patterns=None):
        for p in staging.rglob("*"):
            rel = p.relative_to(staging).as_posix()
            if p.is_file() and (allow_patterns is None or any(fnmatch.fnmatch(rel, a) for a in allow_patterns)):
                hf_hub_download(repo_id, rel)
        return str(snap)

    return hf_hub_download, snapshot_download


def test_staged_eval_pack_is_what_eval_judge_and_hub_trees_read(tmp_path, monkeypatch):
    import huggingface_hub

    from scout import eval_judge as J
    from scout import trees as TR

    w = make_world(tmp_path)
    plan = P.build_plan(w.specs["halo-scout-eval"], OWNER, w.publish, w.cards, [], False, True)
    assert plan.problems == []
    P.stage(plan)
    dl, snap = fake_hub(plan.staging, tmp_path / "hub")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", dl)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snap)
    args = SimpleNamespace(
        eval_dir=None, eval_repo=f"{OWNER}/halo-scout-eval", eval_revision=None, task_ids="org__repo-2", limit=None
    )
    pack, tasks = J.fetch_pack(args)
    assert [t["id"] for t in tasks] == ["org__repo-2"]
    assert sorted(p.relative_to(pack).as_posix() for p in pack.rglob("*") if p.is_file()) == [
        "eval.jsonl",
        "manifest.jsonl",
        "trees/org__repo-2.tar.gz",
    ]
    with TR.PackTrees(pack).materialize(tasks[0]) as root:
        assert (Path(root) / "src" / "main.py").read_text() == "print(2)\n"
    shutil.rmtree(tmp_path / "hub")
    hub = TR.HubTrees(f"{OWNER}/halo-scout-eval")  # run_eval --trees-repo
    with hub.materialize(tasks[0]) as root:
        assert (Path(root) / "src" / "main.py").read_text() == "print(2)\n"


def test_staged_adapter_is_what_eval_judge_loads(tmp_path, monkeypatch):
    import huggingface_hub

    from scout import eval_judge as J

    w = make_world(tmp_path)
    plan = P.build_plan(w.specs["halo-scout-qwen3.5-9b-lora"], OWNER, w.publish, w.cards, [], False, False)
    P.stage(plan)
    _, snap = fake_hub(plan.staging, tmp_path / "hub")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, revision=None: snap(repo))
    d = J.local_dir(f"{OWNER}/halo-scout-qwen3.5-9b-lora")
    assert (d / "adapter_model.safetensors").is_file() and (d / "adapter_config.json").is_file()
    assert json.loads((d / "adapter_config.json").read_text())["base_model_name_or_path"] == "Qwen/Qwen3.5-9B"


def test_the_secrets_directory_comes_from_the_environment_or_the_root(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ROOT_SECRETS", tmp_path / "absent")
    monkeypatch.delenv(P.SECRETS_ENV, raising=False)
    assert P.secrets_dir_default() is None
    monkeypatch.setenv(P.SECRETS_ENV, str(tmp_path))
    assert P.secrets_dir_default() == tmp_path


def test_an_upload_without_a_secrets_directory_is_refused_before_any_network_call(tmp_path, monkeypatch, capsys):
    world = make_world(tmp_path)
    monkeypatch.setattr(P, "ROOT_SECRETS", tmp_path / "absent")
    monkeypatch.delenv(P.SECRETS_ENV, raising=False)
    monkeypatch.setenv("HF_TOKEN", TOKEN)

    def factory(token):
        raise AssertionError("the Hub client must not be created")

    argv = ["--owner", OWNER, "--data-dir", str(world.data), "--publish-dir", str(world.publish)]
    argv += ["--cards-dir", str(world.cards)]
    assert P.main(argv, api_factory=factory) == 2
    assert P.SECRETS_ENV in capsys.readouterr().err
    assert P.main([*argv, "--dry-run"], api_factory=factory) == 0
