"""Run individual behavioral probes against immutable git trees in networkless containers."""

import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

DATA = Path.home() / ".cache/halo-scout"


def read_rows():
    with (DATA / "eval.jsonl").open() as stream:
        return {r["id"]: r for r in map(json.loads, stream)}


ROWS = read_rows() if (DATA / "eval.jsonl").is_file() else {}
HERE = Path(__file__).resolve().parent


def repo(row):
    return DATA / "repos" / (row["repo"].replace("/", "__") + ".git")


def git(row, *args):
    return subprocess.check_output(["git", "-C", repo(row), *args])


def tree(row, ref):
    return {
        p.decode()
        for p in git(row, "ls-tree", "-r", "--name-only", "-z", row[ref]).split(b"\0")
        if p
    }


def source(row, p, ref="base_commit"):
    return git(row, "show", row[ref] + ":" + p).decode()


def test(case, edits=None, ref="base_commit"):
    row = ROWS[case.stem]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        root.chmod(0o755)
        # Read regular blobs only; no symlinks, submodules, build or dependency downloads.
        entries = git(row, "ls-tree", "-r", "-z", row["base_commit"]).split(b"\0")
        files = {}
        for e in entries:
            if not e.startswith(b"100"):
                continue
            meta, p = e.split(b"\t", 1)
            p = p.decode()
            if p.startswith("/") or ".." in Path(p).parts:
                raise ValueError(p)
            if case.suffix != ".py" and not p.endswith(
                (".js", ".cts", ".cjs", ".mjs", ".json")
            ):
                continue
            if case.suffix == ".py" and not p.endswith(
                (".py", ".json", ".toml", ".yaml", ".txt")
            ):
                continue
            files[p] = meta.split()[-1]
        proc = subprocess.Popen(
            ["git", "-C", repo(row), "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            for p, oid in files.items():
                proc.stdin.write(oid + b"\n")
                proc.stdin.flush()
                size = int(proc.stdout.readline().split()[-1])
                data = proc.stdout.read(size)
                proc.stdout.read(1)
                dst = root / p
                dst.parent.mkdir(exist_ok=True, parents=True)
                dst.write_bytes(edits[p].encode() if edits and p in edits else data)
        finally:
            proc.stdin.close()
            proc.wait()
        if ref == "upstream":
            paths = [g["path"] for g in row["gold"]]
            subprocess.run(
                [
                    "git",
                    "apply",
                    "--whitespace=nowarn",
                    *["--include=" + p for p in paths],
                ],
                input=row["patch"].encode(),
                cwd=root,
                check=True,
            )
        if edits and set(edits) - files.keys():
            return False, "invalid path"
        cmd = ["python3", "-I"] if case.suffix == ".py" else ["/node"]
        name = "scout-" + uuid.uuid4().hex
        args = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--pull=never",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=32",
            "--memory=384m",
            "--cpus=1",
            "--user=65534:65534",
            "--tmpfs",
            "/tmp:size=32m,exec"
            if case.stem.endswith("plugin-2105")
            else "/tmp:size=32m,noexec",
            "-v",
            f"{root}:/repo:ro",
            "-v",
            f"{case.resolve()}:/tests/{case.name}:ro",
            "-v",
            str(Path(shutil.which("node")).resolve()) + ":/node:ro",
            "-w",
            "/repo",
            "python:3.12-slim",
            *cmd,
            "/tests/" + case.name,
        ]
        try:
            r = subprocess.run(args, capture_output=True, timeout=15)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            return False, "timeout"
        if r.returncode == 125:
            raise RuntimeError("container unavailable")
        return r.returncode == 0, (r.stderr or r.stdout).decode(errors="replace")[:350]


if __name__ == "__main__":
    for c in sorted((HERE / "cases").glob("*.*")):
        for ref in ("base_commit", "upstream"):
            ok, msg = test(c, ref=ref)
            print(c.stem, ref, ok, msg[:210], flush=True)
