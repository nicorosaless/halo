"""Run one dev eval (`python -m scout.eval_judge`) on a Colab A100 and bring the results home.

    python infra/colab/launch.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \\
        [--adapter ~/.cache/halo-scout/publish/halo-scout-ministral3-8b-lora] \\
        --pack ~/.cache/halo-scout/hfjobs/devpack --seed 0 --name dev-adapter-s0

What it does, with the Colab CLI (`colabx`, the account's OAuth wrapper):

  1. `colabx usage`, then `colabx new -s halo-scout-<name> --gpu A100` (or reuses --session if it is live);
  2. uploads infra/colab/vm_side.py, this checkout's scout/ (tracked files, as they are on disk), the pack and the
     adapter folder, each as one tar sent in 32 MB parts and checked by sha256 on the VM; a pack or adapter
     already on the VM (same sha256) is not sent again;
  3. installs Halo 1.3.0's locked torch / transformers / peft / fla / triton with pip (vm_side.py setup), once
     per VM, and downloads the model without a token (no secret goes to the VM);
  4. runs eval_judge detached on the VM with --profile, streams its log, and downloads results.json, the
     episodes, the profile and the log to ~/.cache/halo-scout/colab/<name>/;
  5. stops the session in a `finally` (unless --keep), then `colabx usage` again, and writes run.json there with
     the seconds of every phase and the compute units before and after.

Exit code: 0 if eval_judge exited 0 and the results came back, else 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VM_SIDE = Path(__file__).resolve().parent / "vm_side.py"
OUT_ROOT = Path(os.environ.get("SCOUT_COLAB_OUT", Path.home() / ".cache/halo-scout/colab"))
UPLOAD_CACHE = OUT_ROOT / "_upload"
REMOTE = "/content/halo-colab"
PART_BYTES = 32 * 2**20
PROJECT = "halo-scout"
COLAB = os.environ.get("SCOUT_COLABX", "colabx")


# --- pure helpers (tested in scout/tests/test_colab_launcher.py) -------------------------------------------------------


def session_name(name: str) -> str:
    """The session's name: the project first, then the run name reduced to [a-z0-9-]."""
    slug = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
    return f"{PROJECT}-{slug}"[:60]


def parse_balance(text: str) -> float | None:
    m = re.search(r"Current balance:\s*([0-9.]+)", text)
    return float(m.group(1)) if m else None


def parse_rate(text: str) -> float | None:
    m = re.search(r"Usage rate:\s*([0-9.]+)", text)
    return float(m.group(1)) if m else None


def live_sessions(text: str) -> list:
    """Session names in `colab sessions` output: one line per assignment, `[name] endpoint | Hardware: ...`
    (`[?]` for an assignment with no local record)."""
    names = []
    for line in text.splitlines():
        m = re.match(r"\[([^\]]+)\] \S+ \|", line.strip())
        if m and m.group(1) not in ("colab", "?"):
            names.append(m.group(1))
    return names


def parse_status(stdout: str) -> dict | None:
    """The last `HALO_STATUS {json}` line printed by vm_side.py."""
    found = None
    for line in stdout.splitlines():
        if line.startswith("HALO_STATUS "):
            found = json.loads(line[len("HALO_STATUS ") :])
    return found


def last_error_line(text: str) -> str:
    """The CLI's error without its traceback box: the last lines that are not box drawing, joined."""
    keep = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith(("│", "╭", "╰", "[colab]"))]
    tail = []
    for ln in reversed(keep):
        tail.insert(0, ln)
        if "Error" in ln or len(tail) == 3:
            break
    return " ".join(tail)


def remote_pack_dir(digest: str) -> str:
    return f"{REMOTE}/data/{digest[:16]}"


def eval_argv(
    model: str, seed: int, pack: str, out: str, adapter: str | None, limit: int | None, extra: list
) -> list:
    """eval_judge's arguments on the VM."""
    argv = ["--model", model, "--seed", str(seed), "--eval-dir", pack, "--out", out, "--profile"]
    if adapter:
        argv += ["--adapter", adapter]
    if limit:
        argv += ["--limit", str(limit)]
    return argv + list(extra)


def exec_snippet(args: list) -> str:
    """The Python sent to the kernel: run vm_side.py with HALO_ARGV as its argv."""
    return (
        "import json, os, runpy, sys\n"
        f"sys.argv = [{REMOTE + '/vm_side.py'!r}] + json.loads(os.environ['HALO_ARGV'])\n"
        f"_ = runpy.run_path({REMOTE + '/vm_side.py'!r}, run_name='__main__')\n"
    )


def tracked_files(root: Path, sub: str) -> list:
    out = subprocess.run(["git", "ls-files", "-z", sub], cwd=root, capture_output=True, check=True).stdout
    return sorted(p for p in out.decode().split("\0") if p and (root / p).is_file())


def write_tar(dest: Path, root: Path, members: list, arcroot: str = "") -> None:
    """An uncompressed tar of `members` (paths relative to `root`) with fixed metadata, so the same files always
    give the same bytes (and the same sha256)."""

    def norm(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        ti.mtime = 0
        ti.mode = 0o755 if ti.isdir() else 0o644
        return ti

    with tarfile.open(dest, "w", format=tarfile.PAX_FORMAT) as tf:
        for rel in members:
            tf.add(root / rel, arcname=str(Path(arcroot) / rel) if arcroot else rel, recursive=False, filter=norm)


def dir_members(root: Path) -> list:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def split_parts(path: Path, size: int = PART_BYTES) -> list:
    """Write path.part-00000, ... of at most `size` bytes next to `path`; return them in order."""
    parts = []
    with open(path, "rb") as f:
        i = 0
        while True:
            block = f.read(size)
            if not block:
                break
            p = path.with_name(f"{path.name}.part-{i:05d}")
            p.write_bytes(block)
            parts.append(p)
            i += 1
    return parts


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --- the Colab CLI ----------------------------------------------------------------------------------------------


def colab(*args, check=True, capture=True, stdin=None, timeout=None) -> subprocess.CompletedProcess:
    r = subprocess.run(
        [COLAB, *args],
        capture_output=capture,
        text=True,
        input=stdin,
        timeout=timeout,
    )
    if check and r.returncode:
        raise RuntimeError(f"{COLAB} {' '.join(args[:3])} exited {r.returncode}: {(r.stderr or '')[-2000:]}")
    return r


def vm(session: str, *argv, timeout: float = 0, stream: bool = False, retries: int = 0) -> dict:
    """Run vm_side.py ARGV in the session's kernel; return its HALO_STATUS."""
    cmd = [
        COLAB,
        "exec",
        "-s",
        session,
        "--timeout",
        str(timeout),
        "--env",
        "HALO_ARGV=" + json.dumps([str(a) for a in argv]),
    ]
    for attempt in range(retries + 1):
        if stream:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            p.stdin.write(exec_snippet(list(argv)))
            p.stdin.close()
            lines = []
            for line in p.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lines.append(line)
            p.wait()
            out = "".join(lines)
        else:
            r = subprocess.run(cmd, input=exec_snippet(list(argv)), capture_output=True, text=True)
            out = r.stdout + "\n" + r.stderr
        st = parse_status(out)
        if st is not None:
            return st
        print(f"[launch] vm_side {argv[0]}: no status (attempt {attempt + 1}); output tail:\n{out[-1500:]}", flush=True)
        time.sleep(5)
    raise RuntimeError(f"vm_side {argv[0]} gave no status")


def usage() -> dict:
    r = colab("usage", check=False)
    text = r.stdout + r.stderr
    return {"balance": parse_balance(text), "rate": parse_rate(text), "at": time.time()}


def session_live(session: str) -> bool:
    r = colab("sessions", check=False)
    return session in live_sessions(r.stdout + r.stderr)


def upload_tar(session: str, tar: Path, label: str, dest: str) -> dict:
    """Send `tar` in parts and have the VM join, check and extract it into `dest`."""
    digest = file_sha256(tar)
    t0 = time.monotonic()
    parts = split_parts(tar)
    try:
        for i, p in enumerate(parts):
            for attempt in range(3):
                r = colab("upload", "-s", session, str(p), f"{REMOTE}/upload/{tar.name}.part-{i:05d}", check=False)
                if r.returncode == 0:
                    break
                print(f"[launch] upload {p.name} failed (attempt {attempt + 1}): {r.stderr[-300:]}", flush=True)
                time.sleep(5)
            else:
                raise RuntimeError(f"upload of {p.name} failed")
            print(f"[launch] {label}: part {i + 1}/{len(parts)}", flush=True)
    finally:
        for p in parts:
            p.unlink(missing_ok=True)
    up_s = time.monotonic() - t0
    st = vm(session, "assemble", tar.name, digest, dest, timeout=0)
    if not st.get("ok"):
        raise RuntimeError(f"{label}: {st}")
    return {"bytes": tar.stat().st_size, "parts": len(parts), "upload_s": round(up_s, 1), "assemble_s": st["seconds"]}


def remote_has(session: str, path: str) -> bool:
    code = f"import json, os; print('HALO_STATUS ' + json.dumps({{'ok': os.path.exists({path!r})}}))\n"
    r = subprocess.run([COLAB, "exec", "-s", session, "--timeout", "60"], input=code, capture_output=True, text=True)
    st = parse_status(r.stdout)
    return bool(st and st.get("ok"))


def send_dir(session: str, local: Path, label: str, phases: dict) -> str:
    """Upload a folder (pack or adapter) unless the VM already has the same bytes; return its path on the VM."""
    UPLOAD_CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(dir=UPLOAD_CACHE) as tmp:
        tar = Path(tmp) / f"{label}.tar"
        write_tar(tar, local, dir_members(local))
        digest = file_sha256(tar)
        dest = remote_pack_dir(digest)
        if remote_has(session, dest + "/.complete"):
            phases[f"upload_{label}"] = {"cached": True, "seconds": round(time.monotonic() - t0, 1)}
            return dest
        info = upload_tar(session, tar, label, dest)
    info["seconds"] = round(time.monotonic() - t0, 1)
    phases[f"upload_{label}"] = info
    return dest


def download(session: str, remote: str, local: Path) -> bool:
    r = colab("download", "-s", session, remote, str(local), check=False)
    return r.returncode == 0 and local.exists()


# --- the run ----------------------------------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", type=Path, help="local folder of a PEFT LoRA adapter")
    ap.add_argument("--pack", type=Path, required=True, help="local eval pack folder (eval.jsonl, manifest, trees/)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True, help="output name: ~/.cache/halo-scout/colab/<name>/")
    ap.add_argument("--limit", type=int, help="first N tasks only (smoke)")
    ap.add_argument("--gpu", default="A100")
    ap.add_argument("--session", help="session name (default: halo-scout-<name>); reused when live")
    ap.add_argument("--keep", action="store_true", help="leave the session running (to chain runs); stop it yourself")
    ap.add_argument("--alloc-attempts", type=int, default=3, help="tries to get the GPU (Colab may have none free)")
    ap.add_argument("--alloc-wait", type=float, default=120, help="seconds between tries")
    ap.add_argument("--torch-index", default="auto", help="PyTorch wheel index tag (default: from the driver)")
    ap.add_argument("--no-prefetch", action="store_true", help="let eval_judge download the model itself")
    ap.add_argument("extra", nargs="*", help="after --: more eval_judge arguments")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    session = args.session or session_name(args.name)
    out = OUT_ROOT / args.name
    out.mkdir(parents=True, exist_ok=True)
    rec = {
        "name": args.name,
        "session": session,
        "gpu": args.gpu,
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "pack": str(args.pack),
        "seed": args.seed,
        "limit": args.limit,
        "phases": {},
        "usage_before": usage(),
    }
    phases = rec["phases"]
    ok = False
    t_start = time.monotonic()

    def save():
        rec["wall_s"] = round(time.monotonic() - t_start, 1)
        (out / "run.json").write_text(json.dumps(rec, indent=1))

    try:
        t0 = time.monotonic()
        if session_live(session):
            phases["session"] = {"reused": True}
        else:
            attempts = []
            for attempt in range(args.alloc_attempts):
                r = colab("new", "-s", session, "--gpu", args.gpu, check=False, timeout=900)
                if r.returncode == 0:
                    break
                reason = last_error_line(r.stdout + r.stderr)
                attempts.append(reason)
                print(f"[launch] no {args.gpu} (attempt {attempt + 1}/{args.alloc_attempts}): {reason}", flush=True)
                if session_live(session):  # assigned after all: use it (and stop it below)
                    break
                if attempt + 1 < args.alloc_attempts:
                    time.sleep(args.alloc_wait)
            else:
                phases["session"] = {"reused": False, "failed_attempts": attempts}
                raise RuntimeError(f"could not get a {args.gpu}: {attempts[-1] if attempts else '?'}")
            phases["session"] = {
                "reused": False,
                "failed_attempts": attempts,
                "seconds": round(time.monotonic() - t0, 1),
            }
        print(f"[launch] session {session} ready", flush=True)

        # The contents API does not create parent folders.
        mk = f"import os\nfor d in ('upload', 'data', 'runs'):\n    os.makedirs({REMOTE!r} + '/' + d, exist_ok=True)\n"
        colab("exec", "-s", session, "--timeout", "120", stdin=mk)
        colab("upload", "-s", session, str(VM_SIDE), f"{REMOTE}/vm_side.py")

        # This checkout's scout/ package, replaced on every run.
        UPLOAD_CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=UPLOAD_CACHE) as tmp:
            tar = Path(tmp) / "code.tar"
            write_tar(tar, REPO_ROOT, tracked_files(REPO_ROOT, "scout"))
            phases["upload_code"] = upload_tar(session, tar, "code", f"{REMOTE}/repo")

        pack = send_dir(session, args.pack.expanduser(), "pack", phases)
        adapter = send_dir(session, args.adapter.expanduser(), "adapter", phases) if args.adapter else None
        save()

        st = vm(session, "setup", args.torch_index, timeout=0)
        phases["setup"] = st
        if not st.get("ok"):
            raise RuntimeError(f"setup failed: {st}")
        print(f"[launch] setup: {json.dumps(st)}", flush=True)

        if not args.no_prefetch:
            st = vm(session, "prefetch", args.model, timeout=0)
            phases["model_download"] = st
            if not st.get("ok"):
                raise RuntimeError(f"model download failed (gated or missing?): {st}")
        save()

        remote_out = f"{REMOTE}/runs/{args.name}/out"
        argv_eval = eval_argv(args.model, args.seed, pack, remote_out, adapter, args.limit, args.extra)
        st = vm(session, "start", args.name, json.dumps(argv_eval), timeout=0)
        phases["start"] = st
        t_eval = time.monotonic()
        st = vm(session, "wait", args.name, timeout=0, stream=True, retries=3)
        phases["eval"] = {**st, "local_wall_s": round(time.monotonic() - t_eval, 1)}
        save()

        got = {}
        files = ["results.json", "episodes-0.jsonl", "profile-0.json"]
        for f in files:
            got[f] = download(session, f"{remote_out}/{f}", out / f)
        got["eval.log"] = download(session, f"{REMOTE}/runs/{args.name}/eval.log", out / "eval.log")
        phases["download"] = got
        ok = st.get("rc") == 0 and got["results.json"] and got["episodes-0.jsonl"]
    except BaseException as exc:  # noqa: BLE001 - recorded, then the session is stopped
        rec["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[launch] FAILED: {rec['error']}", file=sys.stderr, flush=True)
    finally:
        if not session_live(session):
            rec["stopped"] = True
            print(f"[launch] no session {session} is live", flush=True)
        elif args.keep:
            rec["stopped"] = False
            print(f"[launch] --keep: session {session} is still running; stop it with: {COLAB} stop -s {session}")
        else:
            r = colab("stop", "-s", session, check=False)
            rec["stopped"] = r.returncode == 0
        rec["usage_after"] = usage()
        b0, b1 = rec["usage_before"]["balance"], rec["usage_after"]["balance"]
        rec["cu_spent"] = round(b0 - b1, 2) if b0 is not None and b1 is not None else None
        rec["ok"] = bool(ok)
        save()
        print(f"[launch] {'ok' if ok else 'FAILED'}; {out}/run.json; CU spent (balance diff) {rec['cu_spent']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
