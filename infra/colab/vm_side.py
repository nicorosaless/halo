"""The Colab VM's half of infra/colab/launch.py: standard library only, run inside the session's kernel.

launch.py uploads this file to /content/halo-colab/ and calls it through `colab exec` with its arguments in the
HALO_ARGV environment variable (a JSON list), so no value goes through a shell line. Every subcommand ends by
printing one line `HALO_STATUS {json}` that launch.py reads.

    assemble  NAME SHA256 DEST     join NAME.part-* into NAME, check its sha256, extract it into DEST
    setup     CUDA_TAG|auto        pip install the pinned stack once (marker file), report versions and seconds
    prefetch  MODEL                download a public model without a token, report seconds
    start     NAME ARGV_JSON       start `python -m scout.eval_judge ...` detached, logging to runs/NAME/eval.log
    wait      NAME                 print the log as it grows until the run ends; report its exit code and seconds
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path("/content/halo-colab")
REPO = ROOT / "repo"
RUNS = ROOT / "runs"

# Halo 1.3.0's locked versions (scout/eval_judge.py's docstring; ~/src/halo-private uv.lock). torch comes from
# PyTorch's index for the CUDA tag the driver supports; Halo's image uses cu130.
PINNED = [
    "transformers==5.24.1",
    "tokenizers==0.23.1",
    "accelerate==1.11.0",
    "huggingface_hub==1.33.0",
    "hf-xet==1.7.0",
    "safetensors==0.8.0",
    "peft==0.22.0",
    "jinja2==3.1.6",
    "einops==0.8.2",
    "flash-linear-attention==0.6.0",
    "fla-core==0.6.0",
]
TORCH = ["torch==2.11.0", "torchvision==0.26.0", "triton==3.6.0"]


def status(**kw) -> None:
    print("HALO_STATUS " + json.dumps(kw), flush=True)


def scrubbed_env() -> dict:
    """The environment for child processes: no Hugging Face token reaches the Hub."""
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def assemble(name: str, digest: str, dest: str) -> None:
    t0 = time.monotonic()
    up = ROOT / "upload"
    parts = sorted(up.glob(f"{name}.part-*"))
    whole = up / name
    with open(whole, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out)
    got = sha256(whole)
    if got != digest:
        status(ok=False, error=f"sha256 {got} != {digest}", parts=len(parts))
        return
    target = Path(dest)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    with tarfile.open(whole) as tf:
        tf.extractall(target, filter="data")
    for p in parts + [whole]:
        p.unlink()
    (target / ".complete").write_text(digest)
    status(ok=True, parts=len(parts), seconds=round(time.monotonic() - t0, 1))


def driver_cuda() -> tuple:
    """(GPU name, total MiB, driver version, CUDA version the driver supports) from nvidia-smi."""
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().splitlines()[0]
    name, mib, driver = (x.strip() for x in q.split(","))
    head = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    cuda = None
    for tok in head.split("CUDA Version:")[1:2]:
        cuda = tok.split()[0]
    return name, int(mib), driver, cuda


def torch_tag(cuda: str | None) -> str:
    """The PyTorch wheel index for the newest CUDA the driver supports, cu130 (Halo's) when it can."""
    if cuda is None:
        return "cu128"
    major, minor = (int(x) for x in cuda.split(".")[:2])
    if (major, minor) >= (13, 0):
        return "cu130"
    if (major, minor) >= (12, 8):
        return "cu128"
    return "cu126"


def versions() -> dict:
    code = (
        "import importlib.metadata as m, json\n"
        "out = {}\n"
        f"for p in {['torch', 'triton', 'transformers', 'tokenizers', 'peft', 'accelerate', 'huggingface_hub', 'flash-linear-attention', 'fla-core', 'numpy']!r}:\n"
        "    try: out[p] = m.version(p)\n"
        "    except Exception: out[p] = None\n"
        "import torch; out['cuda_available'] = torch.cuda.is_available(); out['torch_cuda'] = torch.version.cuda\n"
        "print(json.dumps(out))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": (r.stderr or r.stdout)[-2000:]}


def setup(tag: str) -> None:
    t0 = time.monotonic()
    name, mib, driver, cuda = driver_cuda()
    tag = torch_tag(cuda) if tag == "auto" else tag
    reqs = TORCH + PINNED
    marker = ROOT / f".setup-{hashlib.sha256(json.dumps([tag, reqs]).encode()).hexdigest()[:12]}"
    installed = False
    if not marker.exists():
        uv = shutil.which("uv")
        base = [uv, "pip", "install", "--system"] if uv else [sys.executable, "-m", "pip", "install", "-q"]
        extra = ["--index-strategy", "unsafe-best-match"] if uv else []
        cmd = base + extra + ["--extra-index-url", f"https://download.pytorch.org/whl/{tag}"] + reqs
        r = subprocess.run(cmd, capture_output=True, text=True, env=scrubbed_env())
        print(r.stdout[-4000:], r.stderr[-4000:], sep="\n", flush=True)
        if r.returncode:
            status(ok=False, error="pip install failed", returncode=r.returncode)
            return
        marker.write_text(json.dumps(reqs))
        installed = True
    status(
        ok=True,
        gpu=name,
        gpu_mib=mib,
        driver=driver,
        driver_cuda=cuda,
        torch_index=tag,
        installed=installed,
        versions=versions(),
        python=sys.version.split()[0],
        seconds=round(time.monotonic() - t0, 1),
    )


def prefetch(model: str) -> None:
    t0 = time.monotonic()
    # Only what from_pretrained reads: Mistral repos also ship consolidated.safetensors (the same weights again).
    code = (
        "import sys\nfrom huggingface_hub import snapshot_download\n"
        "print(snapshot_download(sys.argv[1], token=False, ignore_patterns=['consolidated*', 'original/*', '*.pth']))\n"
    )
    r = subprocess.run([sys.executable, "-c", code, model], capture_output=True, text=True, env=scrubbed_env())
    if r.returncode:
        status(ok=False, error=r.stderr[-3000:])
        return
    path = r.stdout.strip().splitlines()[-1]
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    status(ok=True, path=path, gb=round(size / 1e9, 2), seconds=round(time.monotonic() - t0, 1))


def start(name: str, argv_json: str) -> None:
    run = RUNS / name
    run.mkdir(parents=True, exist_ok=True)
    for stale in ("rc", "eval.log"):
        (run / stale).unlink(missing_ok=True)
    argv = [sys.executable, "-m", "scout.eval_judge"] + json.loads(argv_json)
    (run / "argv.json").write_text(json.dumps(argv))
    (run / "started").write_text(str(time.time()))
    # The child writes its exit code to rc when it ends, whatever happens to this kernel call.
    wrapper = (
        "import subprocess, sys, json, time\n"
        "argv = json.load(open(sys.argv[1]))\n"
        "with open(sys.argv[2], 'ab') as log:\n"
        "    rc = subprocess.call(argv, stdout=log, stderr=subprocess.STDOUT)\n"
        "open(sys.argv[3], 'w').write(json.dumps({'rc': rc, 'ended': time.time()}))\n"
    )
    p = subprocess.Popen(
        [sys.executable, "-c", wrapper, str(run / "argv.json"), str(run / "eval.log"), str(run / "rc")],
        cwd=REPO,
        env=scrubbed_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    (run / "pid").write_text(str(p.pid))
    status(ok=True, pid=p.pid, argv=argv)


def wait(name: str, poll: float = 10.0) -> None:
    run = RUNS / name
    log, rc = run / "eval.log", run / "rc"
    pos, last = 0, time.monotonic()
    while True:
        done = rc.exists()
        if log.exists():
            with open(log, "rb") as f:
                f.seek(pos)
                chunk = f.read()
                pos += len(chunk)
            if chunk:
                sys.stdout.write(chunk.decode("utf-8", "replace"))
                sys.stdout.flush()
                last = time.monotonic()
        if done:
            break
        if time.monotonic() - last > 120:  # keep the exec connection fed
            print(f"[vm_side] still running, {time.time() - float((run / 'started').read_text()):.0f}s", flush=True)
            last = time.monotonic()
        time.sleep(poll)
    info = json.loads(rc.read_text())
    started = float((run / "started").read_text())
    status(ok=info["rc"] == 0, rc=info["rc"], seconds=round(info["ended"] - started, 1))


def main(argv: list) -> None:
    cmd, rest = argv[0], argv[1:]
    {"assemble": assemble, "setup": setup, "prefetch": prefetch, "start": start, "wait": wait}[cmd](*rest)


if __name__ == "__main__":
    main(sys.argv[1:])
