"""Spending guard and launcher for the external benchmark's Modal runs.

The study may use at most CAP_USD of the promotional credit (research/external/PROTOCOL.md). The ledger
(<ledger>, outside the repository) holds the billing reading taken before the first run and every run's wall
time. Spent so far is the larger of:

  - Modal's metered cost now (`modal billing summary --json`) minus the reading before the first run;
  - the sum of every run's wall time at RATE_USD_PER_HOUR (H200 list price plus CPU and memory, rounded up).

The second covers billing lag. `launch` refuses a run when spent, plus the estimates of runs still in flight,
plus its own estimate would pass the cap.

    python -m research.external.locbench.modal_guard init                     # reading before any run
    python -m research.external.locbench.modal_guard status
    python -m research.external.locbench.modal_guard launch --name ext-qwen-base-s0 --estimate 1.5 \\
        --command "python -m scout.eval_judge ..."

The Modal token is read by ~/.cache/halo-scout/modal-logs/run-modal.sh and never printed.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

CAP_USD = 12.0
RATE_USD_PER_HOUR = 8.0  # one H200 (4.99 USD an hour list price) plus CPU and memory; the first six runs billed ~7.4
RUN_MODAL = Path.home() / ".cache/halo-scout/modal-logs/run-modal.sh"
LEDGER = Path.home() / ".cache/halo-scout/extbench/ledger.json"
LOGS = Path.home() / ".cache/halo-scout/extbench/logs"
REPO = Path(__file__).resolve().parents[3]


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def modal(log: Path, *args, env=()) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.run([str(RUN_MODAL), str(log), *env, "--", *args], cwd=REPO).returncode


def metered_now() -> float:
    log = LOGS / f"billing-summary-{os.getpid()}.log"  # one per process: launches overlap
    if modal(log, "billing", "summary", "--json"):
        raise SystemExit(f"modal billing summary failed; see {log}")
    text = log.read_text()
    body = text[text.index("{") : text.rindex("}") + 1]
    return float(json.loads(body)["metered_cost"])


def load() -> dict:
    if not LEDGER.exists():
        raise SystemExit(f"no ledger at {LEDGER}: run init first")
    return json.loads(LEDGER.read_text())


def save(ledger: dict) -> None:
    tmp = LEDGER.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=1) + "\n")
    os.replace(tmp, LEDGER)


@contextlib.contextmanager
def locked():
    """Serialise the ledger's read-modify-write between launches running at the same time."""
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER.with_suffix(".lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def spent(ledger: dict) -> dict:
    billed = metered_now() - ledger["metered_at_start"]
    wall = sum(r.get("wall_s", 0) for r in ledger["runs"]) / 3600 * RATE_USD_PER_HOUR
    return {"billing_delta": round(billed, 4), "wall_estimate": round(wall, 4), "spent": round(max(billed, wall), 4),
            "cap": CAP_USD}


def cmd_init(a) -> None:
    if LEDGER.exists() and not a.force:
        raise SystemExit(f"{LEDGER} exists")
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    save({"cap_usd": CAP_USD, "rate_usd_per_hour": RATE_USD_PER_HOUR, "metered_at_start": metered_now(),
          "read_at": now(), "credit_left_on_dashboard": a.credit_left, "runs": []})
    print(json.dumps(load(), indent=1))


def cmd_status(a) -> None:
    ledger = load()
    print(json.dumps({**spent(ledger), "runs": ledger["runs"]}, indent=1))


def cmd_launch(a) -> None:
    with locked():
        ledger = load()
        run = admit(ledger, a)
        ledger["runs"].append(run)
        save(ledger)
    t0 = time.monotonic()
    env = [f"SCOUT_EVAL_GPU={a.gpu}", f"SCOUT_EVAL_TIMEOUT_HOURS={a.timeout_hours}"]
    rc = modal(LOGS / f"{a.name}.log", "run", "infra/modal/eval_in_image.py", "--command", a.command, env=env)
    with locked():
        ledger = load()
        for r in ledger["runs"]:
            if r["name"] == a.name and r["start"] == run["start"]:
                r.update(end=now(), wall_s=round(time.monotonic() - t0, 1), rc=rc)
        save(ledger)
    print(json.dumps({"name": a.name, "rc": rc, **spent(ledger)}))
    sys.exit(rc)


def admit(ledger: dict, a) -> dict:
    """The run's ledger entry, or exit 2 if it would pass the cap."""
    s = spent(ledger)
    # Runs launched and not finished have not reached the billing yet: count their whole estimate.
    in_flight = sum(r["estimate"] for r in ledger["runs"] if "end" not in r)
    if s["spent"] + in_flight + a.estimate > CAP_USD:
        print(json.dumps({"refused": a.name, **s, "in_flight": in_flight, "estimate": a.estimate}), file=sys.stderr)
        raise SystemExit(2)
    if any(r["name"] == a.name and r.get("rc") == 0 for r in ledger["runs"]):
        raise SystemExit(f"{a.name} already finished")
    return {"name": a.name, "command": a.command, "estimate": a.estimate, "start": now(), "spent_before": s}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--credit-left", type=float, required=True, help="credit shown on Modal's dashboard, USD")
    p.add_argument("--force", action="store_true")
    sub.add_parser("status")
    p = sub.add_parser("launch")
    p.add_argument("--name", required=True)
    p.add_argument("--command", required=True)
    p.add_argument("--estimate", type=float, required=True, help="USD this run may cost")
    p.add_argument("--gpu", default="H200")
    p.add_argument("--timeout-hours", default="1")
    a = ap.parse_args(argv)
    {"init": cmd_init, "status": cmd_status, "launch": cmd_launch}[a.cmd](a)


if __name__ == "__main__":
    main()
