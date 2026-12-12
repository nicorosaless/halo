"""Hidden regression test for chekusu__yobiru-123.

Issue: `request resolve TASK_ID` succeeds, but the next maintenance cycle
(`expire_requests`) re-reads the still `timed_out` outgoing request and reopens the
task, clearing `resolved_by` and the resolution note. Expected: the task stays
resolved until a new outcome deliberately reopens it.

Scope: the public functions of the stdlib-only module tailmsg.py
(`Ctx`, `request_db`, `save_outgoing_request`, `expire_requests`, `resolve_task`,
`task_snapshots`, `task_sync`), loaded in-process from both shipped copies,
`tailmsg.py` and `plugins/yobiru/scripts/tailmsg.py`, with a temporary home. Two
scenarios: the issue's own reproduction (rows written straight into the ledger)
and the upstream regression test
`test_maintenance_never_reopens_a_timed_out_task_the_owner_resolved`
(tests/test_doctor_maintenance.py, MIT, chekusu/yobiru) without its doctor-check
part. No network: nothing here sends or wakes a peer.

Run: python3 -I /tests/chekusu__yobiru-123.py from /repo.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

REPO = Path("/repo") if Path("/repo").is_dir() else Path.cwd()
COPIES = [REPO / "tailmsg.py", REPO / "plugins" / "yobiru" / "scripts" / "tailmsg.py"]
A, B = "alpha.example.ts.net", "bravo.example.ts.net"

FAILURES: list[str] = []


def check(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"ok   {label}")
    else:
        print(f"FAIL {label}\n     {detail}")
        FAILURES.append(label)


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.log = lambda *a, **k: None
    return mod


def issue_reproduction(m, tag: str) -> None:
    home = Path(tempfile.mkdtemp(prefix="yobiru-repro-"))
    try:
        ctx = m.Ctx(home)
        db = m.request_db(ctx)
        past = m.iso(m.now_utc().replace(microsecond=0))
        # The issue used "task-repro", which this base rejects as too short; any valid id works.
        rid, tid, aid = "req-repro", "task-repro-0001", "attempt-repro"
        env = {"id": rid, "ts": past, "kind": "request", "from": "local", "to": "fake-peer",
               "from_agent": "sender", "agent": "worker", "text": "repro", "deadline": past}
        latest = {"state": "timed_out", "seq": 1, "ts": past}
        db.execute(
            "INSERT INTO requests(direction,id,peer,port,envelope,record,deadline,state,seq,latest,submission,timed_out_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            ("outgoing", rid, "fake-peer", 7766, json.dumps(env), None, past,
             "timed_out", 1, json.dumps(latest), "unknown", past))
        db.execute(
            "INSERT INTO tasks(task_id,client_ref,resolution,attention,new_result,created_at,updated_at,generation,current_attempt_id) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (tid, "client-repro", "open", "needs_attention", 1, past, past, 0, aid))
        db.execute(
            "INSERT INTO task_attempts(attempt_id,task_id,generation,request_id,direction,kind,attempt_no,state,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (aid, tid, 0, rid, "outgoing", "external", 1, "timed_out", past))
        db.execute(
            "INSERT INTO task_requests(task_id,direction,request_id,client_ref,attempt_no,fingerprint,attempt_id) "
            "VALUES(?,?,?,?,?,?,?)",
            (tid, "outgoing", rid, "client-repro", 1, "fp", aid))
        db.commit()
        q = "SELECT resolution,attention,resolved_by,resolution_note FROM tasks WHERE task_id=?"

        def row():
            return tuple(db.execute(q, (tid,)).fetchone())

        m.resolve_task(ctx, tid, by="owner", note="disposition")
        check(row() == ("resolved", "none", "owner", "disposition"),
              f"[{tag}] issue repro: resolve_task records the disposition", repr(row()))
        m.expire_requests(ctx)
        check(row() == ("resolved", "none", "owner", "disposition"),
              f"[{tag}] issue repro: expire_requests leaves the resolved task resolved", repr(row()))
        m.expire_requests(ctx)
        check(row() == ("resolved", "none", "owner", "disposition"),
              f"[{tag}] issue repro: a second maintenance cycle does not reopen it either", repr(row()))
        db.close()
    finally:
        shutil.rmtree(home, ignore_errors=True)


def upstream_scenario(m, tag: str) -> None:
    home = Path(tempfile.mkdtemp(prefix="yobiru-maint-")) / "b"
    try:
        ctx = m.Ctx(home)
        env = {"v": 1, "id": "9999aaaabbbbcccc", "from": A, "to": B,
               "ts": m.iso(m.now_utc() - dt.timedelta(hours=2)), "kind": "request", "text": "x",
               "request": {"timeout_seconds": 900, "reply_port": 7766}}
        m.save_outgoing_request(ctx, env, B, 7766)
        m.expire_requests(ctx)
        task = m.task_snapshots(home)[0]
        check((task["resolution"], task["attention"]) == ("open", "needs_attention"),
              f"[{tag}] an overdue request first opens its task for attention", repr(task))
        m.resolve_task(ctx, task["task_id"], by="owner", note="peer retired")
        resolved = m.task_snapshots(home)[0]
        m.expire_requests(ctx)
        m.expire_requests(ctx)
        task = m.task_snapshots(home)[0]
        got = (task["resolution"], task["attention"], task["resolved_by"], task["resolution_note"],
               task["updated_at"])
        want = ("resolved", "none", "owner", "peer retired", resolved["updated_at"])
        check(got == want, f"[{tag}] maintenance keeps the owner's resolution, note and updated_at",
              f"got={got!r} want={want!r}")
        open_tasks = m.task_snapshots(home, open_only=True)
        check(open_tasks == [], f"[{tag}] the resolved task is not in the open list", repr(open_tasks))
        # A different, real outcome that arrives later is news and reopens the task.
        with m.request_db(ctx) as db:
            db.execute("BEGIN IMMEDIATE")
            m.task_sync(db, "outgoing", env["id"], "failed")
        task = m.task_snapshots(home)[0]
        got = (task["resolution"], task["attention"], task["resolved_by"])
        check(got == ("open", "needs_attention", None),
              f"[{tag}] a later, different outcome (failed) still reopens the task", repr(got))
    finally:
        shutil.rmtree(home.parent, ignore_errors=True)


def main() -> int:
    for i, path in enumerate(COPIES):
        tag = str(path.relative_to(REPO))
        if not path.is_file():
            check(False, f"[{tag}] module exists")
            continue
        for scenario in (issue_reproduction, upstream_scenario):
            try:
                scenario(load(path, f"tailmsg_under_test_{i}_{scenario.__name__}"), tag)
            except Exception:  # noqa: BLE001
                check(False, f"[{tag}] {scenario.__name__} ran without an exception", traceback.format_exc())
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
