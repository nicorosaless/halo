"""Hidden regression test for EveryInc__compound-engineering-plugin-2105.

Issue: skills/ce-resolve-pr-feedback/scripts/pending-feedback.py decodes `gh api`
output and prints its JSON result through the locale codec, so a non-UTF-8 locale
(cp1252 on Windows, ascii under the C locale here) breaks it.

Scope: black-box behaviour of the script's command line (`validate`, `create` and
`inspect-publication`), run as a subprocess under the C locale with Python's UTF-8
mode and locale coercion turned off. `gh` is a local fake on PATH that writes raw
UTF-8, as the real gh does. Adapted from the upstream bun test
tests/skills/ce-resolve-pr-feedback-pending.test.ts (MIT,
EveryInc/compound-engineering-plugin); no source text is inspected.

Run: python3 -I /tests/EveryInc__compound-engineering-plugin-2105.py from /repo.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path("/repo") if Path("/repo").is_dir() else Path.cwd()
SCRIPT = REPO / "skills" / "ce-resolve-pr-feedback" / "scripts" / "pending-feedback.py"

FAKE_GH = """#!/usr/bin/env python3
import json, os, sys
with open(os.environ['FAKE_GH_CALLS'], 'a', encoding='utf-8') as out:
    out.write(json.dumps(sys.argv[1:]) + '\\n')
with open(os.environ['FAKE_GH_REMOTE'], encoding='utf-8') as source:
    data = json.load(source)
key = 'comparison' if '/compare/' in sys.argv[-1] else 'metadata'
value = data[key]
if isinstance(value, str):
    sys.stderr.write(value + '\\n')
    sys.exit(1)
sys.stdout.buffer.write(json.dumps(value, ensure_ascii=False).encode('utf-8') + b'\\n')
"""

FAILURES: list[str] = []


def check(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"ok   {label}")
    else:
        print(f"FAIL {label}\n     {detail[:1500]}")
        FAILURES.append(label)


def record(reply_body: str = "> null check\n\nFixed in aaaaaaa. `value` is checked.") -> dict:
    return {
        "schema_version": 1,
        "status": "pending",
        "pr": {
            "host": "github.com",
            "base_repo": "upstream/project",
            "number": 42,
            "url": "https://github.com/upstream/project/pull/42",
            "head_repo": "contributor/project",
            "head_ref": "fix/review",
        },
        "fix_commit": "a" * 40,
        "verification": {"command": "bun test", "outcome": "passed", "details": "3 pass"},
        "actions": [
            {
                "source": {
                    "kind": "thread",
                    "id": "PRRT_1",
                    "url": "https://github.com/upstream/project/pull/42#discussion_r11",
                    "body_sha256": "b" * 64,
                },
                "root_comment_id": 11,
                "thread_id": "PRRT_1",
                "verdict": "fixed",
                "reply_body": reply_body,
                "resolve": True,
                "decision_context": None,
                "invariant_key": "null-value",
            }
        ],
        "body_ticks": [{"original": "- [ ] P1 - null check", "checked": "- [x] P1 - null check"}],
        "residuals": [],
    }


def c_locale_env(extra_path: str | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "LC_"))}
    env.update(LC_ALL="C", LANG="C", LC_CTYPE="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
    if extra_path:
        env["PATH"] = extra_path + os.pathsep + env.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    return env


def run(args: list[str], env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, env=env, timeout=60, check=False,
    )


def decoded_json(stdout: bytes):
    return json.loads(stdout.decode("utf-8"))


def main() -> int:
    if not SCRIPT.is_file():
        print(f"FAIL script missing: {SCRIPT}")
        return 1
    work = Path(tempfile.mkdtemp(prefix="ce-pending-hidden-"))
    try:
        # 1. inspect-publication: gh writes raw UTF-8 that the C locale cannot decode.
        handoff = work / "pending.json"
        handoff.write_text(json.dumps(record(), indent=2) + "\n", encoding="utf-8")
        before = handoff.read_bytes()
        gh = work / "gh"
        gh.write_text(FAKE_GH, encoding="utf-8")
        gh.chmod(0o755)
        calls = work / "calls.jsonl"
        remote = work / "remote.json"
        metadata = {
            "number": 42,
            "html_url": "https://github.com/upstream/project/pull/42",
            "title": "Handle the “quoted” path",
            "body": "Fixes the → arrow case ✅ 日本語",
            "base": {"repo": {"full_name": "upstream/project"}},
            "head": {"repo": {"full_name": "contributor/project"}, "ref": "fix/review", "sha": "d" * 40},
        }
        comparison = {"status": "ahead", "merge_base_commit": {"sha": "a" * 40},
                      "commits": [{"commit": {"message": "Fix “quotes” — done"}}]}
        remote.write_text(json.dumps({"metadata": metadata, "comparison": comparison}, ensure_ascii=False),
                          encoding="utf-8")
        env = c_locale_env(str(work))
        env.update(FAKE_GH_CALLS=str(calls), FAKE_GH_REMOTE=str(remote))
        res = run(["inspect-publication", "--path", str(handoff)], env)
        out = res.stdout.decode("utf-8", "replace") + res.stderr.decode("utf-8", "replace")
        check(res.returncode == 0, "inspect-publication exits 0 under the C locale", out)
        try:
            pub = decoded_json(res.stdout)["publication"]
        except Exception as exc:  # noqa: BLE001
            pub = {"error": repr(exc)}
        check(pub.get("verified") is True and pub.get("comparison_status") == "ahead",
              "publication is verified when gh output holds non-ASCII UTF-8", json.dumps(pub))
        check(handoff.read_bytes() == before, "inspect-publication leaves the handoff bytes unchanged")

        # 2. Printing a record whose reply text is outside the locale codec.
        reply = "Fixed → see the new check ✅ — 修正済み"
        uni = work / "unicode.json"
        uni.write_text(json.dumps(record(reply), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        plain_env = c_locale_env()
        res = run(["validate", "--path", str(uni)], plain_env)
        out = res.stdout.decode("utf-8", "replace") + res.stderr.decode("utf-8", "replace")
        check(res.returncode == 0, "validate exits 0 with a non-ASCII reply_body", out)
        try:
            got = decoded_json(res.stdout)["record"]["actions"][0]["reply_body"]
        except Exception as exc:  # noqa: BLE001
            got = repr(exc)
        check(got == reply, "validate prints the record as UTF-8 JSON with the reply text intact", got)

        dest = work / "created.json"
        res = run(["create", "--path", str(dest), "--input", str(uni)], plain_env)
        out = res.stdout.decode("utf-8", "replace") + res.stderr.decode("utf-8", "replace")
        check(res.returncode == 0, "create exits 0 with a non-ASCII reply_body", out)
        try:
            got = decoded_json(res.stdout)["record"]["actions"][0]["reply_body"]
        except Exception as exc:  # noqa: BLE001
            got = repr(exc)
        check(got == reply, "create prints the record as UTF-8 JSON with the reply text intact", got)
        check(dest.is_file() and dest.read_bytes() == uni.read_bytes(),
              "create writes the input bytes unchanged")

        # 3. Control: an all-ASCII record works under the C locale before and after the fix.
        res = run(["validate", "--path", str(handoff)], plain_env)
        check(res.returncode == 0, "validate of an all-ASCII record exits 0",
              res.stderr.decode("utf-8", "replace"))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
