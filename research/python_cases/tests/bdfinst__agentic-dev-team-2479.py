"""Hidden regression test for bdfinst__agentic-dev-team-2479.

Issue: scripts/eval_grade.py handles a pair with no recorded output wrongly. Not
in the baseline, it is dropped and an empty run prints "No regressions against
baseline." with exit 0; in the baseline, it is reported as a regression. Asked
for: report a pair with neither output nor an error record as "no output", never
as a pass or a regression; when a run grades no pair, do not print "No
regressions" and do not exit 0, using a distinct exit code.

Scope: black-box behaviour of the command line `python3 scripts/eval_grade.py`
on a tiny self-contained corpus in a temporary directory (the `ar-demo` and
`doc-demo` entries of the upstream tests in tests/repo/test_eval_grader.py, MIT,
bdfinst/agentic-dev-team). Only behaviour the issue states is checked: exit
codes (0 pass, 1 regression, 2 usage stay as documented; "distinct" is read as
none of these), absence of the "No regressions" claim and of a regression for a
missing pair, the missing pair being named with "no output", and graded pairs
still deciding the exit when some other pair has no output. The format of a
dispatcher's harness-error record is not specified by the issue and is not tested.

Run: python3 -I /tests/bdfinst__agentic-dev-team-2479.py from /repo.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path("/repo") if Path("/repo").is_dir() else Path.cwd()
GRADER = REPO / "scripts" / "eval_grade.py"
PAIR = "ar-demo::arch-review"
NO_OUTPUT = re.compile(r"no[ _-]output", re.IGNORECASE)

EXPECTED_AR_DEMO = """{
  "fixture": "ar-demo.ts",
  "applicableAgents": ["arch-review"],
  "agents": {
    "arch-review": {
      "expectedStatus": "fail",
      "issueCount": { "min": 1, "max": 3 },
      "severities": { "error": { "min": 1, "max": 2 } },
      "mustMention": ["layer"],
      "mustNotMention": ["clean"]
    }
  }
}
"""

EXPECTED_DOC_DEMO = """{
  "fixture": "doc-demo.md",
  "applicableAgents": ["doc-review"],
  "agents": {
    "doc-review": {
      "expectedStatus": "pass",
      "issueCount": { "min": 0, "max": 0 }
    }
  }
}
"""

GOOD_AR_ACTUAL = ('{ "status": "fail", "issues": [{ "severity": "error", '
                  '"message": "domain imports infra layer" }], "summary": "layer violation" }')
GOOD_DOC_ACTUAL = '{ "status": "pass", "issues": [], "summary": "" }'
BAD_DOC_ACTUAL = '{ "status": "fail", "issues": [], "summary": "" }'

FAILURES: list[str] = []


def check(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"ok   {label}")
    else:
        print(f"FAIL {label}\n     {detail[-1500:]}")
        FAILURES.append(label)


def make_case(with_doc_demo: bool = False) -> Path:
    case = Path(tempfile.mkdtemp(prefix="eval-grade-hidden-"))
    (case / "expected").mkdir()
    (case / "fixtures").mkdir()
    (case / "expected" / "ar-demo.json").write_text(EXPECTED_AR_DEMO)
    (case / "fixtures" / "ar-demo.ts").write_text("")
    if with_doc_demo:
        (case / "expected" / "doc-demo.json").write_text(EXPECTED_DOC_DEMO)
        (case / "fixtures" / "doc-demo.md").write_text("")
    return case


def grade(case: Path, actuals: str, *args: str, baseline: str | None = None):
    (case / "actuals.json").write_text(actuals)
    extra = list(args)
    if baseline is not None:
        (case / "baseline.json").write_text(baseline)
        extra += ["--baseline", str(case / "baseline.json")]
    res = subprocess.run(
        [sys.executable, "-E", "-s", str(GRADER), "--expected-dir", str(case / "expected"),
         "--actuals", str(case / "actuals.json"), *extra],
        capture_output=True, text=True, cwd=str(case), timeout=120, check=False,
    )
    return res.returncode, res.stdout + res.stderr


def scenario(label: str, fn, **case_kw) -> None:
    case = make_case(**case_kw)
    try:
        fn(case)
    except Exception as exc:  # noqa: BLE001
        check(False, f"{label}: ran without an exception", repr(exc))
    finally:
        shutil.rmtree(case, ignore_errors=True)


def empty_run_outside_baseline(case: Path) -> None:
    # The issue's first reproduction: an empty actuals file, a target with no baseline pair.
    code, out = grade(case, "{}", "--only", "arch-review", baseline='{ "passing": [] }')
    check(code not in (0, 1, 2), "empty run, pair not in baseline: distinct non-zero exit", f"exit={code}\n{out}")
    check("No regressions" not in out, "empty run, pair not in baseline: no 'No regressions' claim", out)
    check(PAIR in out and NO_OUTPUT.search(out) is not None,
          "empty run, pair not in baseline: the pair is reported as no output", out)


def empty_run_in_baseline(case: Path) -> None:
    # The issue's second reproduction: the missing pair is in the baseline.
    code, out = grade(case, "{}", baseline=f'{{ "passing": ["{PAIR}"] }}')
    check(code not in (0, 1, 2), "empty run, pair in baseline: distinct exit, not the regression exit 1",
          f"exit={code}\n{out}")
    check("[REGRESSION]" not in out and "regression(s) against baseline" not in out,
          "empty run, pair in baseline: a missing output is not a regression", out)
    check("No regressions" not in out, "empty run, pair in baseline: no 'No regressions' claim", out)
    check(PAIR in out and NO_OUTPUT.search(out) is not None,
          "empty run, pair in baseline: the pair is reported as no output", out)


def empty_run_without_baseline(case: Path) -> None:
    code, out = grade(case, "{}")
    check(code not in (0, 1, 2), "empty run, no baseline: distinct exit, not a failure", f"exit={code}\n{out}")
    check(PAIR in out and NO_OUTPUT.search(out) is not None,
          "empty run, no baseline: the pair is reported as no output", out)


def nothing_selected(case: Path) -> None:
    code, out = grade(case, "{}", "--only", "nobody", baseline=f'{{ "passing": ["{PAIR}"] }}')
    check(code not in (0, 1, 2), "run that selects no pair: distinct exit", f"exit={code}\n{out}")
    check("No regressions" not in out, "run that selects no pair: no 'No regressions' claim", out)


def missing_pair_beside_a_pass(case: Path) -> None:
    actuals = f'{{ "doc-demo": {{ "agents": {{ "doc-review": {GOOD_DOC_ACTUAL} }} }} }}'
    code, out = grade(case, actuals)
    check(code == 0, "one pass plus one missing pair: exits on the graded pair (0)", f"exit={code}\n{out}")
    check("1/1 pairs passed" in out, "one pass plus one missing pair: the missing pair is not graded", out)
    check(PAIR in out and NO_OUTPUT.search(out) is not None,
          "one pass plus one missing pair: the missing pair is still reported as no output", out)


def regression_beside_a_missing_pair(case: Path) -> None:
    actuals = f'{{ "doc-demo": {{ "agents": {{ "doc-review": {BAD_DOC_ACTUAL} }} }} }}'
    code, out = grade(case, actuals, baseline='{ "passing": ["doc-demo::doc-review"] }')
    check(code == 1, "a real regression still exits 1 when another pair has no output", f"exit={code}\n{out}")
    check("doc-demo::doc-review [REGRESSION]" in out, "the real regression is still tagged", out)
    check(f"{PAIR} [REGRESSION]" not in out, "the missing pair is not tagged as a regression", out)


def controls(case: Path) -> None:
    code, out = grade(case, f'{{ "ar-demo": {{ "agents": {{ "arch-review": {GOOD_AR_ACTUAL} }} }} }}')
    check(code == 0, "control: a correct output still passes with exit 0", f"exit={code}\n{out}")
    code, out = grade(case, f'{{ "ar-demo": {{ "agents": {{ "arch-review": {GOOD_AR_ACTUAL} }} }} }}',
                      baseline=f'{{ "passing": ["{PAIR}"] }}')
    check(code == 0 and "No regressions against baseline." in out,
          "control: a graded run with a baseline still reports no regressions", f"exit={code}\n{out}")
    bad = '{ "ar-demo": { "agents": { "arch-review": { "status": "pass", "issues": [], "summary": "looks clean" } } } }'
    code, out = grade(case, bad, baseline=f'{{ "passing": ["{PAIR}"] }}')
    check(code == 1 and "[REGRESSION]" in out, "control: a wrong output in the baseline is a regression (exit 1)",
          f"exit={code}\n{out}")


def main() -> int:
    if not GRADER.is_file():
        print(f"FAIL grader missing: {GRADER}")
        return 1
    scenario("empty_run_outside_baseline", empty_run_outside_baseline)
    scenario("empty_run_in_baseline", empty_run_in_baseline)
    scenario("empty_run_without_baseline", empty_run_without_baseline)
    scenario("nothing_selected", nothing_selected)
    scenario("missing_pair_beside_a_pass", missing_pair_beside_a_pass, with_doc_demo=True)
    scenario("regression_beside_a_missing_pair", regression_beside_a_missing_pair, with_doc_demo=True)
    scenario("controls", controls)
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
