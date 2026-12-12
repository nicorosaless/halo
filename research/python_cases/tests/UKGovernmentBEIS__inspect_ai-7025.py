"""Hidden regression test for UKGovernmentBEIS__inspect_ai-7025.

Issue: `inspect score run.eval` (a bare file name) answered "create" suggests
`/run-scored.eval` at the filesystem root, and the `-scored-{count}` fallback has
the same fault. Expected: `run-scored.eval`, next to the log, while `logs/run.eval`
keeps suggesting `logs/run-scored.eval`.

Scope: the function the issue names, `_resolve_output_file` in
src/inspect_ai/_cli/score.py. inspect_ai's dependencies (rich, fsspec, ...) are not
installed, so the function's actual definition is extracted from the file with
`ast`, together with any module-level helpers it references and the stdlib imports
of the module, and executed with two stand-ins: `filesystem()` (an in-memory file
system with `sep` and `exists`) and `Prompt.ask` (answers "create" or the given
choice and records the suggested default). Behaviour only; no source text is
compared. Cases adapted from the upstream test
`test_score_suggested_output_file_stays_beside_the_log` in tests/_cli/test_score.py
(MIT, UKGovernmentBEIS/inspect_ai).

Run: python3 -I /tests/UKGovernmentBEIS__inspect_ai-7025.py from /repo.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path("/repo") if Path("/repo").is_dir() else Path.cwd()
SOURCE = REPO / "src" / "inspect_ai" / "_cli" / "score.py"
TARGET = "_resolve_output_file"
STUBBED = {"filesystem", "Prompt"}

FAILURES: list[str] = []


def check(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"ok   {label}")
    else:
        print(f"FAIL {label}\n     {detail}")
        FAILURES.append(label)


def extract(source: Path, target: str) -> ast.Module:
    """The target function, the module-level definitions it reaches, and stdlib imports."""
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    defs: dict[str, ast.stmt] = {}
    imports: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    defs[t.id] = node
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = (node.module or "") if isinstance(node, ast.ImportFrom) else node.names[0].name
            if isinstance(node, ast.ImportFrom) and node.level:
                continue
            if mod.split(".")[0] in sys.stdlib_module_names:
                imports.append(node)
    if target not in defs:
        raise LookupError(f"{target} is not defined at module level in {source}")
    wanted, queue = [], [target]
    seen: set[str] = set()
    while queue:
        name = queue.pop()
        if name in seen or name in STUBBED or name not in defs:
            continue
        seen.add(name)
        node = defs[name]
        if node not in wanted:
            wanted.append(node)
        queue.extend(n.id for n in ast.walk(node) if isinstance(n, ast.Name))
    order = {id(n): i for i, n in enumerate(tree.body)}
    wanted.sort(key=lambda n: order[id(n)])
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.Module(body=[future, *imports, *wanted], type_ignores=[])
    return ast.fix_missing_locations(module)


class FakeFS:
    sep = "/"

    def __init__(self, existing: set[str]) -> None:
        self.existing = existing

    def exists(self, path: str) -> bool:
        return path in self.existing


def load(existing: set[str], action: str, suggested: list[str]):
    class Prompt:
        @staticmethod
        def ask(prompt, *args, **kwargs):
            if kwargs.get("choices") is not None:
                return action
            suggested.append(str(kwargs.get("default")))
            return kwargs.get("default")

    namespace = {
        "__name__": "score_under_test",
        "filesystem": lambda *a, **k: FakeFS(existing),
        "Prompt": Prompt,
    }
    exec(compile(extract(SOURCE, TARGET), str(SOURCE), "exec"), namespace)
    return namespace[TARGET]


def case(log_file: str, existing: set[str], expected: str, *, action: str = "create",
         overwrite: bool = False, label: str) -> None:
    suggested: list[str] = []
    try:
        fn = load(existing, action, suggested)
        out = fn(log_file, output_file=None, overwrite=overwrite)
    except Exception as exc:  # noqa: BLE001
        check(False, label, f"raised {exc!r}")
        return
    if action == "create" and not overwrite and log_file in existing:
        check(suggested == [expected] and out == expected, label,
              f"suggested={suggested!r} returned={out!r} expected={expected!r}")
    else:
        check(out == expected and suggested == [], label, f"returned={out!r} suggested={suggested!r}")


def main() -> int:
    if not SOURCE.is_file():
        print(f"FAIL source missing: {SOURCE}")
        return 1
    # The bug: a bare file name.
    case("run.eval", {"run.eval"}, "run-scored.eval",
         label="bare log name suggests run-scored.eval beside it, not at the root")
    case("run.eval", {"run.eval", "run-scored.eval"}, "run-scored-1.eval",
         label="bare log name with run-scored.eval taken suggests run-scored-1.eval")
    case("run.eval", {"run.eval", "run-scored.eval", "run-scored-1.eval"}, "run-scored-2.eval",
         label="bare log name keeps counting without a leading separator")
    case("2026-12-01T10-00-00_task_abc.eval", {"2026-12-01T10-00-00_task_abc.eval"},
         "2026-12-01T10-00-00_task_abc-scored.eval",
         label="issue's example file name suggests a relative name")
    # Paths with a directory part are unchanged.
    case("logs/run.eval", {"logs/run.eval"}, "logs/run-scored.eval",
         label="logs/run.eval still suggests logs/run-scored.eval")
    case("logs/run.eval", {"logs/run.eval", "logs/run-scored.eval"}, "logs/run-scored-1.eval",
         label="logs/run.eval with the name taken suggests logs/run-scored-1.eval")
    case("/abs/logs/run.eval", {"/abs/logs/run.eval"}, "/abs/logs/run-scored.eval",
         label="absolute path keeps its directory")
    case("s3://bucket/logs/run.eval", {"s3://bucket/logs/run.eval"}, "s3://bucket/logs/run-scored.eval",
         label="S3 URL keeps its directory")
    # Controls: paths that never reach the suggestion.
    case("run.eval", set(), "run.eval",
         label="an output file that does not exist yet is returned as is")
    case("run.eval", {"run.eval"}, "run.eval", action="overwrite",
         label="answering overwrite returns the log itself")
    case("run.eval", {"run.eval"}, "run.eval", overwrite=True,
         label="overwrite=True returns the log itself")
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
