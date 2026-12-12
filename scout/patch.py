"""Turn a unified diff into gold locations (files and old-side line ranges).

Gold lines are the old-side lines a patch deletes or modifies. A pure insertion
has no old line, so it is anchored to the two old lines around it (the line
before and the line after the insertion point). Only existing source files
count: new files, tests, docs, configuration, generated code and files over
MAX_GOLD_BYTES are dropped. Deleted files are gold as files, without lines. Every
other existing file the patch touches is neutral (neutral_paths): citing it is
neither a hit nor a false positive.
"""

from __future__ import annotations

import re

_DIFF_RX = re.compile(r"^diff --git a/(.+?) b/(.+)$")
_QUOTED_DIFF_RX = re.compile(r'^diff --git "a/((?:[^"\\]|\\.)*)" "b/((?:[^"\\]|\\.)*)"$')


def _unquote(p: str) -> str:
    """Undo git's C-style path quoting (octal bytes, \\, \", \t, \n)."""
    raw = bytearray()
    i = 0
    while i < len(p):
        if p[i] == "\\" and i + 1 < len(p):
            nxt = p[i + 1]
            if re.fullmatch(r"[0-7]{3}", p[i + 1 : i + 4]):
                raw.append(int(p[i + 1 : i + 4], 8))
                i += 4
                continue
            raw += {
                "t": b"\t",
                "n": b"\n",
                "\\": b"\\",
                '"': b'"',
                "a": b"\a",
                "b": b"\b",
                "f": b"\f",
                "r": b"\r",
                "v": b"\v",
            }.get(nxt, nxt.encode())
            i += 2
            continue
        raw += p[i].encode()
        i += 1
    return raw.decode("utf-8", "replace")


def diff_header_paths(line: str):
    """(old path, new path) of a "diff --git" header, plain or quoted; None if unreadable."""
    m = _QUOTED_DIFF_RX.match(line)
    if m:
        return _unquote(m.group(1)), _unquote(m.group(2))
    m = _DIFF_RX.match(line)
    return (m.group(1), m.group(2)) if m else None


def patch_lines(patch: str) -> list:
    """Patch lines split on "\n" only: a form feed or other separator inside a line is content."""
    return patch.split("\n")


_HUNK_RX = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

# Directories whose code is not the product: tests, docs, examples, benchmarks, CI, vendored code.
NON_SOURCE_DIRS = frozenset(
    """
test tests testing __tests__ __mocks__ spec specs testdata test_data fixture fixtures e2e doc docs
documentation example examples sample samples benchmark benchmarks bench .github .circleci .idea .vscode
.claude changelog.d release-notes releasenotes vendor third_party snapshot snapshots __snapshots__
generated __generated__
""".split()
)
# Exact basenames of build and tooling scripts written in a code language.
NON_SOURCE_NAMES = frozenset(
    {"setup.py", "noxfile.py", "manage.py", "conftest.py", "fabfile.py", "build.gradle.kts", "settings.gradle.kts"}
)
# test_x.py, test.js, tests.rs, x_test.go, x_tests.rs, x.test.ts, x.spec.js, x_spec.rb, x.stories.tsx, x_SUITE.erl.
_TEST_NAME_RX = re.compile(
    r"^test_.*|^tests?\.[^.]+$|.*_tests?\.[^.]+$|.*\.(test|tests|spec|stories|e2e)\.[^.]+$|.*_spec\.[^.]+$"
    r"|.*_SUITE\.erl$",
    re.I,
)
# Generated code: protobuf, deepcopy, designer and source-generator output, minified bundles.
_GENERATED_NAME_RX = re.compile(
    r"^zz_generated\..+|.+\.pb(\.gw)?\.go$|.+\.pb\.(cc|h)$|.+_pb2(_grpc)?\.pyi?$|.+\.designer\.(cs|vb)$"
    r"|.+\.g\.(i\.)?(cs|dart)$|.+\.freezed\.dart$|.+\.min\.(js|css)$",
    re.I,
)
# FooTest.java / FooTests.cs / TestFoo.kt: "Test" as its own CamelCase word (case-sensitive, so Latest.java is code).
_CAMEL_TEST_RX = re.compile(r"^(Test[A-Z0-9_].*|.*[a-z0-9_]Tests?)\.(java|kt|cs|scala|swift|groovy)$")


CODE_EXTS = frozenset(
    """
.py .pyi .pyx .go .ts .tsx .mts .cts .js .jsx .mjs .cjs .vue .svelte .astro .rs .java .kt .kts .scala .rb .php
.cs .fs .vb .c .h .cc .cpp .cxx .hpp .hh .hxx .mm .m .swift .dart .ex .exs .erl .hrl .lua .jl .clj .cljs .cljc
.ml .mli .r .hs .zig .nim .pl .pm .groovy .elm .gleam .v .sol .cu .cuh .ino
.proto .g4 .pest .graphql .gql .sql
.wgsl .glsl .hlsl .vert .frag .metal .shader
.css .scss .sass .less .html .htm .xaml .razor .cshtml .twig .ejs .erb .hbs .jinja .jinja2 .slint .qml
""".split()
)
MAX_GOLD_BYTES = 1_000_000  # the tools refuse larger files: such a file is neutral, never gold


def is_source_path(path: str) -> bool:
    """True for code files (known code extension) that are not tests, docs, build scripts or dotfiles.

    Rules are exact: whole directory names, whole basenames and test-file suffixes,
    never a prefix of a name (context.go, version.py and changeset.go are code).
    """
    parts = path.split("/")
    name = parts[-1]
    ext = name[name.rfind(".") :].lower() if "." in name else ""
    if ext not in CODE_EXTS or name.startswith("."):
        return False
    if any(d.lower() in NON_SOURCE_DIRS for d in parts[:-1]):
        return False
    if name.lower() in NON_SOURCE_NAMES:
        return False
    return not (_TEST_NAME_RX.match(name) or _CAMEL_TEST_RX.match(name) or _GENERATED_NAME_RX.match(name))


def parse_patch(patch: str) -> dict:
    """Map old-side path -> {"lines": set of gold old lines, "new": bool, "deleted": bool}."""
    files: dict = {}
    cur = None
    old = 0
    prev_minus = False
    in_hunk = False
    for line in patch_lines(patch):
        if line.startswith("diff --git "):
            cur, new_path = diff_header_paths(line) or (None, None)
            if cur is not None:
                files[cur] = {"lines": set(), "new": False, "deleted": False, "new_path": new_path}
            in_hunk = False
            continue
        if cur is None:
            continue
        if not in_hunk:
            if line.startswith("new file mode"):
                files[cur]["new"] = True
            elif line.startswith("deleted file mode"):
                files[cur]["deleted"] = True
        m = _HUNK_RX.match(line)
        if m:
            old = int(m.group(1))
            old_len = int(m.group(2)) if m.group(2) is not None else 1
            if old_len == 0:
                old += 1  # zero-length old side: header names the line *before* the insertion
            prev_minus = False
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("-"):
            files[cur]["lines"].add(old)
            old += 1
            prev_minus = True
        elif line.startswith("+"):
            if not prev_minus:  # pure insertion before old line `old`
                files[cur]["lines"].update({max(old - 1, 1), old})
        elif line.startswith("\\"):
            continue
        else:
            old += 1
            prev_minus = False
    return files


def to_ranges(lines) -> list:
    out: list = []
    for n in sorted(lines):
        if out and n <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], n)
        else:
            out.append([n, n])
    return out


def gold_from_patch(
    patch: str, nlines: dict | None = None, source_only: bool = True, sizes: dict | None = None
) -> list:
    """Gold entries [{"path", "ranges"}] for existing (source) files the patch touches.

    A file the patch deletes is gold as a file ({"path", "ranges": [], "deleted": True}):
    finding it counts, but it stays out of the line metrics. `nlines` (path -> line
    count of the old file) clips anchors past the end of file. `sizes` (path -> bytes
    of the old file) drops files over MAX_GOLD_BYTES.
    """
    gold = []
    for path, info in parse_patch(patch).items():
        if info["new"]:
            continue
        if source_only and not is_source_path(path):
            continue
        if sizes and sizes.get(path, 0) > MAX_GOLD_BYTES:
            continue
        if info["deleted"]:
            gold.append({"path": path, "ranges": [], "deleted": True})
            continue
        if not info["lines"]:
            continue
        lines = info["lines"]
        if nlines and path in nlines:
            n = max(nlines[path], 1)
            lines = {min(x, n) for x in lines}
        gold.append({"path": path, "ranges": to_ranges(lines)})
    return gold


def neutral_paths(patch: str, gold: list) -> list:
    """Existing files the patch touches that are not gold (tests, docs, configuration,
    generated or oversized code): citing them is neither a hit nor a false positive."""
    gold_paths = {g["path"] for g in gold}
    return sorted(p for p, info in parse_patch(patch).items() if not info["new"] and p not in gold_paths)
