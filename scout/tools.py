"""Read-only scout tools (grep, glob, read) over a directory tree.

Pure standard library. Every tool returns a string; problems come back as
"Error: ..." messages, never as exceptions, so a model can read them. Nothing
outside the root is visible: absolute paths, ".." segments and symlinks that
resolve outside the root are rejected, and error messages never contain the
local root path.

Determinism: the output of a call depends only on the tree and the arguments,
never on the clock or the machine's load. grep stops at the match limit and says
"more than N" without counting the rest; glob stops at the path limit the same
way. The work of a call is bounded by the bytes and files (or entries) it scans,
in a fixed (sorted) order; reaching that budget gives a partial result that says
so. `Tools.run` (what the episode loop calls) executes each call in a fresh Python
subprocess killed after `timeout` seconds (10 by default): a safety net for
catastrophic regular expressions or globs only, never reached by ordinary calls.

Operations: one call may carry several operations, `grep` and `glob` through a
`patterns` list and `read` through a `ranges` list of {path, start, end}; a
scalar `pattern` or `path` is one more operation, run first. `plan_ops` splits
a call into single operations, `Tools.run_ops` runs at most `budget` of them
(each in its own subprocess with its own time limit) and says how many it
dropped, and `format_ops` joins their outputs under one header per operation.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

SKIP_DIRS = frozenset({".git"})  # everything git tracks is visible; only git's own directory is hidden
MAX_FILE_BYTES = 1_000_000
MAX_LINE_CHARS = 300
TOOL_TIMEOUT = 10.0  # hard limit per tool call, in seconds: a safety net for pathological patterns
MAX_SCAN_BYTES = 96_000_000  # grep reads at most this many characters of text per call
MAX_SCAN_FILES = 40_000  # grep opens at most this many files per call
MAX_SCAN_ENTRIES = 200_000  # glob looks at most at this many paths per call
WORKER_MEMORY = 1_500_000_000  # address-space limit of the worker process, bytes
TIMEOUT_MESSAGE = (
    "Error: the tool call took longer than {t:g} seconds and was stopped. "
    "Use a simpler pattern or restrict it with glob."
)
OP_WORKERS = 4  # operations of one call run in at most this many subprocesses at a time
MAX_HEADER_CHARS = 200


def split_lines(text: str) -> list:
    """Lines as git counts them: split on "\n" only, no empty line after a final newline."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


class _Reject(Exception):
    pass


def glob_to_regex(pat: str) -> str:
    """Translate a glob (with **, {a,b}, [..]) to a regex over '/'-separated paths.

    "dir/**/x" matches "dir/x" too: "**/" stands for zero or more directories.
    """
    out, i = "", 0
    while i < len(pat):
        if pat.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pat.startswith("**", i):
            out += ".*"
            i += 2
        elif pat[i] == "*":
            out += "[^/]*"
            i += 1
        elif pat[i] == "?":
            out += "[^/]"
            i += 1
        elif pat[i] == "{" and "}" in pat[i:]:
            j = pat.index("}", i)
            out += "(?:" + "|".join(glob_to_regex(x) for x in pat[i + 1 : j].split(",")) + ")"
            i = j + 1
        elif pat[i] == "[":
            j = pat.find("]", i + 1)
            if j == -1:
                out += re.escape(pat[i])
                i += 1
            else:
                body = pat[i + 1 : j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out += "[" + body + "]"
                i = j + 1
        else:
            out += re.escape(pat[i])
            i += 1
    return out


def _clean_pattern(pat: str) -> str:
    pat = pat.strip()
    if pat.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", pat):
        raise _Reject("absolute paths are not allowed; use paths relative to the repository root")
    while pat.startswith("./"):
        pat = pat[2:]
    if ".." in re.split(r"[/\\]", pat):
        raise _Reject("'..' is not allowed; the repository root is the top")
    return pat


class Tools:
    """grep / glob / read confined to `root`."""

    def __init__(
        self,
        root,
        max_matches: int = 60,
        max_paths: int = 80,
        max_lines: int = 200,
        timeout: float = TOOL_TIMEOUT,
        max_scan_bytes: int = MAX_SCAN_BYTES,
        max_scan_files: int = MAX_SCAN_FILES,
        max_scan_entries: int = MAX_SCAN_ENTRIES,
        max_line_chars: int = MAX_LINE_CHARS,
        max_op_chars: int | None = None,
    ):
        self.root = os.path.realpath(os.fspath(root))
        self.max_matches = max_matches
        self.max_paths = max_paths
        self.max_lines = max_lines
        self.timeout = timeout
        self.max_scan_bytes = max_scan_bytes
        self.max_scan_files = max_scan_files
        self.max_scan_entries = max_scan_entries
        self.max_line_chars = max_line_chars  # characters of a line shown by grep and read
        self.max_op_chars = max_op_chars  # characters of one operation's output (None: no cap)

    def limits(self) -> dict:
        """Every limit that shapes a call's output (stored in the run signature). The cap per
        operation is listed only when set, so the default limits keep the signature they had."""
        out = {
            "max_matches": self.max_matches,
            "max_paths": self.max_paths,
            "max_lines": self.max_lines,
            "timeout": self.timeout,
            "max_scan_bytes": self.max_scan_bytes,
            "max_scan_files": self.max_scan_files,
            "max_scan_entries": self.max_scan_entries,
            "max_file_bytes": MAX_FILE_BYTES,
            "max_line_chars": self.max_line_chars,
        }
        if self.max_op_chars is not None:
            out["max_op_chars"] = self.max_op_chars
        return out

    # -- helpers -----------------------------------------------------------
    def _resolve(self, rel: str) -> str:
        if not isinstance(rel, str):
            raise _Reject("path must be a string")
        rel = _clean_pattern(rel)
        full = os.path.realpath(os.path.join(self.root, rel))
        if full != self.root and not full.startswith(self.root + os.sep):
            raise _Reject("path is outside the repository")
        return full

    def iter_entries(self):
        """Yield (relpath, is_dir) for every non-symlink entry, sorted, skipping SKIP_DIRS."""
        for dp, dns, fns in os.walk(self.root):
            keep = []
            for d in sorted(dns):
                if d in SKIP_DIRS or os.path.islink(os.path.join(dp, d)):
                    continue
                keep.append(d)
            dns[:] = keep
            reldir = os.path.relpath(dp, self.root)
            for d in keep:
                yield (d if reldir == "." else f"{reldir}/{d}"), True
            for fn in sorted(fns):
                full = os.path.join(dp, fn)
                if os.path.islink(full):
                    continue
                yield (fn if reldir == "." else f"{reldir}/{fn}"), False

    def iter_files(self):
        for rel, is_dir in self.iter_entries():
            if not is_dir:
                yield rel

    @staticmethod
    def _filter_matches(rel: str, pat: str) -> bool:
        if not pat:
            return True
        if not any(c in pat for c in "*?[{"):  # plain file or directory path: prefix match
            p = pat.strip("/")
            return p in ("", ".") or rel == p or rel.startswith(p + "/")
        try:
            if re.fullmatch(glob_to_regex(pat), rel):
                return True
        except re.error:
            return False
        if "/" not in pat:  # bare "*.py" filters by basename at any depth
            return fnmatch.fnmatchcase(rel.rsplit("/", 1)[-1], pat)
        return False

    @staticmethod
    def _is_text(full: str) -> bool:
        try:
            if os.path.getsize(full) > MAX_FILE_BYTES:
                return False
            with open(full, "rb") as f:
                return b"\0" not in f.read(8192)
        except OSError:
            return False

    # -- tools -------------------------------------------------------------
    def grep(self, pattern, glob=None) -> str:
        if not isinstance(pattern, str) or not pattern:
            return "Error: pattern must be a non-empty string"
        try:
            flt = _clean_pattern(glob) if glob else None
        except _Reject as e:
            return f"Error: {e}"
        if glob is not None and not isinstance(glob, str):
            return "Error: glob must be a string"
        try:
            rx = re.compile(pattern)
        except re.error:
            pattern = re.escape(pattern)
            rx = re.compile(pattern)
        # Whole-file prefilter: a file with no multiline match has no matching line.
        # \A and \Z mean "line start/end" per line but "file start/end" here, so skip it then.
        pre = None if ("\\A" in pattern or "\\Z" in pattern) else re.compile(pattern, rx.flags | re.M)
        out, more, files, chars, budget = [], False, 0, 0, False
        for rel in self.iter_files():
            if not self._filter_matches(rel, flt):
                continue
            if files >= self.max_scan_files or chars >= self.max_scan_bytes:
                budget = True
                break
            files += 1
            text = self._read_text(os.path.join(self.root, rel))
            if text is None:
                continue
            chars += len(text)
            if pre is not None and not pre.search(text):
                continue
            for i, line in enumerate(split_lines(text), 1):
                if rx.search(line):
                    if len(out) == self.max_matches:
                        more = True
                        break
                    out.append(f"{rel}:{i}: {line.rstrip()[: self.max_line_chars]}")
            if more:
                break
        note = ""
        if more:
            note = (
                f"\n[more than {self.max_matches} matches; showing the first {self.max_matches}. "
                "Narrow the pattern or restrict it with glob.]"
            )
        elif budget:
            note = (
                f"\n[search stopped after scanning {files} files ({chars // 1_000_000} MB); results are "
                "partial. Restrict it with glob.]"
            )
        if not out:
            return ("No matches." + note).replace("\n", " ")
        return "\n".join(out) + note

    @staticmethod
    def _read_text(full: str):
        """File contents as text, or None for binary, oversized or unreadable files."""
        try:
            if os.path.getsize(full) > MAX_FILE_BYTES:
                return None
            with open(full, "rb") as f:
                data = f.read(MAX_FILE_BYTES + 1)
        except OSError:
            return None
        if len(data) > MAX_FILE_BYTES or b"\0" in data[:8192]:
            return None
        # CRLF files: "$" must match at the end of a line; numbering is unchanged (split on "\n" only)
        return data.decode("utf-8", errors="replace").replace("\r\n", "\n")

    def glob(self, pattern) -> str:
        if not isinstance(pattern, str) or not pattern.strip():
            return "Error: pattern must be a non-empty string"
        try:
            pat = _clean_pattern(pattern).rstrip("/")
        except _Reject as e:
            return f"Error: {e}"
        try:
            rx = re.compile(glob_to_regex(pat))
        except re.error:
            return "Error: invalid glob pattern"
        res, more, budget = self._list(self.iter_entries(), lambda rel: rx.fullmatch(rel))
        if not res and not more and not budget and "/" not in pat:  # forgiving: bare name matches basenames
            res, more, budget = self._list(
                ((rel, False) for rel in self.iter_files()),
                lambda rel: fnmatch.fnmatchcase(rel.rsplit("/", 1)[-1], pat),
            )
        note = ""
        if more:
            note = f"\n[more than {self.max_paths} paths; showing the first {self.max_paths}. Narrow the pattern.]"
        elif budget:
            note = f"\n[listing stopped after {self.max_scan_entries} paths; results are partial. Narrow the pattern.]"
        if not res:
            return ("No files matched." + note).replace("\n", " ")
        return "\n".join(res) + note

    def _list(self, entries, match) -> tuple:
        """(paths, more than max_paths, scan budget reached) over (rel, is_dir) entries in order."""
        res, n = [], 0
        for rel, d in entries:
            n += 1
            if n > self.max_scan_entries:
                return res, False, True
            if match(rel):
                if len(res) == self.max_paths:
                    return res, True, False
                res.append(rel + ("/" if d else ""))
        return res, False, False

    def read(self, path, start=1, end=None) -> str:
        try:
            full = self._resolve(path)
        except _Reject as e:
            return f"Error: {e}"
        shown = path.strip()
        if not os.path.exists(full):
            return f"Error: file not found: {shown}"
        if os.path.isdir(full):
            ents = []
            for e in sorted(os.listdir(full)):
                p = os.path.join(full, e)
                if e in SKIP_DIRS or os.path.islink(p):
                    continue
                ents.append(e + ("/" if os.path.isdir(p) else ""))
            return "Directory listing:\n" + "\n".join(ents[: self.max_paths])
        if not self._is_text(full):
            return "Error: binary or very large file"
        try:
            start = 1 if start in (None, "") else int(start)
            end = None if end in (None, "") else int(end)
        except (TypeError, ValueError):
            return "Error: start and end must be integers"
        start = max(start, 1)
        if end is None or end < start:
            end = start + self.max_lines - 1
        trunc = end - start + 1 > self.max_lines
        end = min(end, start + self.max_lines - 1)
        text = self._read_text(full)
        if text is None:
            return "Error: could not read file"
        lines = split_lines(text)
        n = len(lines)
        if start > n:
            return f"[file has {n} lines]"
        last = min(end, n)
        body = "".join(f"{i}: {lines[i - 1].rstrip()[: self.max_line_chars]}\n" for i in range(start, last + 1))
        note = f"; truncated to {self.max_lines} lines" if trunc else ""
        return body + f"[lines {start}-{last} of {n}{note}]"

    def run(self, name, args, budget: int | None = None) -> str:
        """Run every operation of one tool call (at most `budget`) and return the model-facing text."""
        return format_ops(name, self.run_ops(name, args, budget))

    def run_ops(self, name, args, budget: int | None = None) -> dict:
        """Split a call into operations (plan_ops) and run at most `budget` of them, in order.

        Returns {"error": message or None, "listed": whether the call used a list argument,
        "ops": [(single-operation arguments, output)], "dropped": operations not run}.
        Each operation runs in its own subprocess killed after `self.timeout` seconds.
        """
        plan = plan_ops(name, args)
        if isinstance(plan, str):
            return {"error": plan, "listed": False, "ops": [], "dropped": 0}
        ops, listed = plan
        keep = ops if budget is None else ops[: max(budget, 0)]
        if len(keep) > 1:
            with ThreadPoolExecutor(min(OP_WORKERS, len(keep))) as ex:
                outs = list(ex.map(lambda a: self._run_one(name, a), keep))
        else:
            outs = [self._run_one(name, a) for a in keep]
        return {
            "error": None,
            "listed": listed,
            "ops": list(zip(keep, outs, strict=False)),
            "dropped": len(ops) - len(keep),
        }

    def _run_one(self, name, args) -> str:
        """Run one single-operation call in a subprocess killed after `self.timeout` seconds."""
        if not isinstance(args, dict):
            return "Error: arguments must be a JSON object"
        job = {
            "root": self.root,
            "limits": [
                self.max_matches,
                self.max_paths,
                self.max_lines,
                self.timeout,
                self.max_scan_bytes,
                self.max_scan_files,
                self.max_scan_entries,
                self.max_line_chars,
                self.max_op_chars,
            ],
            "timeout": self.timeout,
            "name": name,
            "args": args,
        }
        try:
            payload = json.dumps(job)
        except Exception:  # unserializable, huge integers, deep nesting: never a harness crash
            return "Error: arguments must be a JSON object"
        try:
            p = subprocess.Popen(
                [sys.executable, "-I", "-S", os.path.abspath(__file__)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            return "Error: the tool could not be started"
        try:
            out, _ = p.communicate(payload.encode(), timeout=self.timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            return TIMEOUT_MESSAGE.format(t=self.timeout)
        if p.returncode:
            return "Error: the tool call failed (out of memory or time)"
        try:
            res = json.loads(out)
        except ValueError:
            return "Error: the tool call failed"
        return res if isinstance(res, str) else "Error: the tool call failed"

    def run_inline(self, name, args) -> str:
        """One single-operation call in this process (no time limit; used by the worker), its
        output cut at `max_op_chars` when that is set."""
        out = self._dispatch(name, args)
        cap = self.max_op_chars
        if cap is not None and len(out) > cap:
            out = out[:cap] + f"\n[output cut at {cap} characters; ask for fewer lines or a narrower pattern]"
        return out

    def _dispatch(self, name, args) -> str:
        if not isinstance(args, dict):
            return "Error: arguments must be a JSON object"
        try:
            if name == "grep":
                return self.grep(args.get("pattern"), grep_glob(args))
            if name == "glob":
                return self.glob(args.get("pattern"))
            if name == "read":
                return self.read(args.get("path"), args.get("start", 1), args.get("end"))
        except Exception as e:  # last line of defence: tools never raise
            return f"Error: {type(e).__name__}"
        return f"Error: unknown tool {name!r}; available: grep, glob, read"


def grep_glob(args: dict):
    """The file filter of a grep call: `glob`, or the `path_glob` / `path` some models send instead."""
    g = args.get("glob")
    if g is None:
        g = args.get("path_glob") or args.get("path")
    return g


def _as_list(value, key: str):
    """A list argument as a list: a list stays, a lone string becomes [string], None becomes []."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [value]
    return f"Error: {key} must be a list"


def plan_ops(name, args):
    """Split one tool call into single operations: ([single-operation arguments], listed) or an error message.

    grep  `pattern` and every item of `patterns`, all with the call's `glob`
    glob  `pattern` and every item of `patterns`
    read  {path, start, end} and every item of `ranges` (an object, or a bare path string)
    `listed` is whether the call used a list argument: its output then gets a header per operation.
    A call with no operation is one operation with the missing value, so the tool explains the error.
    """
    if not isinstance(args, dict):
        return "Error: arguments must be a JSON object"
    if name in ("grep", "glob"):
        items = _as_list(args.get("patterns"), "patterns")
        if isinstance(items, str):
            return items
        pats = ([args["pattern"]] if args.get("pattern") is not None else []) + items
        if not pats:
            pats = [args.get("pattern")]
        if name == "grep":
            g = grep_glob(args)
            ops = [{"pattern": p} if g is None else {"pattern": p, "glob": g} for p in pats]
        else:
            ops = [{"pattern": p} for p in pats]
        return ops, "patterns" in args
    if name == "read":
        items = _as_list(args.get("ranges"), "ranges")
        if isinstance(items, str):
            return items
        ops = []
        if args.get("path") is not None or not items:
            ops.append({k: args.get(k) for k in ("path", "start", "end") if k in args or k == "path"})
        for it in items:
            if isinstance(it, str):
                ops.append({"path": it})
            elif isinstance(it, dict):
                ops.append({"path": it.get("path"), **{k: it[k] for k in ("start", "end") if k in it}})
            else:
                ops.append({"path": None})
        return ops, "ranges" in args
    return [args], False  # unknown tool: one operation, which run_inline answers with an error


def op_header(name, op: dict) -> str:
    """One line naming an operation, above its output."""

    def show(v):
        txt = json.dumps(v, ensure_ascii=False) if isinstance(v, str) else json.dumps(v, default=str)
        return txt if len(txt) <= MAX_HEADER_CHARS else txt[:MAX_HEADER_CHARS] + "..."

    if name == "grep":
        g = op.get("glob")
        return f"=== grep {show(op.get('pattern'))}" + (f" in {show(g)}" if g is not None else "") + " ==="
    if name == "glob":
        return f"=== glob {show(op.get('pattern'))} ==="
    if name == "read":
        path = op.get("path")
        path = path if isinstance(path, str) and len(path) <= MAX_HEADER_CHARS else show(path)
        a, b = op.get("start"), op.get("end")
        span = "" if a is None and b is None else f":{'' if a is None else a}-{'' if b is None else b}"
        return f"=== read {path}{span} ==="
    return f"=== {name} ==="


def format_ops(name, res: dict, budget_note: str | None = None) -> str:
    """The model-facing text of a call run by Tools.run_ops: a plain output for one scalar
    operation, otherwise one header per operation, and a note on the operations dropped."""
    if res["error"]:
        return res["error"]
    ops = res["ops"]
    if len(ops) == 1 and not res["listed"] and not res["dropped"]:
        return ops[0][1]
    parts = [f"{op_header(name, a)}\n{out}" for a, out in ops]
    if res["dropped"]:
        parts.append(budget_note or f"[{res['dropped']} more operation(s) of this call were not run.]")
    return "\n\n".join(parts)


def tool_specs(max_matches: int = 60, max_paths: int = 80, max_lines: int = 200) -> list:
    """The tool declarations, with the limits they state (the defaults give TOOL_SPECS)."""
    return [
        {
            "type": "function",
            "function": {
                "name": "grep",
                "description": (
                    "Search file contents with Python regular expressions. Give one pattern, or several in "
                    f"patterns to run them all in one call (each pattern is one operation). Returns up to {max_matches} "
                    "matches per pattern as path:line: text."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Regular expression to search for."},
                        "patterns": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Several regular expressions, each searched separately.",
                        },
                        "glob": {
                            "type": "string",
                            "description": 'Optional glob or directory to restrict files, e.g. "src/**/*.py", "*.go" or "src/api".',
                        },
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "glob",
                "description": (
                    "List files and directories matching a glob relative to the repository root (supports ** "
                    "and {a,b}). Give one pattern, or several in patterns (each is one operation). Returns up "
                    f"to {max_paths} paths per pattern."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": 'Glob pattern, e.g. "src/**/*.py" or "*".'},
                        "patterns": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Several glob patterns.",
                        },
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": (
                    "Read files with line numbers, from line start to line end inclusive (at most "
                    f"{max_lines} lines "
                    "per range). Give one path, or several ranges to read them all in one call (each range is "
                    "one operation)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path relative to the repository root."},
                        "start": {"type": "integer", "description": "1-based first line (default 1)."},
                        "end": {
                            "type": "integer",
                            "description": f"Last line, inclusive (default start+{max_lines - 1}).",
                        },
                        "ranges": {
                            "type": "array",
                            "description": "Several reads, each {path, start, end}.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string"},
                                    "start": {"type": "integer"},
                                    "end": {"type": "integer"},
                                },
                                "required": ["path"],
                            },
                        },
                    },
                },
            },
        },
    ]


TOOL_SPECS = tool_specs()


def _worker_main():
    """Subprocess entry point for Tools.run: one JSON job on stdin, the output string on stdout."""
    job = json.loads(sys.stdin.buffer.read())
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (WORKER_MEMORY, WORKER_MEMORY))
        cpu = int(job["timeout"]) + 2
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    except (ImportError, ValueError, OSError):
        pass
    t = Tools(job["root"], *job["limits"])
    out = t.run_inline(job["name"], job["args"])
    sys.stdout.write(json.dumps(out))


if __name__ == "__main__":
    _worker_main()
