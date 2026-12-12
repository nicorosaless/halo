"""Counting rules of the diagnosis. Pure functions over stored episode records; standard library only.

Definitions (the same as scout.train.turn_coverage, which the dense reward uses):

  surfaced   the gold path appears whole in the output of an executed operation: a grep match line that
             starts with "path:<line>:", a glob output line equal to the path, a successful read of the
             file, or a read of a directory that lists it. The top-level listing of the first message counts
             as surfaced (turn 0). A path inside match text, or only in the issue text, does not count.
  read       a read operation on the gold file that showed at least one numbered line.
  gold lines the grader's gold regions (scout.grade.gold_regions: hunks 10 lines apart or closer merged, the
             lines between them included), clipped to nothing else. "Gold lines read" means at least one
             line of a gold region was among the lines a read showed (footer "[lines A-B of N]", or the
             numbered lines before a cut).
  cited      the path is among the grader's parsed citations (first 8 files, 6 ranges each).
  hit        a cited range (or a citation without a range, which stands for the whole file) overlaps a
             gold region.

Funnel stage of one gold file in one episode, the furthest of:
  cited_hit, cited_miss                cited (whatever was explored)
  gold_lines_read_not_cited            not cited, a gold line was shown by a read
  read_no_gold_lines                   not cited, read, but no gold line shown
  surfaced_not_read                    not cited, path surfaced, never read
  never_surfaced                       none of the above
"""

from __future__ import annotations

import itertools
import json
import re

from scout import grade as G
from scout.train.turn_coverage import _lines_shown, _read_path, op_findings

STAGES = (
    "never_surfaced",
    "surfaced_not_read",
    "read_no_gold_lines",
    "gold_lines_read_not_cited",
    "cited_miss",
    "cited_hit",
)
TOOLS = ("grep", "glob", "read")


# ------------------------------------------------------------------ intervals


def expand(intervals) -> set:
    return {x for a, b in intervals or () for x in range(int(a), int(b) + 1)}


def to_intervals(lines) -> list:
    out: list = []
    for x in sorted(lines):
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return out


def cap_intervals(intervals, k: int) -> list:
    """At most k intervals: the two with the smallest gap are joined until k remain (the lines between join)."""
    ivs = [list(x) for x in sorted(intervals)]
    while len(ivs) > k:
        i = min(range(len(ivs) - 1), key=lambda j: ivs[j + 1][0] - ivs[j][1])
        ivs[i] = [ivs[i][0], max(ivs[i][1], ivs[i + 1][1])]
        del ivs[i + 1]
    return ivs


def gold_paths(gold) -> list:
    return list(dict.fromkeys(G.normalize_path(g["path"]) for g in gold))


def gold_region_map(gold) -> dict:
    """{path: merged gold regions} for the files the patch keeps (the grader's gold lines)."""
    deleted = {G.normalize_path(g["path"]) for g in gold if g.get("deleted")}
    iv: dict = {}
    for g in gold:
        p = G.normalize_path(g["path"])
        if p not in deleted:
            iv.setdefault(p, []).extend([int(a), int(b)] for a, b in g["ranges"])
    return G.gold_regions(iv)


# ------------------------------------------------------------------ operations


def executed(tool_calls) -> list:
    """The operation records the harness ran (calls refused for the budget or malformed have no "op")."""
    return [c for c in tool_calls or [] if "op" in c and isinstance(c.get("args"), dict)]


def op_key(op: dict) -> str:
    return json.dumps([op.get("name"), op.get("args")], sort_keys=True, default=str)


_MATCH_LINE_RX = re.compile(r"^.+?:\d+: ", re.M)


def op_outcome(op: dict) -> dict:
    """What one executed operation returned: error, timeout, empty, truncated, item count, lines shown."""
    name, out = op.get("name"), op.get("output")
    out = out if isinstance(out, str) else ""
    args = op.get("args") if isinstance(op.get("args"), dict) else {}
    res = {
        "error": out.startswith("Error"),
        "timeout": out.startswith("Error: the tool call took longer"),
        "empty": False,
        "truncated": False,
        "items": 0,
        "lines": set(),
        "directory": False,
    }
    if res["error"]:
        return res
    if name == "grep":
        res["empty"] = out.startswith("No matches.")
        res["truncated"] = "\n[more than " in out or "results are partial" in out
        res["items"] = 0 if res["empty"] else len(_MATCH_LINE_RX.findall(out))
    elif name == "glob":
        res["empty"] = out.startswith("No files matched.")
        res["truncated"] = "\n[more than " in out or "results are partial" in out
        res["items"] = 0 if res["empty"] else len([x for x in out.split("\n") if x and not x.startswith("[")])
    elif name == "read":
        if out.startswith("Directory listing:"):
            res["directory"] = True
            res["items"] = len([x for x in out.split("\n")[1:] if x])
            res["empty"] = res["items"] == 0
        elif out.startswith("[file has "):
            res["empty"] = True
        else:
            res["lines"] = _lines_shown(out, args.get("start"))
            res["empty"] = not res["lines"]
            res["truncated"] = "; truncated to " in out.rsplit("\n", 1)[-1]
            res["items"] = len(res["lines"])
    return res


# ------------------------------------------------------------------ what the exploration found


def trace(tool_calls, gold, listing=()) -> dict:
    """First surfacing operation, lines shown and read status of every gold file.

    Returns {"first": {path: None or {"turn", "index"}}, "shown": {path: set}, "read": set of paths}. `index` is
    the position among executed operations; the top-level listing is turn 0, index -1."""
    want = gold_paths(gold)
    first: dict = {p: None for p in want}
    for p in set(listing) & set(want):
        first[p] = {"turn": 0, "index": -1}
    shown: dict = {p: set() for p in want}
    read: set = set()
    for i, op in enumerate(executed(tool_calls)):
        s, r = op_findings(op, want)
        for p in s:
            if first[p] is None:
                first[p] = {"turn": op.get("turn"), "index": i}
        for p, xs in r.items():
            if xs:
                read.add(p)
                shown[p] |= xs
    return {"first": first, "shown": shown, "read": read}


_GREP_LINE_RX = re.compile(r"^(.+?):(\d+): ", re.M)


def grep_hits(tool_calls) -> dict:
    """{path: line numbers} of every grep match line shown ("path:line: text"), over executed operations."""
    out: dict = {}
    for op in executed(tool_calls):
        if op.get("name") != "grep" or not isinstance(op.get("output"), str) or op["output"].startswith("Error"):
            continue
        for m in _GREP_LINE_RX.finditer(op["output"]):
            out.setdefault(m.group(1), set()).add(int(m.group(2)))
    return out


def surfaced_paths(tool_calls, listing=()) -> set:
    """Every file path an episode surfaced (same rules as for gold files, applied to all paths): grep match
    paths, glob output lines that are not directories, files read, entries of directories read, and the
    top-level listing's files."""
    out = {x for x in listing if not x.endswith("/")}
    for op in executed(tool_calls):
        o = op.get("output") if isinstance(op.get("output"), str) else ""
        if o.startswith("Error"):
            continue
        if op.get("name") == "grep":
            out |= {m.group(1) for m in _GREP_LINE_RX.finditer(o)}
        elif op.get("name") == "glob" and not o.startswith("No files"):
            out |= {x for x in o.split("\n") if x and not x.endswith("/") and not x.startswith("[")}
        elif op.get("name") == "read":
            path = _read_path(op["args"]) or ""
            if o.startswith("Directory listing:"):
                pre = "" if path == "" else path + "/"
                out |= {pre + e for e in o.split("\n")[1:] if e and not e.endswith("/")}
            elif not o.startswith("[file has"):
                out.add(path)
    return out


def named_in_text(path: str, text: str) -> bool:
    """The whole path appears in the text, not as part of a longer path."""
    return bool(re.search(r"(?<![\w./-])" + re.escape(path) + r"(?![\w/-])", text or ""))


def funnel(gold, entries, tr: dict, nlines=None) -> dict:
    """{path: stage} for every gold file (see the module doc)."""
    regions = gold_region_map(gold)
    pred, _ = G.line_intervals(entries, gold, nlines)
    cited = {e["path"] for e in entries}
    out = {}
    for p in gold_paths(gold):
        reg = regions.get(p)
        region_lines = expand(reg) if reg else set()
        lines_read = bool(tr["shown"][p] & region_lines) if reg else p in tr["read"]
        if p in cited:
            hit = G._overlap(pred.get(p, []), reg) > 0 if reg else True
            out[p] = "cited_hit" if hit else "cited_miss"
        elif lines_read:
            out[p] = "gold_lines_read_not_cited"
        elif p in tr["read"]:
            out[p] = "read_no_gold_lines"
        elif tr["first"][p] is not None:
            out[p] = "surfaced_not_read"
        else:
            out[p] = "never_surfaced"
    return out


# ------------------------------------------------------------------ budget


def budget(tool_calls, gold, max_turns: int = 4) -> dict:
    """Per-turn use of the operation budget (keys "1".."max_turns")."""
    gp = set(gold_paths(gold))
    turns = {
        str(t): {
            "ops": 0,
            **{k: 0 for k in TOOLS},
            "other": 0,
            "error": 0,
            "timeout": 0,
            "empty": 0,
            "duplicate": 0,
            "grep_truncated": 0,
            "glob_truncated": 0,
            "read_truncated": 0,
            "reads_file": 0,
            "reads_dir": 0,
            "reads_nongold": 0,
            "reads_no_new_line": 0,
            "lines_read": 0,
            "calls_refused": 0,
            "calls_over_budget": 0,
            "ops_dropped": 0,
        }
        for t in range(1, max_turns + 1)
    }
    seen_keys: set = set()
    seen_lines: dict = {}
    for c in tool_calls or []:
        t = str(c.get("turn"))
        if t not in turns:
            continue
        row = turns[t]
        if "op" not in c or not isinstance(c.get("args"), dict):
            row["calls_refused"] += 1
            if "operations per turn is used up" in (c.get("output") or ""):
                row["calls_over_budget"] += 1
            continue
        row["ops"] += 1
        name = c.get("name")
        row[name if name in TOOLS else "other"] += 1
        row["ops_dropped"] += int(c.get("dropped") or 0)
        o = op_outcome(c)
        row["error"] += o["error"]
        row["timeout"] += o["timeout"]
        row["empty"] += o["empty"] and not o["error"]
        k = op_key(c)
        row["duplicate"] += k in seen_keys
        seen_keys.add(k)
        if name == "grep":
            row["grep_truncated"] += o["truncated"]
        elif name == "glob":
            row["glob_truncated"] += o["truncated"]
        elif name == "read" and not o["error"]:
            if o["directory"]:
                row["reads_dir"] += 1
                continue
            path = _read_path(c["args"])
            row["reads_file"] += 1
            row["read_truncated"] += o["truncated"]
            row["reads_nongold"] += path not in gp
            row["lines_read"] += len(o["lines"])
            old = seen_lines.setdefault(path, set())
            row["reads_no_new_line"] += not (o["lines"] - old)
            old |= o["lines"]
    return turns


# ------------------------------------------------------------------ scoring and oracles


def score(entries, gold, neutral=(), nlines=None) -> dict:
    """The grader's clean-pass metrics and reward for a list of parsed citations."""
    ep = {"gold": gold, "entries": list(entries), "neutral": list(neutral or ()), "nlines": nlines}
    m = G.grade_episode(ep)
    m["reward"] = G.reward(ep, m)
    return m


def oracle_candidates(
    gold, tr: dict, allow_surfaced: bool = False, named=(), max_ranges: int = G.MAX_RANGES, grep_lines=None
) -> dict:
    """{gold path: citation entries} an answer could give from what the exploration showed.

    A gold file with gold lines shown: exactly those lines (gold regions that a read showed). A gold file read
    with no gold line shown: one line it showed (the cheapest citation that still names the file). With
    `allow_surfaced`, a gold file only surfaced (or whose whole path is in `named`, e.g. the issue): the path
    without a range, which the grader scores as the whole file. With `grep_lines` ({path: line numbers of grep
    match lines shown}), those lines count as shown too, and a gold file with a grep match but no gold line shown
    is cited with one matched line."""
    if grep_lines:
        tr = dict(tr, shown={p: tr["shown"].get(p, set()) | grep_lines.get(p, set()) for p in tr["shown"]})
        tr["read"] = set(tr["read"]) | {p for p in tr["shown"] if tr["shown"][p]}
    regions = gold_region_map(gold)
    out = {}
    for p in gold_paths(gold):
        reg = regions.get(p)
        shown = tr["shown"].get(p, set())
        hits = shown & expand(reg) if reg else set()
        if hits:
            ivs = cap_intervals(to_intervals(hits), max_ranges)
            out[p] = [{"path": p, "start": a, "end": b} for a, b in ivs]
        elif p in tr["read"]:
            x = min(shown)
            out[p] = [{"path": p, "start": x, "end": x}]
        elif allow_surfaced and (tr["first"].get(p) is not None or p in set(named)):
            out[p] = [{"path": p, "start": None, "end": None}]
    return out


def best_answer(cands: dict, gold, neutral=(), nlines=None, exhaustive_up_to: int = 10) -> dict:
    """The highest reward over subsets of the candidate files (exhaustive up to `exhaustive_up_to` files,
    greedy forward selection above). An empty answer scores 0."""
    paths = list(cands)
    best = {"reward": 0.0, "files": [], "metrics": None}
    if not paths:
        return best

    def run(sub):
        m = score([e for p in sub for e in cands[p]], gold, neutral, nlines)
        return {"reward": m["reward"], "files": list(sub), "metrics": m}

    if len(paths) <= exhaustive_up_to:
        for k in range(1, len(paths) + 1):
            for sub in itertools.combinations(paths, k):
                r = run(sub)
                if r["reward"] > best["reward"] + 1e-12:
                    best = r
        return best
    chosen: list = []
    while True:
        step = None
        for p in paths:
            if p not in chosen:
                r = run(chosen + [p])
                if r["reward"] > (step or best)["reward"] + 1e-12:
                    step = r
        if step is None:
            return best
        best, chosen = step, step["files"]


def answer_variants(entries, gold, neutral=(), nlines=None, max_ranges: int = G.MAX_RANGES) -> dict:
    """Rewards of the model's own answer and of answers that fix one part of it.

    actual           the answer as given
    perfect_ranges   same files; every cited gold file's ranges replaced by its exact gold regions
    drop_wrong       same answer without the citations of files that are neither gold nor neutral
    files_perfect    file F1 and complete-and-tight set to 1, the line term as given (a term substitution)
    """
    regions = gold_region_map(gold)
    gp, neu = set(gold_paths(gold)), set(neutral or ())
    actual = score(entries, gold, neutral, nlines)
    fixed, done = [], set()
    for e in entries:
        p = e["path"]
        if p in gp:
            if p not in done:
                done.add(p)
                reg = regions.get(p)
                if reg:
                    fixed += [{"path": p, "start": a, "end": b} for a, b in cap_intervals(reg, max_ranges)]
                else:
                    fixed.append(dict(e))
        else:
            fixed.append(dict(e))
    pr = score(fixed, gold, neutral, nlines)
    dw = score([e for e in entries if e["path"] in gp or e["path"] in neu], gold, neutral, nlines)
    w = G.REWARD_WEIGHTS
    return {
        "actual": actual["reward"],
        "file_f1": actual["file_f1"],
        "line_f05": actual["line_f05"],
        "complete_and_tight": float(actual["complete_and_tight"]),
        "perfect_ranges": pr["reward"],
        "drop_wrong": dw["reward"],
        "files_perfect": w["file_f1"] + w["complete_and_tight"] + w["line_f05"] * actual["line_f05"],
    }


# ------------------------------------------------------------------ issue terms and search terms

_URL_RX = re.compile(r"\b[a-z][a-z0-9+.-]{1,20}://\S+|\bwww\.\S+", re.I)
_BACKTICK_RX = re.compile(r"`([^`\n]{2,120})`")
_DQUOTE_RX = re.compile(r"\"([^\"\n]{4,120})\"")
_SQUOTE_RX = re.compile(r"(?<![\w])'([^'\n]{4,120})'(?![\w])")
_PATH_RX = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)*[\w-][\w.-]*\.[A-Za-z][A-Za-z0-9]{0,5})(?![\w/])")
_IDENT_RX = re.compile(r"(?<![\w$])[A-Za-z_$][\w$]*(?:(?:\.|::|->)[A-Za-z_$][\w$]*)*")
TERM_KINDS = ("path", "code_span", "quoted", "identifier")
# File extensions that make a bare name with no directory a path ("config.yaml"); "Domain.Real" is not one.
SOURCE_EXTS = frozenset(
    "py pyi pyx js mjs cjs ts tsx jsx go rs java kt kts c h cc cpp cxx hpp hh cs rb php swift m mm scala sh bash "
    "zsh ps1 json yaml yml toml md rst txt xml html htm css scss sass less vue svelte sql proto gradle lua dart ex "
    "exs erl hrl hs ml mli r jl zig nim cmake mk ini cfg conf lock gd glsl hlsl wgsl cu cuh f90 pl pm tf hcl nix "
    "graphql gql csv ipynb bzl bazel properties plist xaml csproj razor cshtml erb haml jinja j2 tpl twig".split()
)


def code_like(tok: str) -> bool:
    """An identifier that is unlikely to be an English word: snake_case, camelCase, PascalCase with two capitals,
    letters with digits, or a qualified name (a.b, a::b, a->b)."""
    if len(tok) < 4:
        return False
    core = tok.strip("_$")
    if re.search(r"(?:\.|::|->)", tok):
        return True
    return (
        "_" in core
        or bool(re.search(r"[a-z][A-Z]", tok))
        or len(re.findall(r"[A-Z]", tok)) >= 2
        and bool(re.search(r"[a-z]", tok))
        or bool(re.search(r"[A-Za-z]", tok))
        and bool(re.search(r"\d", tok))
    )


def issue_terms(text: str, limit: int = 80) -> list:
    """[(term, kind)] a scout could search for, from an issue, in priority order (paths, code spans, quoted
    strings, code-like identifiers), without duplicates. Paths are file names with an extension, with or
    without directories."""
    text = _URL_RX.sub(" ", text or "")
    found: dict = {}

    def add(term, kind):
        term = term.strip()
        if len(term) >= 3 and "\n" not in term and term not in found:
            found[term] = kind

    spans = [m.group(1) for m in _BACKTICK_RX.finditer(text)]
    for m in _PATH_RX.finditer(text):
        p = m.group(1).strip(".")
        if "/" in p or p.rsplit(".", 1)[-1] in SOURCE_EXTS:
            if not re.fullmatch(r"(?:e\.g|i\.e|etc|vs)\.?", p, re.I) and re.search(r"[A-Za-z]", p.rsplit(".", 1)[0]):
                add(p, "path")
    for s in spans:
        add(s, "code_span")
    for m in itertools.chain(_DQUOTE_RX.finditer(text), _SQUOTE_RX.finditer(text)):
        add(m.group(1), "quoted")
    for m in _IDENT_RX.finditer(text):
        tok = m.group(0)
        if "." in tok and tok.rsplit(".", 1)[-1] in SOURCE_EXTS:
            continue  # a file name, already a path term
        if code_like(tok):
            add(tok, "identifier")
        for part in re.split(r"\.|::|->", tok):
            if part != tok and code_like(part):
                add(part, "identifier")
    return list(found.items())[:limit]


def regex_literals(pattern: str) -> list:
    """Literal pieces of a regular expression (escaped punctuation unescaped; classes, groups, quantifiers and
    alternation split pieces). "." stays a literal character, as models usually mean it."""
    out, cur, i = [], "", 0
    p = pattern or ""
    while i < len(p):
        c = p[i]
        if c == "\\" and i + 1 < len(p):
            n = p[i + 1]
            if n.isalnum():
                out.append(cur)
                cur = ""
            else:
                cur += n
            i += 2
            continue
        if c == "[":
            out.append(cur)
            cur = ""
            j = p.find("]", i + 1)
            i = len(p) if j < 0 else j + 1
            continue
        if c == "{":
            j = p.find("}", i + 1)
            if j > 0 and re.fullmatch(r"\d*,?\d*", p[i + 1 : j]):
                out.append(cur[:-1])  # the quantified character is not a sure literal
                cur = ""
                i = j + 1
                continue
        if c in "*+?":
            out.append(cur[:-1])
            cur = ""
        elif c in "^$()|{}":
            out.append(cur)
            cur = ""
        else:
            cur += c
        i += 1
    out.append(cur)
    return [x for x in out if len(x.strip()) >= 3]


def glob_literals(pattern: str) -> tuple:
    """(name pieces, directory pieces) of a glob: literal runs of at least 3 characters, the last path
    segment's pieces apart (extensions alone are not pieces)."""
    pattern = pattern or ""
    parts = pattern.strip("/").split("/")

    def pieces(seg):
        xs = re.split(r"[*?{}\[\],]+", seg)
        return [x for x in xs if len(x.strip(".")) >= 3 and not re.fullmatch(r"\.[A-Za-z0-9]{1,6}", x)]

    return pieces(parts[-1]), [x for seg in parts[:-1] for x in pieces(seg)]


def classify_op(op: dict, issue: str) -> str:
    """Kind of search term an operation used, relative to the issue text."""
    name = op.get("name")
    args = op.get("args") if isinstance(op.get("args"), dict) else {}
    low = (issue or "").lower()
    if name == "grep":
        lits = regex_literals(args.get("pattern") if isinstance(args.get("pattern"), str) else "")
        exact = sorted((x for x in lits if x in (issue or "")), key=len, reverse=True)
        if exact:
            x = exact[0]
            if " " in x.strip():
                return "grep_phrase_from_issue"
            if code_like(x) or re.search(r"[._:/-]", x):
                return "grep_identifier_from_issue"
            return "grep_word_from_issue"
        if any(x.lower() in low for x in lits):
            return "grep_word_from_issue_other_case"
        return "grep_term_not_in_issue"
    if name == "glob":
        names, dirs = glob_literals(args.get("pattern") if isinstance(args.get("pattern"), str) else "")
        if any(x.lower().strip(".") in low for x in names):
            return "glob_name_from_issue"
        if any(x.lower() in low for x in dirs):
            return "glob_dir_from_issue"
        return "glob_structural"
    if name == "read":
        out = op.get("output") if isinstance(op.get("output"), str) else ""
        if out.startswith("Directory listing:"):
            return "read_directory"
        path = _read_path(args) or ""
        if path and named_in_text(path, issue):
            return "read_path_named_in_issue"
        base = path.rsplit("/", 1)[-1]
        if len(base) >= 4 and base.lower() in low:
            return "read_filename_in_issue"
        return "read_path_other"
    return "other"


def term_used(term: str, kind: str, tool_calls) -> bool:
    """Whether an executed operation searched for the term: a grep whose pattern contains it (or one of its
    literal pieces equals it), a glob or read naming its file name for a path term."""
    base = term.rsplit("/", 1)[-1]
    for op in executed(tool_calls):
        a = op["args"]
        if op.get("name") == "grep" and isinstance(a.get("pattern"), str):
            if term in a["pattern"] or term in regex_literals(a["pattern"]):
                return True
        elif kind == "path" and op.get("name") in ("glob", "read"):
            v = a.get("pattern") if op.get("name") == "glob" else a.get("path")
            if isinstance(v, str) and base in v:
                return True
    return False
