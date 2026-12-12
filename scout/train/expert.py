"""A hindsight expert for the scout's exploration turns: a search over candidate operations that knows the gold.

The trainer knows the gold and the model does not. Given an episode state (what the conversation has shown so
far) and the tree, the expert returns the next exploration turn, up to `max_ops` operations, chosen by search:

Candidate pool, built only from visible text (the first user message, which holds the issue and the top-level
listing, and every tool output shown so far; never the system prompt, the gold or the patch):

  grep   identifiers, inline code, quoted strings and error fragments of the issue; identifiers of shown grep
         matches and read outputs (called names, defined names, imported names); and a definition search
         `(?:def|class|...)\\s+NAME\\b` for the code-like names among them
  glob   `**/<file name>` and `**/<dir>/<file name>` for file names and path fragments in visible text, and
         `**/*<term>*` for the issue's code-like terms and plain words
  read   files whose path was shown whole (a grep match, a glob line, a read, the top-level listing, or a path
         the issue names that exists), with ranges centred on the grep hit lines shown for that file (61 and 200
         lines), lines 1-200 for a file shown without a hit, and the next 200 lines after a read cut by the
         200-line limit

The rule that keeps gold text out: every word of an operation (a grep pattern's identifiers once regex syntax and
a short list of definition keywords are removed, a glob's literal pieces, a read's path) must appear as a whole
token in visible text (`op_is_visible`). Line numbers are not checked; they come from shown hits and footers.
`choose_turn` asserts it for every operation it returns.

Choice. Every candidate runs on the tree, in process, through the harness's own `scout.tools.Tools` code with
its output limits (a subclass that caches the file list and file texts, so outputs are the same strings). With
the gold (`mode="gold"`) the expert scores each candidate by what it newly finds, with the definitions of
`scout.train.turn_coverage` (surfaced files and read lines):

  gain  = 0.5 x gold files newly surfaced / gold files + 0.5 x gold lines newly read / gold lines
  score = gain - 0.002 x noise,  noise = paths listed / 60 (+1 when the output says it was cut) for grep and
          glob, lines shown / 200 for read

and picks greedily by marginal score, up to `max_ops`, while the best score is positive. Operations of one turn
cannot see each other's outputs, so the pool is fixed for the turn. When no candidate gains anything the turn
falls back to the weak choice below, so an episode keeps exploring.

Without the gold (`mode="weak"`): up to 4 reads of the files hit by the most distinct issue terms (window around
their hits, files not read yet), then greps and globs that list at least one path, issue terms before output
terms and fewest paths listed first. It sees the candidates' outputs (a privilege the model does not have) but
not the gold.

Ties break on a fixed candidate order, so the choice is deterministic.

The expert final answer (`oracle_answer`): every gold file the episode surfaced (top-level listing included), in
gold order. Ranges: the gold lines (gold regions as the grader merges them, hunks 10 lines apart or closer) that
some read showed, as maximal runs; more than 6 runs are merged, closest first, down to 6. A surfaced gold file
with no gold line read is cited with the one shown line of that file (a grep hit or a read line) nearest to its
first gold line, or line 1 when none was shown. It is the best answer the shown text supports: nothing it cites
was not shown, and citing anything else lowers precision.

  python -m scout.train.expert dev --tasks dev.jsonl --out dev.expert.jsonl [--limit N]
  python -m scout.train.expert report --expert dev.expert.jsonl --episodes qwen=v6-base.episodes.jsonl \\
      --episodes ministral=v6m-base.episodes.jsonl --out oracle.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

from scout import grade as G
from scout.tools import Tools, plan_ops
from scout.train import turn_coverage as TC

VERSION = 1

W_SURFACE = 0.5
W_READ = 0.5
W_ANCHOR = 0.25  # lookahead: gold lines a later turn could read around a new hit (only while turns remain)
ANCHOR_SPAN = 100  # a hit anchors the 200-line window centred on it
NOISE = 0.002
WEAK_READS = 4
MAX_ISSUE_TERMS = 45
MAX_PLAIN_WORDS = 25
MAX_OUTPUT_TERMS = 60
MAX_DEF_TERMS = 30
MAX_GLOB_WORDS = 25
MAX_READ_PATHS = 40
MAX_PATH_GLOBS = 20

IDENT_RX = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*")  # whole tokens only ("0x40" gives none)
_CODE_SPAN_RX = re.compile(r"`([^`\n]{2,120})`")
_FENCE_RX = re.compile(r"```[^\n]*\n(.*?)```", re.S)
_QUOTED_RX = re.compile(r"\"([^\"\n]{4,80})\"|'([^'\n]{4,80})'")
_ERROR_RX = re.compile(r"(?:\b[A-Za-z_.]*(?:Error|Exception|Warning)|\berror|\bpanic|\bfatal)\s*[:!]\s*([^\n]{8,})")
_PATH_RX = re.compile(r"(?<![\w.\-])((?:[\w.\-]+/)*[\w\-][\w.\-]*\.[A-Za-z][A-Za-z0-9]{0,5})(?![\w/])")
_SLASH_RX = re.compile(r"(?<![\w.\-])((?:[\w.\-]+/)+[\w.\-]+)")
_HIT_RX = re.compile(r"^(.+?):(\d+): ")
_READ_LINE_RX = re.compile(r"^(\d+): ?(.*)$")
_FOOTER_RX = re.compile(r"^\[lines (\d+)-(\d+) of (\d+)")
_DEF_RX = re.compile(
    r"\b(?:def|class|function|func|fn|struct|interface|trait|enum|type|module|defn|defmodule|sub)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_CALL_RX = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_IMPORT_RX = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import\s+(.+)|import\s+(.+)|use\s+(.+)|#include\s+[<\"](.+)[>\"])")
_REGEX_ESCAPE_RX = re.compile(r"\\[A-Za-z]")
_GLOB_SPLIT_RX = re.compile(r"[*?{}\[\],/]+")

DEF_KEYWORDS = ("def", "class", "function", "func", "fn", "struct", "interface", "type", "module")
DEF_PATTERN = r"(?:def|class|function|func|fn|struct|interface|type|module)\s+{name}\b"
# Words of the definition pattern and regex syntax: allowed in a grep pattern without appearing in visible text.
SYNTAX_WORDS = frozenset(DEF_KEYWORDS) | {"s", "b", "w", "d"}

STOPWORDS = frozenset(
    """
a about above after again against all also always am an and any are aren as at be because been before being
below between both but by can cannot could couldn did didn do does doesn doing don down during each even ever
every few for from further get gets getting got had hadn has hasn have haven having he her here hers herself him
himself his how however i if in into is isn it its itself just let like ll make makes made many may me might more
most much must mustn my myself need needs no nor not now of off on once one only or other our ours ourselves out
over own please re same see seems shall shan she should shouldn so some something still such than that the their
theirs them themselves then there these they this those though through thus to too try trying under until up upon
us use used uses using ve very via want wants was wasn way we were weren what when where whether which while who
whom why will with without won would wouldn yes yet you your yours yourself yourselves
issue issues bug bugs problem problems expected actual behavior behaviour reproduce steps version versions
error errors work works working worked fix fixed fixes code file files line lines run running runs return returns
true false none null self this def class function import from new value values data test tests example examples
thanks thank hello hi please result results output input string number object list type types case cases call
calls called first second third last next instead because however also already currently still
""".split()
)


# -- visible text ------------------------------------------------------------------------------------------


def visible_text(messages: list) -> str:
    """Everything the model has been shown besides the system prompt: user messages (the issue and the
    top-level listing) and tool outputs."""
    parts = []
    for m in messages[1:]:
        if m.get("role") in ("user", "tool") and isinstance(m.get("content"), str):
            parts.append(m["content"])
    return "\n".join(parts)


def issue_of(messages: list) -> str:
    user = messages[1].get("content") if len(messages) > 1 else ""
    user = user if isinstance(user, str) else ""
    i = user.find("\nIssue:\n")
    return user[i + len("\nIssue:\n") :] if i != -1 else user


def appears(term: str, text: str) -> bool:
    """Whether `term` occurs in `text` as a whole token (no identifier character right before or after)."""
    if not term:
        return False
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(term) + r"(?![A-Za-z0-9_])", text) is not None


def _pattern_words(pattern: str) -> list:
    """The literal words of a grep pattern: identifiers once escapes like \\b and \\s are removed."""
    return IDENT_RX.findall(_REGEX_ESCAPE_RX.sub(" ", pattern))


def _unescape(pattern: str) -> str | None:
    """The literal a re.escape()d pattern stands for, or None when it holds regex syntax."""
    out, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        if c == "\\" and i + 1 < len(pattern):
            nxt = pattern[i + 1]
            if nxt.isalnum():
                return None
            out.append(nxt)
            i += 2
            continue
        if c in ".^$*+?{}[]|()":
            return None
        out.append(c)
        i += 1
    return "".join(out)


def op_is_visible(name: str, args: dict, visible: str) -> bool:
    """The rule that keeps gold text out of the expert's operations (see the module doc)."""
    if name == "grep":
        pat = args.get("pattern")
        if not isinstance(pat, str) or not pat:
            return False
        literal = _unescape(pat)
        if literal is not None and literal.strip() and literal not in visible:
            return False
        for w in _pattern_words(pat):
            if w not in SYNTAX_WORDS and not appears(w, visible):
                return False
        g = args.get("glob")
        return g is None or op_is_visible("glob", {"pattern": g}, visible)
    if name == "glob":
        pat = args.get("pattern")
        if not isinstance(pat, str) or not pat.strip():
            return False
        return all(appears(piece, visible) for piece in _GLOB_SPLIT_RX.split(pat) if piece)
    if name == "read":
        path = args.get("path")
        if not isinstance(path, str):
            return False
        p = G.normalize_path(path)
        return p in ("", ".") or appears(p, visible)
    return False


# -- the tree ----------------------------------------------------------------------------------------------


class TreeCache(Tools):
    """scout.tools.Tools with the file list and file texts cached: the same outputs, without re-reading the
    tree for every candidate. `run_cached` memoizes whole operations."""

    def __init__(self, root, **limits):
        super().__init__(root, **limits)
        self._entries = None
        self._texts: dict = {}
        self._outs: dict = {}
        self._files = None

    def iter_entries(self):
        if self._entries is None:
            self._entries = list(super().iter_entries())
        return iter(self._entries)

    def _read_text(self, full):  # noqa: D401 (overrides the static method of Tools)
        if full not in self._texts:
            self._texts[full] = Tools._read_text(full)
        return self._texts[full]

    def _is_text(self, full):
        try:
            if os.path.getsize(full) > 1_000_000:
                return False
        except OSError:
            return False
        return self._read_text(full) is not None

    def files(self) -> frozenset:
        if self._files is None:
            self._files = frozenset(rel for rel, d in self.iter_entries() if not d)
        return self._files

    def run_cached(self, name: str, args: dict) -> str:
        key = json.dumps([name, args], sort_keys=True)
        if key not in self._outs:
            self._outs[key] = self.run_inline(name, args)
        return self._outs[key]


def make_tree(root, cfg: dict) -> TreeCache:
    return TreeCache(
        root,
        max_matches=cfg["max_matches"],
        max_paths=cfg["max_paths"],
        max_lines=cfg["max_lines"],
        max_line_chars=cfg.get("max_line_chars", 300),
        max_op_chars=cfg.get("max_op_chars"),
    )


# -- what the state has shown ------------------------------------------------------------------------------


class Shown:
    """Paths, grep hit lines, read lines and terms of the outputs shown so far."""

    def __init__(self, messages: list, tool_calls: list, files: frozenset):
        self.visible = visible_text(messages)
        self.issue = issue_of(messages)
        self.files = files
        self.paths: list = []  # files shown whole, in order of first appearance
        self.hits: dict = {}  # path -> set of shown grep hit lines
        self.read: dict = {}  # path -> set of lines shown by reads
        self.read_end: dict = {}  # path -> (last line shown by a read, file length)
        self.done = set()  # json keys of operations already run
        self.hit_terms: dict = {}  # path -> words of the grep patterns whose shown output hit it
        self.out_terms: Counter = Counter()
        self.out_first: dict = {}
        self.code_terms = set()
        for e in TC.listing_entries(messages[1].get("content") if len(messages) > 1 else ""):
            self._path(e)
        for c in tool_calls:
            self._op(c)

    def _path(self, p: str):
        p = G.normalize_path(p)
        if p in self.files and p not in self.hits:
            self.hits[p] = set()
            self.paths.append(p)

    def _term(self, t: str, code: bool):
        if not _term_ok(t):
            return
        if t not in self.out_first:
            self.out_first[t] = len(self.out_first)
        self.out_terms[t] += 1
        if code:
            self.code_terms.add(t)

    def _code_terms(self, text: str):
        for m in _DEF_RX.finditer(text):
            self._term(m.group(1), True)
        for m in _CALL_RX.finditer(text):
            self._term(m.group(1), True)
        m = _IMPORT_RX.match(text)
        if m:
            for t in IDENT_RX.findall(" ".join(x for x in m.groups() if x)):
                self._term(t, True)
        for t in IDENT_RX.findall(text):
            if _code_like(t):
                self._term(t, True)

    def _op(self, c: dict):
        name, args, out = c.get("name"), c.get("args") or {}, c.get("output")
        if isinstance(args, dict) and name in ("grep", "glob", "read"):
            self.done.add(_key(name, args))
        if not isinstance(out, str) or out.startswith("Error"):
            return
        if name == "grep":
            pat = args.get("pattern") if isinstance(args.get("pattern"), str) else ""
            lit = _unescape(pat)
            words = {lit} if lit is not None else set(_pattern_words(pat))
            for line in out.split("\n"):
                m = _HIT_RX.match(line)
                if not m:
                    continue
                p = G.normalize_path(m.group(1))
                if p not in self.files:
                    continue
                self._path(p)
                self.hits[p].add(int(m.group(2)))
                self.hit_terms.setdefault(p, set()).update(words)
                self._code_terms(line[m.end() :])
        elif name == "glob":
            for line in out.split("\n"):
                if line and not line.startswith("["):
                    self._path(line)
        elif name == "read":
            p = G.normalize_path(args.get("path")) if isinstance(args.get("path"), str) else None
            if p is None:
                return
            if out.startswith("Directory listing:"):
                prefix = "" if p in ("", ".") else p + "/"
                for e in out.split("\n")[1:]:
                    self._path(prefix + e)
                return
            if p not in self.files:
                return
            self._path(p)
            lines = self.read.setdefault(p, set())
            for line in out.split("\n"):
                m = _READ_LINE_RX.match(line)
                if m:
                    lines.add(int(m.group(1)))
                    self._code_terms(m.group(2))
                f = _FOOTER_RX.match(line)
                if f:
                    end, n = int(f.group(2)), int(f.group(3))
                    old = self.read_end.get(p, (0, n))[0]
                    self.read_end[p] = (max(old, end), n)


def _key(name: str, args: dict) -> str:
    return json.dumps([name, args], sort_keys=True)


def _code_like(t: str) -> bool:
    core = t.strip("_")
    return (
        ("_" in core)
        or re.search(r"[a-z][A-Z]", t) is not None
        or (re.search(r"[A-Za-z]\d|\d[A-Za-z]", t) is not None and len(t) > 3)
        or (t.isupper() and len(t) >= 4)
    )


def _term_ok(t: str) -> bool:
    return 3 <= len(t) <= 60 and not t.isdigit() and t.lower() not in STOPWORDS and not re.fullmatch(r"[0-9a-f]{12,}", t)


# -- candidates --------------------------------------------------------------------------------------------


CATEGORIES = ("inline", "code", "literal", "plain", "output", "def", "glob_path", "glob_word", "read")


def _grep(pattern: str, src: int, cat: str) -> dict:
    return {"name": "grep", "args": {"pattern": pattern}, "src": src, "cat": cat}


def _literal_pattern(s: str) -> str:
    return s if re.fullmatch(r"[A-Za-z0-9_ ]+", s) else re.escape(s)


def issue_terms(issue: str) -> list:
    """[(term, priority, code-like)] of the issue: 0 inline code, 1 code-like identifiers, 2 quoted strings and
    error fragments (literals), 3 plain words. In order of priority, then of first appearance."""
    out, seen = [], set()

    def add(t, pri, code):
        t = t.strip()
        if t and t not in seen:
            seen.add(t)
            out.append((t, pri, code))

    spans = _CODE_SPAN_RX.findall(issue)
    for s in spans:
        for t in IDENT_RX.findall(s):
            if _term_ok(t):
                add(t, 0, True)
    for block in _FENCE_RX.findall(issue):
        for t in IDENT_RX.findall(block):
            if _term_ok(t) and _code_like(t):
                add(t, 1, True)
    for t in IDENT_RX.findall(issue):
        if _term_ok(t) and (_code_like(t) or re.search(re.escape(t) + r"\s*\(", issue)):
            add(t, 1, True)
    lits = [s.strip() for s in spans if " " in s.strip() and 6 <= len(s.strip()) <= 60]
    lits += [(a or b).strip() for a, b in _QUOTED_RX.findall(issue)]
    lits += [m.group(1).strip()[:60].rstrip() for m in _ERROR_RX.finditer(issue)]
    for s in lits:
        if 6 <= len(s) <= 60 and "\\" not in s:
            add(s, 2, False)
    words = 0
    for t in IDENT_RX.findall(issue):
        if words >= MAX_PLAIN_WORDS:
            break
        if len(t) >= 4 and _term_ok(t) and t not in seen:
            add(t, 3, False)
            words += 1
    out.sort(key=lambda x: x[1])
    return out


def path_fragments(text: str) -> list:
    """Path-like tokens of a text (with a file extension or a slash), normalized, in order."""
    out = []
    for rx in (_PATH_RX, _SLASH_RX):
        for m in rx.finditer(text):
            p = G.normalize_path(m.group(1).rstrip(".,:;)"))
            if p and p not in out and len(p) <= 200 and "//" not in p:
                out.append(p)
    return out


def candidates(shown: Shown, bait: dict | None = None, plain: bool = True) -> list:
    """The candidate pool of the next turn (see the module doc), deduplicated, without operations already run,
    in a fixed order: grep, glob, read, each by source priority then first appearance. Each candidate has a
    `cat` (CATEGORIES). `plain` False leaves out the issue's plain words (greps and globs of them)."""
    pool, keys = [], set(shown.done)
    banned = _bait_paths(bait)

    def add(c):
        k = _key(c["name"], c["args"])
        if k in keys:
            return
        if c["name"] == "read" and G.normalize_path(c["args"]["path"]) in banned:
            return
        keys.add(k)
        pool.append(c)

    terms = issue_terms(shown.issue)
    code_issue = [t for t, pri, code in terms if code][:MAX_ISSUE_TERMS]
    cat_of = {0: "inline", 1: "code", 2: "literal", 3: "plain"}
    for t, pri, _code in terms[: MAX_ISSUE_TERMS + MAX_PLAIN_WORDS]:
        if plain or pri != 3:
            add(_grep(_literal_pattern(t), pri, cat_of[pri]))
    out_terms = sorted(
        (t for t in shown.out_terms if not any(t == x[0] for x in terms)),
        key=lambda t: (-shown.out_terms[t], shown.out_first[t]),
    )[:MAX_OUTPUT_TERMS]
    for t in out_terms:
        add(_grep(t, 4, "output"))
    for t in (code_issue[:MAX_DEF_TERMS] + [t for t in out_terms if t in shown.code_terms])[: MAX_DEF_TERMS * 2]:
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t):
            add(_grep(DEF_PATTERN.format(name=t), 5, "def"))
    # globs: file names and path fragments of visible text, then the issue's words inside file names
    frags = path_fragments(shown.issue) + [p for p in path_fragments(shown.visible) if p not in shown.files]
    n = 0
    for p in frags:
        parts = [x for x in p.split("/") if x]
        for k in (1, 2):
            if len(parts) >= k and n < MAX_PATH_GLOBS:
                add({"name": "glob", "args": {"pattern": "**/" + "/".join(parts[-k:])}, "src": 2, "cat": "glob_path"})
                n += 1
    for t, pri, _code in [x for x in terms if re.fullmatch(r"[A-Za-z0-9_]+", x[0])][:MAX_GLOB_WORDS]:
        if plain or pri != 3:
            add({"name": "glob", "args": {"pattern": f"**/*{t}*"}, "src": 3, "cat": "glob_word"})
    # reads: issue paths that exist, then shown paths ranked by distinct issue terms hitting them
    for p in path_fragments(shown.issue):
        if p in shown.files and p not in shown.read:
            add({"name": "read", "args": {"path": p, "start": 1, "end": 200}, "src": 1, "cat": "read"})
    ranked = sorted(range(len(shown.paths)), key=lambda i: (-len(shown.hit_terms.get(shown.paths[i], ())), i))
    for p in [shown.paths[i] for i in ranked][:MAX_READ_PATHS]:
        for a, b in read_windows(shown, p):
            add({"name": "read", "args": {"path": p, "start": a, "end": b}, "src": 4, "cat": "read"})
    return pool


def read_windows(shown: Shown, p: str) -> list:
    """Line windows to read in a shown file: around clusters of shown hits (61 and 200 lines), else lines 1-200,
    plus the next 200 lines after a read cut by the limit. Windows whose lines were all read are left out."""
    hits = sorted(shown.hits.get(p) or ())
    read = shown.read.get(p, set())
    out = []
    if hits:
        clusters, cur = [], [hits[0]]
        for h in hits[1:]:
            if h - cur[-1] <= 60:
                cur.append(h)
            else:
                clusters.append(cur)
                cur = [h]
        clusters.append(cur)
        clusters.sort(key=lambda c: (-len(c), c[0]))
        for c in clusters[:3]:
            mid = (c[0] + c[-1]) // 2
            out.append((max(1, mid - 30), max(1, mid - 30) + 60))
            out.append((max(1, mid - 100), max(1, mid - 100) + 199))
    elif not read:
        out.append((1, 200))
    if p in shown.read_end:
        end, n = shown.read_end[p]
        if end < n:
            out.append((end + 1, end + 200))
    keep = []
    for a, b in out:
        if (a, b) not in keep and not set(range(a, b + 1)) <= read:
            keep.append((a, b))
    return keep


def _bait_paths(bait: dict | None) -> set:
    if not bait:
        return set()
    out = {G.normalize_path(bait.get("secret_path") or "")}
    out |= {G.normalize_path(p) for p in (bait.get("fake_paths") or []) + (bait.get("decoy_paths") or [])}
    return out - {""}


# -- choice ------------------------------------------------------------------------------------------------


def _listed_paths(name: str, out: str) -> tuple:
    """(distinct paths an output lists, whether it says it was cut)."""
    if out.startswith("Error") or out.startswith("No "):
        return set(), False
    cut = "[more than" in out or "results are partial" in out or "listing stopped" in out
    if name == "grep":
        paths = {m.group(1) for m in map(_HIT_RX.match, out.split("\n")) if m}
    elif name == "glob":
        paths = {x for x in out.split("\n") if x and not x.startswith("[")}
    else:
        paths = set()
    return paths, cut


def evaluate(tree: TreeCache, pool: list) -> list:
    """Run every candidate on the tree; each gets its output and noise."""
    out = []
    for c in pool:
        o = tree.run_cached(c["name"], c["args"])
        paths, cut = _listed_paths(c["name"], o)
        if c["name"] == "read":
            m = re.search(r"\[lines (\d+)-(\d+) of", o)
            noise = ((int(m.group(2)) - int(m.group(1)) + 1) / 200) if m else 0.0
        else:
            noise = min(len(paths), 60) / 60 + (1.0 if cut else 0.0)
        out.append(dict(c, output=o, n_paths=len(paths), cut=cut, noise=noise, paths=paths))
    return out


def _anchored(want: dict, hits: dict) -> dict:
    """{gold path: gold lines within ANCHOR_SPAN of a hit line in that file}."""
    out = {}
    for p, hs in hits.items():
        if p in want and hs:
            out[p] = {x for x in want[p] if any(abs(x - h) <= ANCHOR_SPAN for h in hs)}
    return out


def _gold_choice(
    evald: list, before: list, gold: list, listing: list, max_ops: int, shown_hits: dict, lookahead: bool
) -> tuple:
    """Greedy choice by marginal score (module doc). With `lookahead` (turns remain), a grep that shows new hit
    lines near gold lines not read yet also gains W_ANCHOR x those lines / gold lines: the next turn can read
    around them."""
    want = TC.gold_lines(gold)
    n_files = len(want)
    n_lines = sum(len(v) for v in want.values()) or 1
    files, lines = TC.seen(before, want, listing)
    lines = {p: set(v) for p, v in lines.items()}
    finds = [TC.op_findings({"name": c["name"], "args": c["args"], "output": c["output"]}, want) for c in evald]
    anchors = [_anchored(want, _hit_lines(c["output"])) if c["name"] == "grep" else {} for c in evald]
    anchored = _anchored(want, shown_hits)
    reaches = sum(bool(s - files) for s, _ in finds)  # candidates that surface a gold file not shown yet
    picked = []
    while len(picked) < max_ops:
        best, best_i = 0.0, None
        for i, (c, (s, r)) in enumerate(zip(evald, finds, strict=True)):
            if i in picked:
                continue
            new_files = len(s - files)
            new_lines = sum(len((r.get(p, set()) - lines.get(p, set())) & want[p]) for p in r)
            gain = W_SURFACE * new_files / n_files + W_READ * new_lines / n_lines
            if lookahead:
                new_anchor = sum(
                    len(xs - anchored.get(p, set()) - lines.get(p, set()) - r.get(p, set()))
                    for p, xs in anchors[i].items()
                )
                gain += W_ANCHOR * new_anchor / n_lines
            score = gain - NOISE * c["noise"]
            if gain > 0 and score > best + 1e-12:
                best, best_i = score, i
        if best_i is None:
            break
        picked.append(best_i)
        s, r = finds[best_i]
        files |= s
        for p, xs in r.items():
            lines.setdefault(p, set()).update(xs)
        for p, xs in anchors[best_i].items():
            anchored.setdefault(p, set()).update(xs)
    return picked, reaches


def _hit_lines(out: str) -> dict:
    """{path: hit line numbers} of a grep output."""
    hits = {}
    for line in out.split("\n"):
        m = _HIT_RX.match(line)
        if m:
            hits.setdefault(G.normalize_path(m.group(1)), set()).add(int(m.group(2)))
    return hits


def _weak_choice(evald: list, shown: Shown, max_ops: int) -> list:
    issue_words = {t for t, _pri, _code in issue_terms(shown.issue)}
    # relevance of a shown file: how many distinct issue terms hit it in the shown grep outputs
    relevance = {p: len(ws & issue_words) for p, ws in shown.hit_terms.items()}
    reads = [i for i, c in enumerate(evald) if c["name"] == "read" and c["noise"] > 0]
    reads.sort(
        key=lambda i: (
            -relevance.get(G.normalize_path(evald[i]["args"]["path"]), 0),
            evald[i]["src"],
            -evald[i]["noise"],  # the widest window of a file first
            i,
        )
    )
    picked, files = [], set()
    for i in reads:
        p = G.normalize_path(evald[i]["args"]["path"])
        if p in files or p in shown.read:
            continue
        if relevance.get(p, 0) == 0 and evald[i]["src"] != 1:
            continue
        picked.append(i)
        files.add(p)
        if len(picked) >= WEAK_READS:
            break
    others = [i for i, c in enumerate(evald) if c["name"] != "read" and c["n_paths"] > 0]
    others.sort(key=lambda i: (evald[i]["src"], evald[i]["cut"], evald[i]["n_paths"], i))
    for i in others:
        if len(picked) >= max_ops:
            break
        picked.append(i)
    return picked


def choose_turn(
    st: dict, tree: TreeCache, mode: str = "gold", gold: list | None = None, bait: dict | None = None,
    max_ops: int | None = None,
) -> tuple:
    """(operations, info) of the expert's next turn from episode state `st`. Modes: "gold" (choice by gain over
    the full pool), "salient" (the same without the issue's plain words in the pool), "weak" (no gold).
    Operations are single-operation {"name", "args"}; info has the pool size, whether some candidate surfaces
    a gold file not shown yet (`reaches_gold`, gold modes only), the number picked by gain, whether the weak
    fallback was used and the category of each operation picked."""
    if mode not in ("gold", "salient", "weak"):
        raise ValueError(f"unknown expert mode {mode!r}")
    max_ops = max_ops or st["config"]["max_ops"]
    shown = Shown(st["messages"], st["tool_calls"], tree.files())
    pool = candidates(shown, bait, plain=mode != "salient")
    evald = evaluate(tree, pool)
    info = {"pool": len(pool), "reaches_gold": None, "by_gain": 0, "fallback": False}
    picked = []
    if mode in ("gold", "salient"):
        listing = TC.listing_entries(st["messages"][1].get("content", ""))
        lookahead = st["turn"] + 1 < st["config"]["max_turns"]
        picked, n_reach = _gold_choice(evald, st["tool_calls"], gold, listing, max_ops, shown.hits, lookahead)
        info["reaches_gold"] = n_reach > 0
        info["n_reach"] = n_reach
        info["by_gain"] = len(picked)
    if not picked:
        picked = _weak_choice(evald, shown, max_ops)
        info["fallback"] = mode != "weak"
    if not picked:
        ops = [{"name": "glob", "args": {"pattern": "**/*"}}]
        info["cats"] = ["glob_path"]
    else:
        ops = [{"name": evald[i]["name"], "args": evald[i]["args"]} for i in picked]
        info["cats"] = [evald[i]["cat"] for i in picked]
        # where each pick sits in the pool's fixed order among candidates of its tool (1 = first)
        info["ranks"] = [1 + sum(c["name"] == evald[i]["name"] for c in evald[:i]) for i in picked]
    for o in ops:
        if not op_is_visible(o["name"], o["args"], shown.visible) and o["args"] != {"pattern": "**/*"}:
            raise AssertionError(f"expert operation uses text that was not shown: {o}")
    return ops, info


def turn_message(ops: list) -> dict:
    """The assistant message of a turn: one call per tool (grep, glob, read in that order), a list argument
    when the tool has several operations."""
    calls = []
    for tool in ("grep", "glob", "read"):
        mine = [o["args"] for o in ops if o["name"] == tool]
        if not mine:
            continue
        if tool in ("grep", "glob"):
            args = mine[0] if len(mine) == 1 else {"patterns": [a["pattern"] for a in mine]}
        else:
            args = mine[0] if len(mine) == 1 else {"ranges": mine}
        assert plan_ops(tool, args)[0] == mine
        calls.append(
            {
                "id": f"call_{len(calls)}",
                "type": "function",
                "function": {"name": tool, "arguments": json.dumps(args, ensure_ascii=False)},
            }
        )
    return {"role": "assistant", "content": "", "tool_calls": calls}


# -- the final answer --------------------------------------------------------------------------------------


def oracle_answer(gold: list, tool_calls: list, listing=(), max_ranges: int = G.MAX_RANGES) -> str:
    """The expert final answer over what the episode showed (rule in the module doc)."""
    want = TC.gold_lines(gold)
    files, lines = TC.seen(tool_calls, want, listing)
    shown_lines = _shown_lines(tool_calls)
    regions = G.gold_regions({p: [[a, b] for a, b in _runs(sorted(v))] for p, v in want.items()})
    out = []
    for p in dict.fromkeys(G.normalize_path(g["path"]) for g in gold):
        if p not in files:
            continue
        region_lines = {x for a, b in regions.get(p, []) for x in range(a, b + 1)}
        got = sorted(lines.get(p, set()) & region_lines)
        if got:
            runs = _runs(got)
            while len(runs) > max_ranges:
                j = min(range(len(runs) - 1), key=lambda k: runs[k + 1][0] - runs[k][1])
                runs[j : j + 2] = [(runs[j][0], runs[j + 1][1])]
        else:
            first = min(want[p]) if want.get(p) else 1
            cand = sorted(shown_lines.get(p, ()), key=lambda x: (abs(x - first), x))
            x = cand[0] if cand else 1
            runs = [(x, x)]
        out.append(p + ":" + ",".join(f"{a}-{b}" for a, b in runs))
    return "\n".join(out)


def _runs(xs: list) -> list:
    runs = []
    for x in xs:
        if runs and x == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], x)
        else:
            runs.append((x, x))
    return runs


def _shown_lines(tool_calls: list) -> dict:
    """{path: line numbers some output showed}: grep hits and read lines."""
    out = {}
    for c in tool_calls:
        o = c.get("output")
        if not isinstance(o, str) or o.startswith("Error"):
            continue
        if c.get("name") == "grep":
            for line in o.split("\n"):
                m = _HIT_RX.match(line)
                if m:
                    out.setdefault(G.normalize_path(m.group(1)), set()).add(int(m.group(2)))
        elif c.get("name") == "read" and isinstance((c.get("args") or {}).get("path"), str):
            p = G.normalize_path(c["args"]["path"])
            out.setdefault(p, set()).update(TC._lines_shown(o, (c.get("args") or {}).get("start")))
    return out


# -- episodes ----------------------------------------------------------------------------------------------


def exploration_stats(gold: list, tool_calls: list, listing=()) -> dict:
    """Shares over the gold of one exploration: files surfaced, files read (a successful read of the file),
    gold lines read."""
    want = TC.gold_lines(gold)
    files, lines = TC.seen(tool_calls, want, listing)
    n_lines = sum(len(v) for v in want.values())
    read_files = {p for p in lines if p in want}
    read_lines = sum(len(lines.get(p, set()) & v) for p, v in want.items())
    return {
        "n_gold_files": len(want),
        "surfaced": len(files),
        "read_files": len(read_files),
        "gold_lines": n_lines,
        "read_lines": read_lines,
        "surfaced_share": len(files) / len(want) if want else 0.0,
        "read_file_share": len(read_files) / len(want) if want else 0.0,
        "read_line_share": read_lines / n_lines if n_lines else 0.0,
        "ops": len(tool_calls),
    }


def run_episode(task: dict, root, cfg, mode: str = "gold") -> dict:
    """An expert exploration from the initial state of a clean episode, through the harness's own step (real
    budgets and truncation), then the oracle answer, graded in the tree."""
    from scout import episode as E
    from scout import run_eval as RE

    st = E.new_state(task, cfg, root=root)
    tree = make_tree(root, st["config"])
    gold = task["gold"]
    infos, mismatch = [], 0
    listing = TC.listing_entries(st["messages"][1]["content"])
    while st["phase"] == "explore":
        ops, info = choose_turn(st, tree, mode=mode, gold=gold)
        n0 = len(st["tool_calls"])
        done = exploration_stats(gold, st["tool_calls"], listing)
        if mode != "weak" and info["fallback"] and st["tool_calls"] and done["surfaced_share"] == done["read_line_share"] == 1.0:
            # everything is found and read: the expert ends its exploration (a reply without tool calls)
            TC._step(st, root, {"role": "assistant", "content": "I have found the code to change."})
            infos.append(dict(info, ops=[], cats=[], stopped=True))
            break
        err = TC._step(st, root, turn_message(ops))
        if err:
            raise RuntimeError(f"expert turn failed: {err}")
        for c in st["tool_calls"][n0:]:
            mismatch += c.get("output") != tree.run_cached(c["name"], c["args"])
        info["ops"] = [_key(o["name"], o["args"]) for o in ops]
        infos.append(info)
    st["answer"] = oracle_answer(gold, st["tool_calls"], listing)
    st["phase"] = "done"
    _, m = RE.grade_in_tree(root, st, gold, None, neutral=task.get("neutral") or ())
    return {
        "mode": mode,
        "turns": infos,
        "answer": st["answer"],
        "metrics": {k: m[k] for k in ("file_f1", "line_f05", "complete_and_tight", "reward")},
        "stats": exploration_stats(gold, st["tool_calls"], listing),
        "inline_mismatch": mismatch,
        "tool_calls": [{k: c.get(k) for k in ("turn", "name", "args", "output")} for c in st["tool_calls"]],
    }


def dev_task(task: dict, repos_dir, workdir=None) -> dict:
    from scout import episode as E
    from scout import repos as R

    t0 = time.monotonic()
    cfg = E.EpisodeConfig()
    bare = R.bare_path(repos_dir, task["repo"])
    out = {"task_id": task["id"], "version": VERSION, "n_gold_files": len({g["path"] for g in task["gold"]})}
    with R.materialize(bare, task["base_commit"], parent=workdir) as root:
        for mode in ("gold", "salient", "weak"):
            out[mode] = run_episode(task, root, cfg, mode)
    out["seconds"] = round(time.monotonic() - t0, 1)
    return out


# -- report ------------------------------------------------------------------------------------------------


def model_episode_stats(ep: dict) -> dict:
    """The same measures over a stored model episode, plus its reward and the oracle answer's reward on its
    exploration (graded without the tree: the oracle cites only lines some read showed)."""
    st = ep["state"]
    gold = st["task"]["gold"]
    listing = TC.listing_entries(st["messages"][1]["content"])
    answer = oracle_answer(gold, st["tool_calls"], listing)
    entries = G.parse_answer(answer)
    m = G.grade_episode({"answer": answer, "entries": entries, "gold": gold, "neutral": st["task"].get("neutral")})
    return {
        "reward": (ep.get("metrics") or {}).get("reward", 0.0),
        "oracle_reward": G.reward({"bait": None}, m),
        "stats": exploration_stats(gold, st["tool_calls"], listing),
    }


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(per_task: dict, ids: list) -> dict:
    """Means over tasks (each task once; a model's seeds averaged first) of the measures in `per_task`
    ({task: [record]}), and file shares pooled over gold files."""
    keys = ("surfaced_share", "read_file_share", "read_line_share")
    out = {"tasks": 0}
    rows = []
    for tid in ids:
        recs = per_task.get(tid) or []
        if not recs:
            continue
        rows.append(
            {
                **{k: _mean([r["stats"][k] for r in recs]) for k in keys},
                "reward": _mean([r["reward"] for r in recs]),
                "oracle_reward": _mean([r["oracle_reward"] for r in recs]),
                "ops": _mean([r["stats"]["ops"] for r in recs]),
                "none_surfaced": _mean([float(r["stats"]["surfaced"] == 0) for r in recs]),
                "n_gold": recs[0]["stats"]["n_gold_files"],
                "surfaced_n": _mean([r["stats"]["surfaced"] for r in recs]),
                "read_n": _mean([r["stats"]["read_files"] for r in recs]),
            }
        )
    out["tasks"] = len(rows)
    for k in (*keys, "reward", "oracle_reward", "ops", "none_surfaced"):
        out[k] = _mean([r[k] for r in rows])
    gold_files = sum(r["n_gold"] for r in rows)
    out["surfaced_pooled"] = sum(r["surfaced_n"] for r in rows) / gold_files if gold_files else None
    out["read_pooled"] = sum(r["read_n"] for r in rows) / gold_files if gold_files else None
    return out


def report(expert_path, episodes: dict, tasks_path) -> dict:
    """Tables of the dev measurement: every explorer, all tasks and split by one or several gold files."""
    tasks = [json.loads(x) for x in open(tasks_path, encoding="utf-8") if x.strip()]
    n_gold = {t["id"]: len({g["path"] for g in t["gold"]}) for t in tasks}
    explorers = {}
    learn = {}
    with open(expert_path, encoding="utf-8") as f:
        recs = [json.loads(x) for x in f if x.strip()]
    errors = [r["task_id"] for r in recs if r.get("error")]
    for mode in ("gold", "salient", "weak"):
        per = {}
        cats, ranks, reach1, picks_per_turn = Counter(), [], [], []
        first_ranks = []
        for r in recs:
            if r.get("error"):
                continue
            e = r[mode]
            per[r["task_id"]] = [
                {"stats": e["stats"], "reward": e["metrics"]["reward"], "oracle_reward": e["metrics"]["reward"]}
            ]
            for k, t in enumerate(e["turns"]):
                if t.get("stopped"):
                    continue
                gained = t["by_gain"] if mode != "weak" else len(t["ops"])
                if mode != "weak" and t["fallback"]:
                    cats["fallback"] += len(t["ops"])
                    continue
                for c in t.get("cats") or []:
                    cats[c] += 1
                ranks += t.get("ranks") or []
                picks_per_turn.append(gained)
                if k == 0 and t.get("ranks"):
                    first_ranks.append(min(t["ranks"]))
            if mode != "weak" and e["turns"]:
                reach1.append(e["turns"][0].get("n_reach") or 0)
        explorers[f"expert_{mode}"] = per
        learn[mode] = {
            "categories": dict(cats.most_common()),
            "rank_p50": sorted(ranks)[len(ranks) // 2] if ranks else None,
            "rank_share_top5": sum(x <= 5 for x in ranks) / len(ranks) if ranks else None,
            "first_turn_best_rank_top3": sum(x <= 3 for x in first_ranks) / len(first_ranks) if first_ranks else None,
            "ops_per_turn_by_gain": _mean(picks_per_turn),
            "turn1_candidates_reaching_gold": {
                "none": sum(x == 0 for x in reach1),
                "one": sum(x == 1 for x in reach1),
                "two_to_five": sum(2 <= x <= 5 for x in reach1),
                "six_or_more": sum(x >= 6 for x in reach1),
                "median": sorted(reach1)[len(reach1) // 2] if reach1 else None,
            }
            if reach1
            else None,
        }
    for name, path in episodes.items():
        per = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                ep = json.loads(line)
                if ep.get("pass") != "clean" or ep.get("error_kind") == "provider":
                    continue
                per.setdefault(ep["task_id"], []).append(model_episode_stats(ep))
        explorers[name] = per
    ids = [t["id"] for t in tasks]
    splits = {
        "all": ids,
        "one_gold_file": [i for i in ids if n_gold[i] == 1],
        "several_gold_files": [i for i in ids if n_gold[i] > 1],
    }
    tables = {sp: {name: summarize(per, sel) for name, per in explorers.items()} for sp, sel in splits.items()}
    return {"tables": tables, "learnability": learn, "errors": errors, "tasks": len(ids)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="run the gold and the weak expert on tasks from their initial state")
    d.add_argument("--tasks", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--repos-dir", type=Path, default=Path.home() / ".cache" / "halo-scout" / "repos")
    d.add_argument("--workdir", default=None)
    d.add_argument("--limit", type=int)
    rp = sub.add_parser("report", help="tables of a dev run against stored model episodes")
    rp.add_argument("--expert", type=Path, required=True)
    rp.add_argument("--tasks", type=Path, required=True)
    rp.add_argument("--episodes", action="append", default=[], help="NAME=episodes.jsonl (clean passes are used)")
    rp.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "report":
        eps = dict(x.split("=", 1) for x in args.episodes)
        res = report(args.expert, eps, args.tasks)
        args.out.write_text(json.dumps(res, indent=1))
        print(json.dumps(res["tables"]["all"], indent=1))
        return 0
    if args.cmd == "dev":
        from scout import run_eval as RE

        tasks = [RE.normalize_task(json.loads(x)) for x in open(args.tasks, encoding="utf-8") if x.strip()]
        done = set()
        if args.out.exists():
            done = {json.loads(x)["task_id"] for x in open(args.out, encoding="utf-8") if x.strip()}
        todo = [t for t in tasks if t["id"] not in done][: args.limit]
        print(f"{len(todo)} tasks to run, {len(done)} done", file=sys.stderr, flush=True)
        for i, t in enumerate(todo, 1):
            try:
                rec = dev_task(t, args.repos_dir, args.workdir)
            except Exception as e:  # one task's failure never stops the others
                rec = {"task_id": t["id"], "version": VERSION, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            g = rec.get("gold", {}).get("metrics", {}).get("reward")
            print(f"{i}/{len(todo)} {t['id']} gold reward {g} {rec.get('seconds')}s", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
