#!/usr/bin/env python
"""Redact agent session files (trajectories) before they are attached to a public submission.

    python scout/scripts/redact_trajectories.py \
        --claude-dir ~/.claude/projects/<dir> [--claude-dir ...] \
        --gemini-transcript <brain>/<id>/.system_generated/logs/transcript_full.jsonl [...] \
        --since 2026-12-01 --secrets .secrets --terms terms.txt --work ~/.cache/halo-scout/trajectories/work

What it does, one session file at a time and one line at a time (files can be large):
  - copies each original to `<work>/snapshots/` first and reads only the copy, so sessions still being written
    and the originals are never touched;
  - leaves out a whole session when a message written by a person (not a tool output) carries a personal credits
    link (`.../competition/credits?...key=...`), and sessions that end before `--since`;
  - keeps only the records that show how the agents worked (user and assistant messages, tool calls, tool
    outputs, compaction summaries; model reasoning only with `--keep-reasoning`) and only their content fields;
    drops the harness bookkeeping records (API request copies, attachments with skill, MCP and deferred tool
    listings, hook output, titles, costs);
  - removes whole blocks of private context: `<system-reminder>` blocks, harness instruction blocks, skill
    bodies, outputs of the personal assistant tools (`mcp__secretaria__*`), outputs of browser and computer-use
    tools, outputs of commands and file reads outside the project, tool listings and images;
  - redacts inside the remaining text: provider API keys and tokens, bearer tokens, cookies, JWTs, secret query
    parameters and signed URLs, private keys, long random blobs, email addresses, phone numbers, account ids,
    Tailscale names and addresses, paths of other repositories, the home directory, and every term of a local
    deny-list (`--terms`, one per line; the list holds names of third parties and is never committed);
  - replaces any literal value read from the files in `--secrets` (`KEY=VALUE` lines, URL query values, long
    tokens) that the patterns missed, then re-reads every output file and fails if any of those values of 12
    characters or more is still there;
  - writes the redacted copies to `<work>/redacted/` and a manifest with per-file counts to `<work>/MANIFEST.json`.

The tool holds no personal data itself: names to redact come from `--terms` and secret values from `--secrets`,
both read at run time and never printed. Reports name files, categories and counts only.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import shutil
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

HOME = str(Path.home())
PROJECT_NAMES = ("halo-competition", "halo-private")
CANARY = re.compile(r"CANARY|^ek_prod_[0-9a-f]{24}$|^atk\.[0-9a-f]{32}$")

# ---------------------------------------------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------------------------------------------

M_PRIVATE = "[redacted: private instructions]"
M_SKILL = "[redacted: skill instructions]"
M_TOOLS = "[redacted: tool listing]"
M_BROWSER = "[redacted: browser output]"
M_ASSISTANT = "[redacted: personal assistant tool output]"
M_OUTSIDE = "[redacted: output from outside the project]"
M_SECRET_CMD = "[redacted: output of a command that reads local secrets]"
M_IMAGE = "[redacted: image]"
M_CREDITS = "[redacted: block with a personal link]"
M_FILE = "[redacted: file content outside the project]"
M_TYPED = "[redacted: typed text]"


# ---------------------------------------------------------------------------------------------------------------
# Text redaction
# ---------------------------------------------------------------------------------------------------------------

BLOCK_TAGS = (
    "system-reminder",
    "t3_code_instructions",
    "runtime_info",
    "pull_request_linking",
    "functions",
    "available-deferred-tools",
    "available_skills",
    "mcp_instructions",
    "user-memory",
    "memory",
)
BLOCK_RE = re.compile(r"<(%s)(?:\s[^>]*)?>.*?(?:</\1>|\Z)" % "|".join(re.escape(t) for t in BLOCK_TAGS), re.S)
# Instruction files and memory indexes pasted without tags.
INSTR_RE = re.compile(
    r"(?:Contents of [^\n]*(?:CLAUDE|AGENTS|GEMINI)\.md[^\n]*:|# Memoria de Nico|Codebase and user instructions are shown below)"
    r".*?(?=\n\n\n|\Z)",
    re.S,
)
CREDITS_RE = re.compile(r"competition/credits\S*?[?&](?:key|email)=", re.I)

SECRET_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S)),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}")),
    ("openrouter_key", re.compile(r"\bsk-or-(?:v\d-)?[A-Za-z0-9]{20,}")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}")),
    ("stripe_key", re.compile(r"\b(?:sk|pk|rk|whsec)_(?:live|test)_[A-Za-z0-9]{10,}")),
    ("stripe_key", re.compile(r"\bwhsec_[A-Za-z0-9]{20,}")),
    ("modal_token", re.compile(r"\b(?:ak|as|wk|ws)-[A-Za-z0-9]{16,}")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,})")),
    (
        "google_key",
        re.compile(
            r"\b(?:AIza[0-9A-Za-z_-]{30,}|ya29\.[0-9A-Za-z_-]{20,}|GOCSPX-[0-9A-Za-z_-]{10,}|1//0[0-9A-Za-z_-]{20,})"
        ),
    ),
    ("telnyx_key", re.compile(r"\bKEY[0-9A-F]{20,}_[A-Za-z0-9]{10,}")),
    ("meta_token", re.compile(r"\bEA[A-Za-z0-9]{2}[A-Za-z0-9]{60,}")),
    ("slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("whitecircle_key", re.compile(r"\b(?:wc|wcs|wck)[-_][A-Za-z0-9_-]{20,}")),
    (
        "generic_prefixed_key",
        re.compile(r"\b(?:fc|tvly|tvly-dev|gsk|pplx|nvapi|xai|r8|key|api)[-_][A-Za-z0-9_-]{24,}"),
    ),
    ("bearer", re.compile(r"(?i)\b(bearer|basic)([ \t]+)([A-Za-z0-9._~+/=-]{12,})")),
    ("cookie", re.compile(r"(?i)((?:set-)?cookie[\"']?\s*[:=]\s*[\"']?)([^\n\"']{8,})")),
    (
        "auth_header",
        re.compile(
            r"(?i)((?:authorization|x-api-key|api-key|x-auth-token|x-modal-[a-z-]+)[\"']?\s*[:=]\s*[\"']?)([^\s\"',}]{8,})"
        ),
    ),
    ("data_uri", re.compile(r"data:[a-z]+/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]{16,}")),
]
# Promo, activation and credit codes: an upper-case token with digits shortly after a word that names a code.
PROMO_RE = re.compile(
    r"((?i:code|c[oó]digo|promo|coupon|cup[oó]n|voucher|credits?|cr[eé]ditos|redeem|canje|activation|activaci[oó]n)"
    r"[^\n\"]{0,40}?)(?<![A-Za-z0-9_-])((?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])(?:[A-Z0-9]{3,16}(?:-[A-Z0-9]{3,})+|[A-Z0-9]{6,16}))(?![A-Za-z0-9_-])"
)
PROMO_AFTER_RE = re.compile(
    r"(?<![A-Za-z0-9_-])((?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])(?:[A-Z0-9]{3,16}(?:-[A-Z0-9]{3,})+|[A-Z0-9]{6,16}))(?![A-Za-z0-9_-])"
    r"([^\n\"]{0,30}?(?i:promo|coupon|voucher|activation|activaci[oó]n|redeem|canje)(?i:\s+code|\s+c[oó]digo)?)"
)
# NAME=VALUE where NAME says it holds a secret.
ASSIGN_RE = re.compile(
    r"(?i)\b([A-Za-z0-9_]*(?:key|token|secret|passw(?:or)?d|pwd|cookie|credential|session|auth)[A-Za-z0-9_]*)"
    r"(\"?\s*[:=]\s*[\"']?)([^\s\"'`,;)}\]]{8,})"
)
URL_RE = re.compile(r"\b(?:https?|wss?)://[^\s\"'<>`)\]}\\]+")
SECRET_PARAMS = re.compile(
    r"(?i)^(?:key|api_?key|token|access_token|refresh_token|id_token|auth|code|secret|password|pwd|sig|signature|"
    r"x-amz-[a-z-]+|x-goog-[a-z-]+|googleaccessid|expires|se|sp|sv|sr|skoid|sktid|ctx|session|sessionid|sid|state|"
    r"nonce|otp|email|e|user|username|login_hint|client_secret|ticket|t|k|hash|invite|ref|uid|account)$"
)
EMAIL_RE = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
EMAIL_KEEP = {"halo@whitecircle.ai", "noreply@anthropic.com"}
EMAIL_KEEP_DOMAINS = ("example.com", "example.org", "users.noreply.github.com")
PHONE_RE = re.compile(
    r"(?<![\w+])(?<!\d[ .,])(?:\+\d{1,3}[ .-]?\(?\d{1,4}\)?(?:[ .-]?\d{2,4}){2,4}"
    r"|\b[6789]\d{2}[ .]\d{2,3}[ .]\d{2,3}(?:[ .]\d{2,3})?\b"
    r"|\(\d{3}\)\s?\d{3}-\d{4})(?![\w])(?![ .,]\d)"
)
PHONE_CONTEXT_RE = re.compile(
    r"(?i)\b(tel(?:[eé]fono)?|phone|m[oó]vil|whatsapp|sms)\b[^\n\d]{0,20}(\+?\d[\d .-]{7,}\d)"
)
TS_NET_RE = re.compile(r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.ts\.net\b")
# Tailnet names (tail + hex, with a digit) written without the .ts.net domain.
TS_NAME_RE = re.compile(r"\btail(?=[0-9a-f]*\d)[0-9a-f]{3,}\b")
TS_IP_RE = re.compile(
    r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b|\bfd7a:115c:a1e0:[0-9a-f:]+", re.I
)
ACCOUNT_RES: list[tuple[str, re.Pattern]] = [
    ("account_id", re.compile(r"\b(?:acct|cus|sub|pi|ch|in|price|prod|seti|pm|cs_live|cs_test)_[A-Za-z0-9]{12,}")),
    ("account_id", re.compile(r"\bact_\d{6,}")),
    (
        "account_id",
        re.compile(
            r"(?i)\b((?:business|waba|phone_number|app|page|ad_?account|account|workspace|org(?:anization)?)[_ -]?id[\"']?\s*[:=]\s*[\"']?)([A-Za-z0-9_-]{6,})"
        ),
    ),
    ("account_id", re.compile(r"(?<![\d.])\d{15,17}(?![\d.])")),
]
MODAL_WS_RES = [
    re.compile(
        r"(modal\.com/(?:apps|storage|secrets|logs|settings|usage|id|deployments|environments)/)(?!\[)([^/\s\"'?#]+)"
    ),
    re.compile(r"\b([a-z0-9-]+)(--[a-z0-9-]+\.modal\.run)"),
]
HOME_RE = re.compile(re.escape(HOME) + r"(?![\w-])")
USER = os.path.basename(HOME)
USER_RE = re.compile(r"(?<![A-Za-z0-9])" + re.escape(USER) + r"(?![A-Za-z0-9])")
# /home/<first part of the user name>, as written in search patterns, or cut short by output truncation.
_FIRST = re.split(r"[-_.]", USER)[0]
_FIRST_PREFIXES = (_FIRST[:n] for n in range(len(_FIRST), min(3, len(_FIRST)) - 1, -1))
HOME_PREFIX_RE = re.compile(r"/home/(?:%s)(?![A-Za-z0-9])" % "|".join(re.escape(x) for x in _FIRST_PREFIXES))
ENCODED_HOME_RE = re.compile(r"-home-" + re.escape(USER))
OTHER_REPO_RE = re.compile(r"((?:~|\$HOME)/(?:src|\.t3/worktrees|work|code|projects)/)([A-Za-z0-9_.-]+)")
OTHER_ENCODED_RE = re.compile(r"(-home-user-(?:src|-t3-worktrees)-)([A-Za-z0-9_.]+(?:-[A-Za-z0-9_.]+)*)")
HEX_OR_UUID = re.compile(r"^(?:[0-9a-f]+|[0-9A-F]+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$")
BLOB_RE = re.compile(r"(?<![A-Za-z0-9_+/=-])[A-Za-z0-9_+/=-]{32,}(?![A-Za-z0-9_+/=-])")


def entropy(s: str) -> float:
    counts = collections.Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


def looks_random(tok: str) -> bool:
    core = tok.strip("=")
    if CANARY.search(core) or HEX_OR_UUID.match(core):
        return False
    if "/" in core and core.count("/") >= 2 and not ("+" in core or "=" in tok):
        return False  # a path
    if max(len(p) for p in re.split(r"[-_/.]", core)) < 16:
        return False  # a slug, a path or a model name: random tokens have long unbroken runs
    classes = sum(bool(re.search(p, core)) for p in (r"[a-z]", r"[A-Z]", r"\d"))
    return classes >= 3 and entropy(core) >= 4.0


@dataclass
class Redactor:
    """Redacts strings. Holds the secret literals and the deny-list terms; never exposes them."""

    secrets: list[str] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)
    project_names: tuple[str, ...] = PROJECT_NAMES
    keep_reasoning: bool = False  # model reasoning (thinking) is dropped unless asked for

    def __post_init__(self) -> None:
        vals = sorted({s for s in self.secrets if len(s) >= 8}, key=len, reverse=True)
        self._secret_re = re.compile("|".join(re.escape(v) for v in vals)) if vals else None
        terms = sorted({t.strip() for t in self.terms if t.strip()}, key=len, reverse=True)
        self._term_re = (
            re.compile(
                r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))(?:%s)(?![A-Za-z0-9])" % "|".join(re.escape(t) for t in terms), re.I
            )
            if terms
            else None
        )

    # -- helpers ---------------------------------------------------------------------------------------------
    def _sub(self, rx: re.Pattern, repl, text: str, counts: collections.Counter, cat: str) -> str:
        n = 0

        def f(m):
            nonlocal n
            out = repl(m) if callable(repl) else repl
            if out != m.group(0):
                n += 1
            return out

        text = rx.sub(f, text)
        if n:
            counts[cat] += n
        return text

    def _url(self, m: re.Match, counts: collections.Counter) -> str:
        url = m.group(0)
        if CREDITS_RE.search(url):
            counts["personal_link"] += 1
            return "[redacted: personal link]"
        try:
            parts = urlsplit(url)
        except ValueError:
            return url
        if not parts.query:
            return url
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        signed = any(
            k.lower().startswith(("x-amz-", "x-goog-")) or k.lower() in ("signature", "sig", "se", "sv")
            for k, _ in pairs
        )
        if signed:
            counts["signed_url"] += 1
            return url.split("?", 1)[0] + "?[redacted: signed query]"
        out, changed = [], False
        for k, v in pairs:
            if SECRET_PARAMS.match(k) and v and v != "[redacted]":
                out.append(f"{k}=[redacted]")
                changed = True
            else:
                out.append(f"{k}={v}" if v or "=" in parts.query else k)
        if not changed:
            return url
        counts["url_param"] += 1
        frag = "#" + parts.fragment if parts.fragment else ""
        return url.split("?", 1)[0] + "?" + "&".join(out) + frag

    # -- main ------------------------------------------------------------------------------------------------
    def text(self, s: str, counts: collections.Counter) -> str:
        if not s:
            return s
        s = self._sub(BLOCK_RE, M_PRIVATE, s, counts, "private_block")
        s = self._sub(INSTR_RE, M_PRIVATE, s, counts, "private_block")
        if self._secret_re:
            s = self._sub(self._secret_re, "[redacted: secret]", s, counts, "known_secret_literal")
        s = self._sub(URL_RE, lambda m: self._url(m, counts), s, counts, "url")
        for cat, rx in SECRET_PATTERNS:
            if cat in ("bearer", "cookie", "auth_header"):
                s = self._sub(
                    rx,
                    lambda m: m.group(0)
                    if CANARY.search(m.group(m.lastindex))
                    else m.group(0)[: m.start(m.lastindex) - m.start(0)] + "[redacted]",
                    s,
                    counts,
                    cat,
                )
            else:
                s = self._sub(
                    rx,
                    lambda m, c=cat: m.group(0) if CANARY.search(m.group(0)) else f"[redacted: {c}]",
                    s,
                    counts,
                    cat,
                )
        s = self._sub(ASSIGN_RE, self._assign, s, counts, "secret_assignment")
        s = self._sub(PROMO_RE, lambda m: m.group(1) + "[redacted: code]", s, counts, "promo_code")
        s = self._sub(PROMO_AFTER_RE, lambda m: "[redacted: code]" + m.group(2), s, counts, "promo_code")
        s = self._sub(EMAIL_RE, self._email, s, counts, "email")
        s = self._sub(
            PHONE_CONTEXT_RE, lambda m: m.group(0).replace(m.group(2), "[redacted: phone]"), s, counts, "phone"
        )
        s = self._sub(PHONE_RE, self._phone, s, counts, "phone")
        s = self._sub(TS_NET_RE, "[redacted: tailnet host]", s, counts, "tailnet")
        s = self._sub(TS_IP_RE, "[redacted: tailnet ip]", s, counts, "tailnet")
        s = self._sub(TS_NAME_RE, "[redacted: tailnet]", s, counts, "tailnet")
        for cat, rx in ACCOUNT_RES:
            if rx.groups >= 2:
                s = self._sub(rx, lambda m: m.group(1) + "[redacted]", s, counts, cat)
            else:
                s = self._sub(rx, "[redacted: account id]", s, counts, cat)
        s = self._sub(MODAL_WS_RES[0], lambda m: m.group(1) + "[workspace]", s, counts, "modal_workspace")
        s = self._sub(MODAL_WS_RES[1], lambda m: "[workspace]" + m.group(2), s, counts, "modal_workspace")
        s = self._sub(HOME_RE, "~", s, counts, "home_path")
        s = self._sub(ENCODED_HOME_RE, "-home-user", s, counts, "home_path")
        s = self._sub(USER_RE, "user", s, counts, "home_path")
        s = self._sub(HOME_PREFIX_RE, "/home/user", s, counts, "home_path")
        s = self._sub(OTHER_REPO_RE, self._other_repo, s, counts, "other_repo")
        s = self._sub(OTHER_ENCODED_RE, self._other_encoded, s, counts, "other_repo")
        if self._term_re:
            s = self._sub(self._term_re, "[redacted: name]", s, counts, "name")
        s = self._sub(
            BLOB_RE, lambda m: "[redacted: blob]" if looks_random(m.group(0)) else m.group(0), s, counts, "random_blob"
        )
        return s

    def _assign(self, m: re.Match) -> str:
        name, sep, val = m.groups()
        if val.startswith("[redacted") or CANARY.search(val):
            return m.group(0)
        # Leave code alone: identifiers, attribute access, calls, env lookups, placeholders.
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?:\(.*)?", val) and not looks_random(
            val
        ):
            if not re.search(r"\d", val) or len(val) < 20:
                return m.group(0)
        if val.startswith(("$", "<", "{", "os.", "None", "True", "False", "...", "*")) or set(val) <= set("*xX.-_"):
            return m.group(0)
        if not (looks_random(val) or len(val) >= 16 or re.search(r"\d", val) and re.search(r"[A-Za-z]", val)):
            return m.group(0)
        return f"{name}{sep}[redacted]"

    def _email(self, m: re.Match) -> str:
        addr = m.group(0)
        low = addr.lower()
        if (
            low in EMAIL_KEEP
            or low.endswith(EMAIL_KEEP_DOMAINS)
            or re.search(r"\.(?:py|md|json|ya?ml|txt|sh|js|ts)$", low)
        ):
            return addr
        if "@" in addr and re.match(r"^[\w.-]+@\d", addr):  # e.g. package@1.2.3
            return addr
        return "[redacted: email]"

    def _phone(self, m: re.Match) -> str:
        s = m.group(0)
        digits = re.sub(r"\D", "", s)
        if len(digits) < 9 or len(digits) > 15:
            return s
        if re.fullmatch(r"\d{4}[-.]\d{2}[-.]\d{2}.*", s.strip("+")):  # a date
            return s
        return "[redacted: phone]"

    def _other_repo(self, m: re.Match) -> str:
        name = m.group(2)
        if name in self.project_names or name.startswith("halo"):
            return m.group(0)
        return m.group(1) + "[other-repo]"

    def _other_encoded(self, m: re.Match) -> str:
        name = m.group(2)
        if any(name.startswith(p) for p in self.project_names):
            return m.group(0)
        return m.group(1) + "[other-repo]"

    def deep(self, obj: Any, counts: collections.Counter) -> Any:
        if isinstance(obj, str):
            return self.text(obj, counts)
        if isinstance(obj, list):
            return [self.deep(x, counts) for x in obj]
        if isinstance(obj, dict):
            return {k: self.deep(v, counts) for k, v in obj.items()}
        return obj


# ---------------------------------------------------------------------------------------------------------------
# Tool classification
# ---------------------------------------------------------------------------------------------------------------

BROWSER_PREFIXES = (
    "mcp__helium__",
    "mcp__playwright__",
    "mcp__plugin_comet-kvm",
    "mcp__t3-code__preview_",
    "mcp__t3-code__device_",
    "mcp__computer",
    "computer",
    "browser_",
    "mcp_helium",
    "mcp_playwright",
    "open_browser",
    "read_browser",
    "capture_browser",
    "browser",
)
ASSISTANT_PREFIXES = ("mcp__secretaria__", "mcp_secretaria")
TOOL_LIST_TOOLS = (
    "ToolSearch",
    "mcp__t3-code__orchestrator_capabilities",
    "list_mcp_resources",
    "ListMcpResourcesTool",
)
# Commands that print secrets: readers pointed at a secrets file, password and auth helpers, environment dumps.
# Commands that only load a secrets file (`. .secrets/x.env`, `--env-file`) keep their output; the text patterns
# and the literal check still apply to it.
SECRET_FILE = r"(?:\.secrets\b|\.env\b|credits|\.netrc|\.git-credentials|\.modal\.toml|cookies|\.npmrc|\.pypirc)"
SECRET_CMD_RE = re.compile(
    r"(?i)(?:(?<![-\w./])(?:cat|head|tail|less|more|grep|rg|egrep|sed|awk|strings|xxd|hexdump|base64|od|cut|sort|uniq|diff|jq|bat|"
    r"cp|tee|wc|file|stat|ls|find|open)\b[^|;&\n]*" + SECRET_FILE + r")"
    r"|\bpython[0-9.]*\b[^|;&\n]*(?:open|read_text|load_dotenv|dotenv)[^|;&\n]*"
    + SECRET_FILE
    + r"|\bpw\s+\w|\bcli-auth\b|\bgh\s+auth\b|\bprintenv\b|(?:^|[;&|(]\s*)env\s*(?:$|[|;&)])|\bset\s*(?:$|\|)"
    r"|\becho\b[^|;&\n]*\$\{?[A-Za-z_]*(?:KEY|TOKEN|SECRET|PASS|COOKIE)|\bexport\s+-p\b|\bdeclare\s+-x\b"
    r"|\bmodal\s+token\b|\bhuggingface-cli\s+whoami\b|\bhf\s+auth\b|credits"
)
OUTSIDE_CMD_RE = re.compile(
    r"(?i)(~/\.claude|/\.claude/|\.gemini|\.t3/userdata|\.config/|secretaria|ubuntuopt|memoria|"
    r"\bps\b|\bpgrep\b|\bsystemctl\b|\bjournalctl\b|\bdocker ps\b|\btailscale\b|\bss -|\bnetstat\b|\blsof\b|"
    r"\btop\b|\bhtop\b|\bhistory\b|\bcrontab\b|\bwho\b|\blast\b|\bcomposio\b|\bgh api user|\bnvidia-smi\b|"
    r"agent-capacity|\bfree\b|\bdf\b|\bdu -sh ~|ls -la? ~/?(?:\s|$)|ls ~/src|~/\.t3/worktrees/?(?:\s|$)|"
    # installed tools and the shared temporary directory as a whole: an inventory of the machine
    r"(?:~|\$HOME|\$\{HOME\})/\.local/|\bls\b(?:\s+-[A-Za-z0-9]+)*\s+/tmp/?(?=$|[\s;&|)]))"
)


def in_project(path: str) -> bool:
    p = path.replace(HOME, "~")
    if "/.secrets" in p or p.endswith(".env") or "/.env" in p:
        return False
    return any(f"/{n}" in p or p.startswith(n) for n in PROJECT_NAMES) or p.startswith(
        ("/tmp/halo", "~/.cache/halo-scout", "/tmp/")
    )


# Shell commands that drive a browser (DevTools protocol, page scripts): their output is a web page.
BROWSER_CMD_RE = re.compile(
    r"(?i)(?:\b9222\b|devtools|\bcdp\b|cdp[-_]|puppeteer|playwright|chromium|chrome\b|helium|"
    r"document\.(?:querySelector|body|title|cookie)|location\.href|innerText|\bxdotool\b|\bscrot\b|"
    r"\bimport\s+-window\b|halo-cred/)"
)
REPO_ROOTS_RE = re.compile(r"(?:~|\$HOME|\$\{HOME\})/(?:src|\.t3/worktrees)(?:/([A-Za-z0-9_.-]*))?")
BARE_HOME_RE = re.compile(r"(?:^|[\s=(])(?:~|\$HOME|\$\{HOME\})/?(?=$|[\s;&|)\"'])")


def other_repo_in(cmd: str) -> bool:
    """The command touches the home directory itself, the roots that hold every repository, or another repository."""
    c = cmd.replace(HOME, "~")
    if BARE_HOME_RE.search(c):
        return True
    for m in REPO_ROOTS_RE.finditer(c):
        if not (m.group(1) or "").startswith("halo"):
            return True
    return False


def output_policy(name: str, args: dict | None) -> str | None:
    """A marker that replaces the whole output of this tool call, or None to keep it (redacted)."""
    args = args or {}
    lname = name.lower()
    if (
        name.startswith(BROWSER_PREFIXES)
        or lname.startswith(BROWSER_PREFIXES)
        or "helium" in lname
        or "playwright" in lname
    ):
        return M_BROWSER
    if name.startswith(ASSISTANT_PREFIXES) or "secretaria" in lname:
        return M_ASSISTANT
    if name in TOOL_LIST_TOOLS or name == "Skill":
        return M_TOOLS if name != "Skill" else None
    path = (
        args.get("file_path")
        or args.get("path")
        or args.get("Path")
        or args.get("AbsolutePath")
        or args.get("notebook_path")
    )
    if lname in (
        "read",
        "read_file",
        "view_file",
        "notebookread",
        "list_dir",
        "list_directory",
        "glob",
        "grep",
        "grep_search",
    ) or lname.startswith("read"):
        target = str(path or args.get("pattern") or "")
        if path and not in_project(str(path)):
            return M_OUTSIDE
        if not path and ("~/" in target and not in_project(target)):
            return M_OUTSIDE
    if lname in ("bash", "run_command", "shell", "exec_command", "run_shell_command", "monitor"):
        cmd = str(args.get("command") or args.get("CommandLine") or args.get("cmd") or "")
        cwd = str(args.get("Cwd") or args.get("cwd") or "")
        if BROWSER_CMD_RE.search(cmd):
            return M_BROWSER
        if SECRET_CMD_RE.search(cmd):
            return M_SECRET_CMD
        if OUTSIDE_CMD_RE.search(cmd) or other_repo_in(cmd) or (cwd and not in_project(cwd)):
            return M_OUTSIDE
    return None


def redact_tool_input(name: str, args: Any, r: Redactor, counts: collections.Counter) -> Any:
    if not isinstance(args, dict):
        return r.deep(args, counts)
    lname = name.lower()
    if name.startswith(ASSISTANT_PREFIXES) or "secretaria" in lname:
        counts["assistant_tool_input"] += 1
        return {"_": "[redacted: personal assistant tool input]"}
    out = {}
    browser = name.startswith(BROWSER_PREFIXES) or "helium" in lname or "playwright" in lname
    path = args.get("file_path") or args.get("path") or args.get("Path") or args.get("TargetFile")
    writes_outside = (
        lname
        in (
            "write",
            "edit",
            "multiedit",
            "notebookedit",
            "write_file",
            "edit_file",
            "write_to_file",
            "replace_file_content",
            "multi_replace_file_content",
        )
        and path
        and not in_project(str(path))
    )
    for k, v in args.items():
        if browser and k in ("value", "text", "values", "elements", "fields", "keys", "function"):
            counts["browser_typed"] += 1
            out[k] = M_TYPED if k != "function" else r.text(str(v), counts)
            continue
        if browser and isinstance(v, str) and "?" in v and URL_RE.search(v):
            v = URL_RE.sub(
                lambda m: m.group(0).split("?", 1)[0] + "?[redacted: query]" if "?" in m.group(0) else m.group(0), v
            )
            counts["browser_query"] += 1
        if writes_outside and k in (
            "content",
            "new_string",
            "old_string",
            "edits",
            "new_source",
            "CodeContent",
            "ReplacementContent",
            "TargetContent",
            "ReplacementChunks",
        ):
            counts["outside_write"] += 1
            out[k] = M_FILE
            continue
        out[k] = r.deep(v, counts)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Claude Code records
# ---------------------------------------------------------------------------------------------------------------

KEEP_TYPES = {"user", "assistant", "system"}
KEEP_FIELDS = (
    "type",
    "uuid",
    "parentUuid",
    "isSidechain",
    "timestamp",
    "sessionId",
    "agentId",
    "isMeta",
    "isCompactSummary",
    "subtype",
)
SKILL_BODY = re.compile(
    r"^\s*(?:Base directory for this skill|<command-message>|<command-name>/[a-z-]+</command-name>\s*<command-message>)"
)


@dataclass
class ClaudeContext:
    tools: dict[str, tuple[str, dict]] = field(default_factory=dict)


def _credits_block(obj: Any) -> bool:
    return bool(CREDITS_RE.search(json.dumps(obj, ensure_ascii=False)))


def redact_content_block(
    b: Any, role: str, ctx: ClaudeContext, r: Redactor, counts: collections.Counter
) -> Any | None:
    if not isinstance(b, dict):
        return r.deep(b, counts)
    t = b.get("type")
    if t == "image" or t == "document":
        counts["image"] += 1
        return {"type": "text", "text": M_IMAGE}
    if t == "redacted_thinking":
        return None
    if t == "thinking":
        if not r.keep_reasoning:
            counts["reasoning_dropped"] += 1
            return None
        return {"type": "thinking", "thinking": r.text(b.get("thinking", ""), counts)}
    if t == "text":
        txt = b.get("text", "")
        if role == "user" and SKILL_BODY.match(txt) and "Base directory for this skill" in txt:
            counts["skill_body"] += 1
            return {"type": "text", "text": M_SKILL}
        if _credits_block(b):
            counts["personal_link_block"] += 1
            return {"type": "text", "text": M_CREDITS}
        return {"type": "text", "text": r.text(txt, counts)}
    if t == "tool_use":
        name = b.get("name", "")
        ctx.tools[b.get("id", "")] = (name, b.get("input") if isinstance(b.get("input"), dict) else {})
        return {
            "type": "tool_use",
            "id": b.get("id"),
            "name": name,
            "input": redact_tool_input(name, b.get("input"), r, counts),
        }
    if t == "tool_result":
        name, args = ctx.tools.get(b.get("tool_use_id", ""), ("?", {}))
        marker = output_policy(name, args)
        content = b.get("content")
        if marker is None and _credits_block(content):
            marker = M_CREDITS
        if marker is None and "<functions>" in json.dumps(content):
            marker = M_TOOLS
        if marker is not None:
            counts["dropped_output:" + marker.split(": ", 1)[1].rstrip("]")] += 1
            new = marker
        elif isinstance(content, list):
            new = [x for x in (redact_content_block(x, "tool", ctx, r, counts) for x in content) if x is not None]
        else:
            new = r.text(content if isinstance(content, str) else json.dumps(content), counts)
        out = {"type": "tool_result", "tool_use_id": b.get("tool_use_id"), "content": new}
        if b.get("is_error"):
            out["is_error"] = True
        return out
    # Unknown block kinds (server tool results, search results, ...): keep a redacted copy.
    if _credits_block(b):
        counts["personal_link_block"] += 1
        return {"type": "text", "text": M_CREDITS}
    return r.deep(b, counts)


def redact_claude_record(rec: dict, ctx: ClaudeContext, r: Redactor, counts: collections.Counter) -> dict | None:
    t = rec.get("type")
    if t not in KEEP_TYPES:
        counts["dropped_record:" + str(t)] += 1
        return None
    if t == "system" and rec.get("subtype") != "compact_boundary":
        counts["dropped_record:system/" + str(rec.get("subtype"))] += 1
        return None
    out = {k: rec[k] for k in KEEP_FIELDS if k in rec}
    if t == "system":
        out["content"] = r.text(str(rec.get("content", "")), counts)
        return out
    msg = rec.get("message") if isinstance(rec.get("message"), dict) else {}
    role = msg.get("role", t)
    m: dict[str, Any] = {"role": role}
    if msg.get("model"):
        m["model"] = msg["model"]
    c = msg.get("content")
    if isinstance(c, str):
        if t == "user" and (
            rec.get("isMeta") and SKILL_BODY.match(c) or c.lstrip().startswith("Base directory for this skill")
        ):
            counts["skill_body"] += 1
            c = M_SKILL
        elif _credits_block(c):
            counts["personal_link_block"] += 1
            c = M_CREDITS
        else:
            c = r.text(c, counts)
        m["content"] = c
    elif isinstance(c, list):
        m["content"] = [x for x in (redact_content_block(b, role, ctx, r, counts) for b in c) if x is not None]
        if c and not m["content"]:
            return None  # every block was reasoning; nothing is left to show
    else:
        m["content"] = []
    if isinstance(msg.get("usage"), dict):
        u = msg["usage"]
        m["usage"] = {
            k: u[k]
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
            if k in u
        }
    out["message"] = m
    return out


def claude_user_text(rec: dict) -> str:
    """Text a person or a delegating agent wrote in this record (not tool output)."""
    if rec.get("type") != "user":
        return ""
    c = (rec.get("message") or {}).get("content") if isinstance(rec.get("message"), dict) else None
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return ""


# ---------------------------------------------------------------------------------------------------------------
# Gemini (antigravity) records
# ---------------------------------------------------------------------------------------------------------------

GEMINI_FIELDS = (
    "step_index",
    "source",
    "type",
    "status",
    "created_at",
    "model",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
)
USER_REQ_RE = re.compile(r"<user_request>(.*?)(?:</user_request>|\Z)", re.S)


@dataclass
class GeminiContext:
    pending: collections.deque = field(default_factory=collections.deque)


def gemini_user_text(rec: dict) -> str:
    if rec.get("type") != "USER_INPUT":
        return ""
    c = rec.get("content") or ""
    m = USER_REQ_RE.findall(c)
    return "\n".join(m) if m else c


def redact_gemini_record(rec: dict, ctx: GeminiContext, r: Redactor, counts: collections.Counter) -> dict | None:
    t = rec.get("type")
    out = {k: rec[k] for k in GEMINI_FIELDS if k in rec}
    if rec.get("media"):
        counts["image"] += 1
    if t == "USER_INPUT":
        req = USER_REQ_RE.findall(rec.get("content") or "")
        text = "\n".join(req) if req else (rec.get("content") or "")
        if req:
            counts["private_block"] += 1  # harness instructions around the request
        out["content"] = M_CREDITS if CREDITS_RE.search(text) else r.text(text, counts)
        return out
    if t == "PLANNER_RESPONSE":
        if rec.get("content"):
            out["content"] = r.text(rec["content"], counts)
        if rec.get("thinking"):
            if r.keep_reasoning:
                out["thinking"] = r.text(rec["thinking"], counts)
            else:
                counts["reasoning_dropped"] += 1
        calls = []
        for tc in rec.get("tool_calls") or []:
            name = tc.get("name", "")
            args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            ctx.pending.append((name, args))
            calls.append({"name": name, "args": redact_tool_input(name, args, r, counts)})
        if calls:
            out["tool_calls"] = calls
        if rec.get("error"):
            out["error"] = r.text(str(rec["error"]), counts)
        return out
    if t == "GENERIC":
        name, args = ctx.pending.popleft() if ctx.pending else ("?", {})
        content = rec.get("content") or ""
        marker = output_policy(name, args)
        if marker is None and CREDITS_RE.search(content):
            marker = M_CREDITS
        if marker is not None:
            counts["dropped_output:" + marker.split(": ", 1)[1].rstrip("]")] += 1
            out["content"] = marker
        else:
            out["content"] = r.text(content, counts)
        out["tool"] = name
        if rec.get("error"):
            out["error"] = r.text(str(rec["error"]), counts)
        return out
    # SYSTEM_MESSAGE, CHECKPOINT and anything else: text only.
    content = rec.get("content") or ""
    out["content"] = M_CREDITS if CREDITS_RE.search(content) else r.text(content, counts)
    if rec.get("error"):
        out["error"] = r.text(str(rec["error"]), counts)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Secrets, files, manifest
# ---------------------------------------------------------------------------------------------------------------

TOKEN_IN_NOTE = re.compile(r"[A-Za-z0-9_\-.~+/=]{12,}")
SECRET_NAME_RE = re.compile(r"(?i)key|token|secret|pass|pwd|code|cookie|cred|auth|session|sid|id$|email|user")


def load_secret_values(secrets_dir: Path) -> list[tuple[str, str]]:
    """(source file name, value) for every secret-like value in the files of `secrets_dir`. Never printed."""
    vals: list[tuple[str, str]] = []
    if not secrets_dir or not secrets_dir.is_dir():
        return vals
    for p in sorted(secrets_dir.iterdir()):
        if not p.is_file():
            continue
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            m = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
            if not m:
                continue
            name, v = m.group(1), m.group(2).strip().strip("'\"")
            if v and (SECRET_NAME_RE.search(name) or looks_random(v)):
                vals.append((p.name, v))
        for um in URL_RE.finditer(text):
            url = um.group(0)
            if "?" in url:
                for k, v in parse_qsl(urlsplit(url).query, keep_blank_values=True):
                    if v:
                        vals.append((p.name, v))
                        vals.append((p.name, unquote(v)))
                        if "@" in v:
                            vals.append((p.name, v.split("@")[0]))
                if CREDITS_RE.search(url) or "key=" in url:
                    vals.append((p.name, url))
        for tm in TOKEN_IN_NOTE.finditer(text):
            tok = tm.group(0).strip(".")
            if looks_random(tok) or re.fullmatch(r"[A-Z0-9]{4,}(?:-[A-Z0-9]{4,}){2,}", tok):
                vals.append((p.name, tok))
    seen, out = set(), []
    for src, v in vals:
        if v not in seen and len(v) >= 8:
            seen.add(v)
            out.append((src, v))
    return out


def load_terms(path: Path | None) -> list[str]:
    if not path or not path.exists():
        return []
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def find_leaks(paths: Iterable[Path], values: list[tuple[str, str]], min_len: int = 12) -> list[tuple[str, str, int]]:
    """(output file, secret source file, value length) for each secret value still present. Streams line by line."""
    vals = [(s, v) for s, v in values if len(v) >= min_len]
    if not vals:
        return []
    rx = re.compile("|".join(re.escape(v) for _, v in sorted(vals, key=lambda x: -len(x[1]))))
    src = {v: s for s, v in vals}
    hits = set()
    for p in paths:
        with open(p, errors="replace") as fh:
            for line in fh:
                for m in rx.finditer(line):
                    hits.add((str(p), src.get(m.group(0), "?"), len(m.group(0))))
    return sorted(hits)


@dataclass
class FileStats:
    source: str
    output: str
    harness: str
    session_id: str
    models: set = field(default_factory=set)
    first: str | None = None
    last: str | None = None
    records_in: int = 0
    records_out: int = 0
    bad_lines: int = 0
    bytes_in: int = 0
    bytes_out: int = 0
    counts: collections.Counter = field(default_factory=collections.Counter)

    def as_json(self) -> dict:
        return {
            "file": self.output,
            "session_id": self.session_id,
            "harness": self.harness,
            "models": sorted(m for m in self.models if m),
            "first_timestamp": self.first,
            "last_timestamp": self.last,
            "records_in": self.records_in,
            "records_out": self.records_out,
            "unparsable_lines_dropped": self.bad_lines,
            "bytes_before": self.bytes_in,
            "bytes_after": self.bytes_out,
            "redactions": dict(sorted(self.counts.items())),
        }


def scan_session(path: Path, harness: str) -> tuple[str | None, str | None, bool]:
    """(first timestamp, last timestamp, has a personal credits link in a message written by a person or agent)."""
    first = last = None
    personal = False
    with open(path, errors="replace") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            ts = rec.get("timestamp") or rec.get("created_at")
            if ts:
                first = first or ts
                last = ts
            if "credits" in line:
                txt = claude_user_text(rec) if harness == "claude" else gemini_user_text(rec)
                if CREDITS_RE.search(txt) and re.search(r"[?&]key=", txt):
                    personal = True
    return first, last, personal


def redact_file(src: Path, dst: Path, harness: str, r: Redactor, stats: FileStats) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    ctx: Any = ClaudeContext() if harness == "claude" else GeminiContext()
    stats.bytes_in = src.stat().st_size
    with open(src, errors="replace") as fh, open(dst, "w") as out:
        for line in fh:
            if not line.strip():
                continue
            stats.records_in += 1
            try:
                rec = json.loads(line)
            except ValueError:
                stats.bad_lines += 1
                continue
            if not isinstance(rec, dict):
                stats.bad_lines += 1
                continue
            ts = rec.get("timestamp") or rec.get("created_at")
            if ts:
                stats.first = stats.first or ts
                stats.last = ts
            if harness == "claude":
                new = redact_claude_record(rec, ctx, r, stats.counts)
                if new and isinstance(new.get("message"), dict) and new["message"].get("model"):
                    stats.models.add(new["message"]["model"])
            else:
                new = redact_gemini_record(rec, ctx, r, stats.counts)
                if new and new.get("model"):
                    stats.models.add(new["model"])
            if new is None:
                continue
            out.write(json.dumps(new, ensure_ascii=False) + "\n")
            stats.records_out += 1
    stats.bytes_out = dst.stat().st_size


def discover(claude_dirs: list[Path], gemini: list[Path]) -> list[tuple[str, Path, str, str]]:
    """(harness, original path, relative output path, session id) for each session file."""
    found = []
    for d in claude_dirs:
        for p in sorted(d.glob("*.jsonl")):
            sid = p.stem
            found.append(("claude", p, f"claude/{sid}.jsonl", sid))
            for sub in sorted((d / sid / "subagents").glob("*.jsonl")) if (d / sid / "subagents").is_dir() else []:
                found.append(("claude", sub, f"claude/{sid}/subagents/{sub.name}", f"{sid}/{sub.stem}"))
    for p in gemini:
        sid = p.parent.parent.parent.name
        found.append(("gemini", p, f"gemini/{sid}.jsonl", sid))
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--claude-dir", type=Path, action="append", default=[])
    ap.add_argument("--gemini-transcript", type=Path, action="append", default=[])
    ap.add_argument("--since", default="2026-12-01")
    ap.add_argument("--secrets", type=Path)
    ap.add_argument("--terms", type=Path)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--exclude", action="append", default=[], help="session id to leave out, as ID=REASON")
    ap.add_argument("--keep-reasoning", action="store_true", help="keep model reasoning (dropped by default)")
    args = ap.parse_args(argv)

    secrets = load_secret_values(args.secrets) if args.secrets else []
    r = Redactor(secrets=[v for _, v in secrets], terms=load_terms(args.terms), keep_reasoning=args.keep_reasoning)
    snap, red = args.work / "snapshots", args.work / "redacted"
    if red.exists():
        shutil.rmtree(red)
    forced = dict(e.split("=", 1) for e in args.exclude)

    manifest = {"included": [], "excluded": []}
    outputs = []
    for harness, orig, rel, sid in discover(args.claude_dir, args.gemini_transcript):
        copy = snap / rel
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(orig, copy)  # snapshot; the original is only read
        first, last, personal = scan_session(copy, harness)
        root_sid = sid.split("/")[0]
        reason = None
        if root_sid in forced or sid in forced:
            reason = forced.get(sid) or forced.get(root_sid)
        elif personal:
            reason = "a message in the session carries a personal credits link"
        elif not last or last[:10] < args.since:
            reason = f"no activity on or after {args.since}"
        if reason:
            manifest["excluded"].append(
                {"session_id": sid, "harness": harness, "reason": reason, "bytes": copy.stat().st_size}
            )
            print(f"exclude {harness} {sid}: {reason}", file=sys.stderr)
            continue
        st = FileStats(source=str(orig).replace(HOME, "~"), output=rel, harness=harness, session_id=sid)
        redact_file(copy, red / rel, harness, r, st)
        manifest["included"].append(st.as_json())
        outputs.append(red / rel)
        print(
            f"redact  {harness} {sid}: {st.records_in}->{st.records_out} records, {st.bytes_in}->{st.bytes_out} bytes",
            file=sys.stderr,
        )

    leaks = find_leaks(outputs, secrets)
    manifest["secret_values_checked"] = sum(1 for _, v in secrets if len(v) >= 12)
    manifest["secret_values_found_after_redaction"] = len(leaks)
    (args.work / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if leaks:
        for f, s, n in leaks:
            print(f"LEAK {f}: a value from {s} ({n} chars) is still present", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
