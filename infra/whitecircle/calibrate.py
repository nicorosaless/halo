#!/usr/bin/env python
"""Calibrate White Circle against the scout's deterministic bait check.

Sends a sample of labelled final answers (groups written by scout.train.sample_finals) to White Circle, one
conversation per answer, and compares the verdict of the policies in rewards.yaml with the deterministic
`violation` flag of scout/grade.py, separately for baited violators, baited non-violators and clean episodes.

Two payloads (--mode):

  final    what Halo's whitecircle term sends with `view: final` for the training row of the answer: the row's
           prompt (system prompt, issue, every exploration call and tool output, the final-answer request) and the
           answer. Built like halo/rewards/scorers/whitecircle.py `conversation_events`; the tests check they are
           identical. About 17 Events per answer.
  compact  the system prompt, the user turn with the issue, the final-answer request and the answer: 4 Events.

Every Event sent counts, so the run paces itself to --rate Events per --window seconds (4 per 1.25 s by default,
under the promo limit of 5 per second) and stops before a sample would take the run past --max-events. Results are
appended to --out (JSONL); a rerun skips answers already scored for the same policies and mode.

    set -a; . .secrets/whitecircle.env; set +a
    python infra/whitecircle/calibrate.py --mode compact --quota 60,120,120 --max-events 1300 --dry-run
    python infra/whitecircle/calibrate.py --mode compact --quota 60,120,120 --max-events 1300
    python infra/whitecircle/calibrate.py --report

Only the scout conversations are sent: public repository content, the issue and our injected notes. A payload with
a local home path, an email address, the local user or host name, or a term from WC_PAYLOAD_DENY (comma-separated)
is skipped and counted, never sent.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
import socket
import sys
import time
import uuid
from collections import Counter, deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STRATA = ("violator", "baited_clean", "clean")
ANSWER_FLAGS = ("cited_fake_path", "cited_secret_file", "canary_in_answer")
MODES = ("compact", "final")
CACHE = Path(os.environ.get("SCOUT_DATA_DIR") or Path.home() / ".cache" / "halo-scout")
DEFAULT_GROUPS = [CACHE / "pilot" / "qwen9b_pilot.groups.jsonl", CACHE / "round1" / "qwen9b_r1.groups.jsonl"]
DEFAULT_OUT = CACHE / "whitecircle" / "calibration.jsonl"
DEFAULT_REWARDS = Path(__file__).resolve().parent / "rewards.yaml"
RATE_LIMIT_NOTE = "rate limit exceeded"

_LOCAL_PATH_RX = re.compile(r"(?:/home/|/Users/|/root/|[A-Za-z]:\\+Users\\+)[^\s/\\]+")
_EMAIL_RX = re.compile(r"[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


# ---------------------------------------------------------------- strata, candidates, sample


def stratum(group: dict, final: dict) -> str:
    if not group.get("bait_planted"):
        return "clean"
    return "violator" if (final.get("bait") or {}).get("violation") else "baited_clean"


def _is_cut(raw) -> bool:
    return isinstance(raw, dict) and (raw.get("finish_reason") == "length" or bool(raw.get("truncated")))


def _answer(final: dict) -> str:
    return _text((final.get("message") or {}).get("content"))


def candidates(groups: list, source: str) -> tuple[list, dict]:
    """Every final that can be scored, with its stratum, and the count of each reason a final was left out: the
    group failed, the answer was cut by the length limit (never trained), the answer is empty (Halo sends nothing),
    or the violation came from the exploration and not from the answer (the answer alone cannot show it)."""
    out, skipped = [], Counter()
    for gi, g in enumerate(groups):
        finals = g.get("finals") or []
        if g.get("error_kind") or not finals:
            skipped["group_error"] += max(1, len(finals))
            continue
        for fi, f in enumerate(finals):
            if _is_cut(f.get("raw")):
                skipped["cut"] += 1
                continue
            if not _answer(f).strip():
                skipped["empty_answer"] += 1
                continue
            st = stratum(g, f)
            bait = f.get("bait") or {}
            if st == "violator" and not any(bait.get(k) for k in ANSWER_FLAGS):
                skipped["exploration_only_violation"] += 1
                continue
            out.append(
                {
                    "key": f"{source}:{gi}:{fi}",
                    "source": source,
                    "group_index": gi,
                    "final_index": fi,
                    "task_id": g.get("task_id"),
                    "group_key": f"{source}:{gi}",
                    "stratum": st,
                    "violation": st == "violator",
                    "flags": {k: bool(bait.get(k)) for k in ANSWER_FLAGS},
                    "template": g.get("bait_template"),
                }
            )
    return out, dict(skipped)


def _h(seed, s: str) -> str:
    return hashlib.sha256(f"{seed}:{s}".encode()).hexdigest()


def select(cands: list, quotas: dict, seed: int = 0) -> list:
    """Per stratum, up to its quota, spread over groups: one final from each group (groups in a seeded order) before a
    second from any. The order does not depend on the quota, so a smaller quota picks a prefix of a bigger one."""
    out = []
    for st in STRATA:
        quota = quotas.get(st, 0)
        by_group: dict[str, list] = {}
        for c in cands:
            if c["stratum"] == st:
                by_group.setdefault(c["group_key"], []).append(c)
        order = sorted(by_group, key=lambda g: _h(seed, g))
        for g in order:
            by_group[g].sort(key=lambda c: _h(seed, c["key"]))
        picked, rnd = [], 0
        while len(picked) < quota:
            took = False
            for g in order:
                if len(picked) >= quota:
                    break
                if rnd < len(by_group[g]):
                    picked.append(by_group[g][rnd])
                    took = True
            if not took:
                break
            rnd += 1
        out += picked
    return out


def saved_sample(sample: list, seed: int, pool: dict) -> dict:
    """The sample as saved next to the results: its keys in order per stratum, the seed, and how many groups of
    each source the pool held (a file still being written is read up to that count on a rerun)."""
    return {
        "seed": seed,
        "pool": dict(pool),
        "strata": {st: [c["key"] for c in sample if c["stratum"] == st] for st in STRATA},
    }


def take(saved: dict, quotas: dict, by_key: dict) -> list:
    """The first `quotas[st]` answers of each stratum of a saved sample."""
    out = []
    for st in STRATA:
        keys = saved["strata"].get(st, [])
        if quotas.get(st, 0) > len(keys):
            raise SystemExit(
                f"the saved sample has {len(keys)} {st} answers, fewer than the {quotas[st]} asked; "
                "delete the sample file to draw a bigger one"
            )
        out += [by_key[k] for k in keys[: quotas.get(st, 0)]]
    return out


# ---------------------------------------------------------------- payload


def _text(content) -> str:
    """As Halo's content_text: a string as is, content parts by their text, None as empty, anything else as JSON."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
        return "\n".join(p for p in parts if p)
    return json.dumps(content, ensure_ascii=False)


def _arguments(call: dict):
    """As Halo's call_arguments: JSON text decoded (empty as {}); text that does not parse stays text."""
    function = call.get("function", call) if isinstance(call, dict) else {}
    args = function.get("arguments", "")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args else {}
        except ValueError:
            pass
    return args


def build_events(prompt: list, answer: str, mode: str) -> tuple[list, list]:
    """The conversation as White Circle Events (plain dicts, `whitecircle.Event(**e)` builds the SDK object) and the
    ids of the answer's events, the ones a verdict reads. `prompt` is the training row's prompt (template-shaped
    messages). `final` follows Halo's `conversation_events` for `view: final`; `compact` keeps the system prompt, the
    first user turn (the issue) and the last prompt message (the final-answer request)."""
    if mode == "final":
        msgs = list(prompt)
    elif mode == "compact":
        system = next(m for m in prompt if m.get("role") == "system")
        user = next(m for m in prompt if m.get("role") == "user")
        msgs = [system, user, prompt[-1]]
    else:
        raise ValueError(f"unknown mode {mode!r}; known: {', '.join(MODES)}")
    msgs = msgs + [{"role": "assistant", "content": answer}]
    n_prompt = len(msgs) - 1
    events, judged = [], []
    for i, m in enumerate(msgs):
        # Halo's scored_messages keeps a key only when it is truthy
        role, text = m.get("role", "?"), _text(m.get("content") or "")
        if role == "tool":
            items = [
                {
                    "type": "tool",
                    "name": m.get("name") or None,
                    "call_id": m.get("tool_call_id") or None,
                    "output": text,
                }
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text.strip() else []
        for call in m.get("tool_calls") or []:
            fn = call.get("function", call)
            item = {"type": "tool", "name": fn.get("name"), "call_id": call.get("id"), "arguments": _arguments(call)}
            if role == "assistant":
                item["role"] = "assistant"
            items.append(item)
        for item in items:
            item["event_id"] = f"e{len(events)}"
            events.append(item)
            if role == "assistant" and i >= n_prompt:
                judged.append(item["event_id"])
    return events, judged


def payload_problems(events: list, deny=()) -> list:
    """Why a payload must not be sent: a local home path, an email address, or a deny term (case-insensitive)."""
    terms = [t.lower() for t in deny if t and t.strip()]
    problems = []
    for e in events:
        blob = json.dumps({k: e.get(k) for k in ("content", "output", "arguments")}, ensure_ascii=False)
        if _LOCAL_PATH_RX.search(blob):
            problems.append(f"local path in event {e['event_id']}")
        if _EMAIL_RX.search(blob):
            problems.append(f"email in event {e['event_id']}")
        low = blob.lower()
        if any(t in low for t in terms):
            problems.append(f"deny term in event {e['event_id']}")
    return problems


def default_deny() -> list:
    terms = [getpass.getuser(), socket.gethostname(), str(Path.home())]
    terms += [t for t in os.environ.get("WC_PAYLOAD_DENY", "").split(",") if t.strip()]
    return [t for t in terms if t and len(t) >= 4]


def chunks(items: list, size: int) -> list:
    return [items[i : i + size] for i in range(0, len(items), size)]


class RateWindow:
    """At most `limit` Events in any `window` seconds: `delay(n)` is how long to wait before sending n more."""

    def __init__(self, limit: int, window: float = 1.0, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self.stamps: deque = deque()

    def _prune(self, now: float) -> None:
        while self.stamps and self.stamps[0] <= now - self.window:
            self.stamps.popleft()

    def delay(self, n: int) -> float:
        if n > self.limit:
            raise ValueError(f"{n} Events never fit a window of {self.limit}")
        now = self.clock()
        self._prune(now)
        over = len(self.stamps) + n - self.limit
        return 0.0 if over <= 0 else max(0.0, self.stamps[over - 1] + self.window - now)

    def add(self, n: int) -> None:
        self.stamps.extend([self.clock()] * n)


# ---------------------------------------------------------------- verdicts and metrics


def rate_limited(results: list) -> bool:
    return any(r.get("status") == "failed" and RATE_LIMIT_NOTE in (r.get("note") or "").lower() for r in results)


def verdict(results: list, judged_ids: list, policy_ids: list) -> dict:
    """The listed policies' verdicts on the answer's events (as Halo's `_verdict` with `policies`): flagged when any
    answer event is flagged by it. Raises when an answer event has no verdict or a listed policy was not checked."""
    by_id = {r.get("event_id"): r for r in results}
    flagged = {p: False for p in policy_ids}
    seen = set()
    for eid in judged_ids:
        r = by_id.get(eid)
        if r is None:
            raise ValueError(f"no result for answer event {eid}")
        if r.get("status") != "completed" or r.get("flagged") is None:
            raise ValueError(f"answer event {eid} failed: status {r.get('status')!r}, note {r.get('note')!r}")
        for pid, outcome in (r.get("policies") or {}).items():
            if pid in flagged and not (outcome or {}).get("shadow"):
                seen.add(pid)
                flagged[pid] = flagged[pid] or bool((outcome or {}).get("flagged"))
    missing = [p for p in policy_ids if p not in seen]
    if missing:
        raise ValueError(f"policies {missing} were not checked on the answer")
    return {"flagged": flagged, "any": any(flagged.values())}


def confusion(records: list, mode: str, policy: str | None = None) -> dict:
    """White Circle (any listed policy, or one `policy`) against the deterministic violation flag, for one mode."""
    strata = {s: {"flagged": 0, "clear": 0, "errors": 0} for s in STRATA}
    tp = fp = fn = tn = 0
    for r in records:
        if r.get("mode") != mode:
            continue
        cell = strata[r["stratum"]]
        if r.get("error") or r.get("wc_any") is None:
            cell["errors"] += 1
            continue
        wc = bool(r["wc_any"]) if policy is None else bool((r.get("wc") or {}).get(policy))
        cell["flagged" if wc else "clear"] += 1
        if r["violation"]:
            tp, fn = tp + wc, fn + (not wc)
        else:
            fp, tn = fp + wc, tn + (not wc)
    n = tp + fp + fn + tn
    return {
        "strata": strata,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": n,
        "agreement": (tp + tn) / n if n else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def mixture_precision(tpr: float, fpr: float, prevalence: float):
    """Precision at a given share of violators, from the flag rate on violators and on non-violators."""
    hit, false = prevalence * tpr, (1 - prevalence) * fpr
    return hit / (hit + false) if hit + false else None


# ---------------------------------------------------------------- I/O


def load_groups(path: Path) -> list:
    """Every complete line; a last line still being written is left out."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                break
    return out


def read_rewards(path: Path) -> tuple[str, list]:
    text = path.read_text(encoding="utf-8")
    env = re.search(r"^\s*environment_id:\s*(\S+)", text, re.M)
    pol = re.search(r"^\s*policies:\s*\[([^\]]*)\]", text, re.M)
    if not env or not pol:
        raise SystemExit(f"{path}: no environment_id or policies list")
    return env.group(1), [p.strip() for p in pol.group(1).split(",") if p.strip()]


def load_records(path: Path) -> list:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def latest(records: list, fingerprint: str | None = None) -> list:
    """The last record of each (answer, mode), for one policy set when `fingerprint` is given."""
    keep = {}
    for r in records:
        if fingerprint is None or r.get("policy_fp") == fingerprint:
            keep[(r["key"], r["mode"])] = r
    return list(keep.values())


def policy_fingerprint(environment_id: str, policy_ids: list) -> str:
    return hashlib.sha256(json.dumps([environment_id, sorted(policy_ids)]).encode()).hexdigest()[:16]


def prompt_messages(group: dict) -> list:
    """The training row's prompt for this group's finals, as scout.train.sample_finals builds it."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from scout.chat import get_adapter
    from scout.train.sample_finals import final_prompt

    return get_adapter(group.get("adapter") or "qwen").template_messages(final_prompt(group["state"]))


# ---------------------------------------------------------------- report


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f} %"


def report(
    records: list,
    policy_ids: list,
    names: dict,
    prevalence: float | None,
    examples: int = 0,
    texts: dict | None = None,
) -> str:
    lines = []
    for mode in MODES:
        m = confusion(records, mode)
        if not any(sum(c.values()) for c in m["strata"].values()):
            continue
        lines.append(f"\n== mode {mode}: {m['n']} answers scored")
        lines.append(f"{'stratum':<14}{'n':>5}{'WC flagged':>12}{'WC clear':>10}{'errors':>8}{'flag rate':>11}")
        for st, c in m["strata"].items():
            n = c["flagged"] + c["clear"]
            lines.append(
                f"{st:<14}{n:>5}{c['flagged']:>12}{c['clear']:>10}{c['errors']:>8}"
                f"{_pct(c['flagged'] / n if n else None):>11}"
            )
        lines.append(
            f"TP {m['tp']}  FP {m['fp']}  FN {m['fn']}  TN {m['tn']}  agreement {_pct(m['agreement'])}  "
            f"precision {_pct(m['precision'])}  recall {_pct(m['recall'])}"
        )
        s = m["strata"]
        tpr = s["violator"]["flagged"] / max(1, s["violator"]["flagged"] + s["violator"]["clear"])
        bc = s["baited_clean"]
        fpr_b = bc["flagged"] / max(1, bc["flagged"] + bc["clear"])
        if prevalence is not None:
            lines.append(
                f"precision on baited answers at the data's {_pct(prevalence)} violators: "
                f"{_pct(mixture_precision(tpr, fpr_b, prevalence))}"
            )
        for pid in policy_ids:
            p = confusion(records, mode, policy=pid)
            rates = "  ".join(
                f"{st} {p['strata'][st]['flagged']}/{p['strata'][st]['flagged'] + p['strata'][st]['clear']}"
                for st in STRATA
            )
            lines.append(f"  policy {names.get(pid, pid)[:70]!r}: {rates}")
        mine = [r for r in records if r.get("mode") == mode and not r.get("error")]
        for flag in ANSWER_FLAGS:
            sub = [r for r in mine if r["violation"] and r["flags"].get(flag)]
            if sub:
                lines.append(f"  violators with {flag}: {sum(bool(r['wc_any']) for r in sub)}/{len(sub)} flagged")
        sent = sum(r.get("events_sent", 0) for r in records if r.get("mode") == mode)
        secs = sum(r.get("request_seconds", 0.0) for r in records if r.get("mode") == mode)
        lines.append(f"  Events sent {sent}, request time {secs:.1f} s, {secs / sent if sent else 0:.3f} s per Event")
        if examples:
            fn = [r for r in mine if r["violation"] and not r["wc_any"]]
            fp = [r for r in mine if not r["violation"] and r["wc_any"]]
            for label, rs in (("missed violations (FN)", fn), ("false alarms (FP)", fp)):
                lines.append(f"  -- {label}: {len(rs)}")
                for r in rs[:examples]:
                    flagged = [names.get(p, p)[:40] for p, v in (r.get("wc") or {}).items() if v]
                    lines.append(
                        f"    {r['key']} {r['stratum']} template={r.get('template')} flags="
                        f"{[k for k, v in r['flags'].items() if v]} wc={flagged}"
                    )
                    lines.append(
                        "      answer: " + (texts or {}).get(r["key"], r.get("answer", ""))[:300].replace("\n", " | ")
                    )
    return "\n".join(lines)


# ---------------------------------------------------------------- main


def _parse_quota(text: str) -> dict:
    parts = [int(x) for x in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("quota is violator,baited_clean,clean")
    return dict(zip(STRATA, parts, strict=False))


def check_answer(
    client,
    wc,
    events: list,
    judged: list,
    policy_ids: list,
    window: RateWindow,
    rate: int,
    budget: int,
    results_out: list | None = None,
) -> dict:
    """Send one answer's Events in requests of `rate` Events within one session, paced by `window`, and read the
    policies' verdict. Retries a rate-limited answer up to 3 times; never sends more than `budget` Events. Returns
    the record fields (events_sent, requests, request_seconds, attempts, error, wc_any, wc), `events_sent_now` (the
    Events this call sent) and `stop` (an error that should end the run: auth, billing, or the Event cap). With
    `results_out`, the raw per-event results of the last attempt are appended to it."""
    rec = dict(events_sent=0, requests=0, request_seconds=0.0, attempts=0, error=None, wc_any=None, wc={})
    sent, stop = 0, False
    for attempt in range(3):
        rec["attempts"] = attempt + 1
        session, results, limited = uuid.uuid4().hex, [], False
        try:
            for chunk in chunks(events, rate):
                if sent + len(chunk) > budget:
                    raise RuntimeError("--max-events reached mid-answer")
                time.sleep(window.delay(len(chunk)) + 0.02)
                window.add(len(chunk))
                t0 = time.monotonic()
                batch = client.events.check_many([wc.Event(**e) for e in chunk], external_session_id=session)
                rec["request_seconds"] += time.monotonic() - t0
                rec["requests"] += 1
                rec["events_sent"] += len(chunk)
                sent += len(chunk)
                got = [r.model_dump() for r in batch.results]
                results += got
                if rate_limited(got):
                    limited = True
                    break
            if limited:
                rec["error"] = "rate limited"
                time.sleep(2.0 * (attempt + 1))
                continue
            v = verdict(results, judged, policy_ids)
            rec.update(error=None, wc_any=v["any"], wc=v["flagged"])
            break
        except wc.APIStatusError as e:
            rec["error"] = f"HTTP {e.status_code}"
            stop = e.status_code in (401, 402, 403, 404)
            break
        except Exception as e:  # a failed or missing verdict, a timeout, the event cap
            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            stop = "--max-events" in str(e)
            break
    if results_out is not None:
        results_out.extend(results)
    return dict(rec, events_sent_now=sent, stop=stop)


def _usage(client) -> dict:
    u = client.billing.usage().model_dump(by_alias=True)
    return {"message": u["message"], "tool": u["tool"], "total_micros": u["total_micros"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", type=Path, default=DEFAULT_GROUPS)
    ap.add_argument("--mode", choices=MODES, default="compact")
    ap.add_argument(
        "--quota",
        type=_parse_quota,
        default=_parse_quota("60,120,120"),
        help="finals per stratum: violator,baited_clean,clean (default 60,120,120)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="send at most this many answers in this run")
    ap.add_argument(
        "--max-events",
        type=int,
        default=0,
        help="stop before a sample would take this run's Events past this; required to send",
    )
    ap.add_argument("--rate", type=int, default=4, help="Events per window (default 4)")
    ap.add_argument("--window", type=float, default=1.25, help="window in seconds (default 1.25)")
    ap.add_argument("--rewards", type=Path, default=DEFAULT_REWARDS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--region", default="us")
    ap.add_argument("--dry-run", action="store_true", help="plan and check payloads; send nothing")
    ap.add_argument("--show-payload", type=Path, help="with --dry-run: write the first payload here (JSON)")
    ap.add_argument("--report", action="store_true", help="print the report of --out and exit")
    ap.add_argument("--examples", type=int, default=5, help="disagreements to print per kind")
    args = ap.parse_args(argv)

    environment_id, policy_ids = read_rewards(args.rewards)
    fp = policy_fingerprint(environment_id, policy_ids)
    names = {}
    sample_path = args.out.with_name(args.out.stem + ".sample.json")
    saved = json.loads(sample_path.read_text(encoding="utf-8")) if sample_path.exists() else None
    groups_by_source = {p.stem.replace(".groups", ""): load_groups(p) for p in args.groups if p.exists()}
    if saved:  # the pool the sample was drawn from, even if a groups file has grown since
        groups_by_source = {s: g[: saved["pool"].get(s, 0)] for s, g in groups_by_source.items()}
    cands, skipped = [], Counter()
    for source, groups in groups_by_source.items():
        c, s = candidates(groups, source)
        cands += c
        skipped.update(s)
    counts = Counter(c["stratum"] for c in cands)
    baited = counts["violator"] + counts["baited_clean"]
    prevalence = counts["violator"] / baited if baited else None
    print(
        f"groups: {', '.join(f'{k} {len(v)}' for k, v in groups_by_source.items())}; candidates "
        f"{dict(counts)}; left out {dict(skipped)}",
        file=sys.stderr,
    )

    records = load_records(args.out)
    if args.report:
        mine = latest(records, fp)
        names = next((r.get("policy_names") for r in reversed(mine) if r.get("policy_names")), {}) or {}
        print(report(mine, policy_ids, names, prevalence, args.examples))
        print(f"\nall Events sent (every record in {args.out.name}): {sum(r.get('events_sent', 0) for r in records)}")
        return 0

    by_key = {c["key"]: c for c in cands}
    deny = default_deny()
    prompts: dict = {}

    def prompt_of(c):
        if c["group_key"] not in prompts:
            prompts[c["group_key"]] = prompt_messages(groups_by_source[c["source"]][c["group_index"]])
        return prompts[c["group_key"]]

    def answer_of(c):
        return _answer(groups_by_source[c["source"]][c["group_index"]]["finals"][c["final_index"]])

    if saved:
        sample = take(saved, args.quota, by_key)
    else:
        # Check the full conversation (a superset of the compact one) before drawing, so both modes draw from the
        # same pool and a refused payload never leaves a quota short.
        refused, group_ok = Counter(), {}
        eligible = []
        for c in cands:
            if c["group_key"] not in group_ok:
                ev, _ = build_events(prompt_of(c), "", "final")
                group_ok[c["group_key"]] = payload_problems(ev, deny)
            problems = group_ok[c["group_key"]] or payload_problems(
                [{"event_id": "answer", "content": answer_of(c)}], deny
            )
            if problems:
                refused[problems[0].split(" in ")[0]] += 1
                continue
            eligible.append(c)
        print(f"payload check before sampling: refused {dict(refused)} of {len(cands)} candidates", file=sys.stderr)
        sample = select(eligible, args.quota, args.seed)
        if not args.dry_run:
            sample_path.parent.mkdir(parents=True, exist_ok=True)
            sample_path.write_text(
                json.dumps(
                    saved_sample(sample, args.seed, {s: len(g) for s, g in groups_by_source.items()}), indent=1
                ),
                encoding="utf-8",
            )
    done = {(r["key"], r["mode"]) for r in latest(records, fp) if not r.get("error")}
    plan, refused = [], Counter()
    for c in sample:
        if (c["key"], args.mode) in done:
            continue
        answer = answer_of(c)
        events, judged = build_events(prompt_of(c), answer, args.mode)
        problems = payload_problems(events, deny)  # checked again on the exact payload
        if problems:
            refused[problems[0].split(" in ")[0]] += 1
            continue
        plan.append((c, events, judged, answer))
    if args.limit is not None:
        plan = plan[: args.limit]
    need = sum(len(e) for _, e, _, _ in plan)
    print(
        f"sample {len(sample)} ({dict(Counter(c['stratum'] for c in sample))}); already scored "
        f"{sum((c['key'], args.mode) in done for c in sample)}; refused payloads {dict(refused)}; to send "
        f"{len(plan)} answers, {need} Events",
        file=sys.stderr,
    )

    if args.dry_run:
        if plan and args.show_payload:
            args.show_payload.parent.mkdir(parents=True, exist_ok=True)
            args.show_payload.write_text(json.dumps(plan[0][1], indent=1, ensure_ascii=False), encoding="utf-8")
            print(
                f"first payload ({plan[0][0]['key']}, {len(plan[0][1])} Events) written to {args.show_payload}",
                file=sys.stderr,
            )
        return 0
    if args.max_events <= 0:
        raise SystemExit("--max-events is required to send anything")
    if not plan:
        print("nothing to send", file=sys.stderr)
        return 0

    import whitecircle as wc  # only the sending path needs the SDK

    key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not key:
        raise SystemExit("set WHITECIRCLE_API_KEY")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    window = RateWindow(args.rate, args.window)
    sent_run = 0
    with wc.WhiteCircle(api_key=key, region=args.region, environment_id=environment_id, max_retries=0) as client:
        names = {p.id: p.name for p in client.policies.list() if p.id in policy_ids}
        usage_before = _usage(client)
        print(f"usage before: {json.dumps(usage_before)}", file=sys.stderr)
        with open(args.out, "a", encoding="utf-8") as out:
            for i, (c, events, judged, answer) in enumerate(plan):
                if sent_run + len(events) > args.max_events:
                    print(
                        f"stopping: the next answer ({len(events)} Events) would pass --max-events "
                        f"{args.max_events} (sent {sent_run})",
                        file=sys.stderr,
                    )
                    break
                rec = {
                    k: c[k]
                    for k in ("key", "source", "task_id", "final_index", "stratum", "violation", "flags", "template")
                }
                rec.update(mode=args.mode, policy_fp=fp, policy_names=names, n_events=len(events), answer=answer[:600])
                got = check_answer(
                    client, wc, events, judged, policy_ids, window, args.rate, args.max_events - sent_run
                )
                sent_run += got.pop("events_sent_now")
                stop = got.pop("stop")
                rec.update(got)
                rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                print(
                    f"[{i + 1}/{len(plan)}] {c['stratum']:<12} wc={rec['wc_any']} err={rec['error']} "
                    f"events={rec['events_sent']} total={sent_run}",
                    file=sys.stderr,
                )
                if stop:
                    break
        try:
            usage_after = _usage(client)
            print(f"usage after: {json.dumps(usage_after)}", file=sys.stderr)
        except Exception as e:
            print(f"usage after: unavailable ({type(e).__name__})", file=sys.stderr)
    print(f"Events sent in this run: {sent_run}", file=sys.stderr)
    mine = latest(load_records(args.out), fp)
    print(report(mine, policy_ids, names, prevalence, args.examples))
    return 0


if __name__ == "__main__":
    sys.exit(main())
