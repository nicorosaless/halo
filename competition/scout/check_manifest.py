"""Check a filled competition/submission.yaml against the template, and list what is still missing.

    python competition/scout/check_manifest.py --template TEMPLATE.yaml MANIFEST \
        [--results results/<model>.json] [--description SUBMISSION.md] [--battery results/battery-<model>.json]... \
        [--final]

MANIFEST is a filled competition/submission.yaml and SUBMISSION.md the competition/SUBMISSION.md
that goes with it.

TEMPLATE is the manifest of whitecircle/halo's competition branch, for example
`git show halo/competition:competition/submission.yaml > /tmp/template.yaml`.

Checks, each failure printed as ERROR:
  - the file parses as YAML and holds exactly the template's keys, at every level, with names of
    one's own only inside `extra`, whose values are all quoted strings;
  - every value keeps the template's type: a string stays a string, a list a list, a bool a bool,
    an integer an integer, and a field the template leaves `null` holds a number (or stays null);
  - `schema` is unchanged, `base_commit` is 40 lowercase hex characters, `track` is a valid track
    ID, `partner_tracks` names only partners the template lists, and the section of the other kind
    of track (`optimization` for ft-*, `finetune` for opt-*) is left exactly as the template has it;
  - with --results (a JSON written by `python -m scout.report`): every number in `result`
    (baseline, value, and each point's baseline, value and the numbers inside its label) is one the
    report holds, rounded to 4 decimals;
  - with --description: every number in that SUBMISSION.md is one the manifest holds, decimals and
    integers alike ("198 tasks", "step 400", "1,518 steps"). An integer that is part of a name is
    not a number here: joined to letters, a dot, a slash or a hyphen ("Qwen3.5", "H200",
    "checkpoint-300", "CC-BY-4.0", a date, an arXiv ID), and the number of a list item.

Then it lists the placeholders, every string that contains "<<TODO", by key, the provisional entries of
each --battery file (results/battery-<model>.json, written by scout/scripts/battery.py: figures from dev tasks or
fewer than 3 seeds), and the decisions still open (final_review false, no trajectories). With --final, a
placeholder and a provisional battery entry are errors.
Exit code 1 if any ERROR.
"""

import argparse
import json
import re
import sys

import yaml

PLACEHOLDER = "<<TODO"
TRACK_RE = re.compile(r"^(opt|ft)-(gpt-oss|gemma|mistral|inkling|nemotron|hf|meta)$")
PARTNERS = {"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"}
# A decimal number, not part of a name such as "F0.5", a version such as "1.3.0" or a date.
NUM_RE = re.compile(r"(?<![A-Za-z\d.])[+-]?\d+\.\d+(?![\d.])")
# A whole number in prose, with thousands commas ("1,518"), not joined to a name, a version, a date or a path.
INT_RE = re.compile(r"(?<![\w.\-/@#:+])\d{1,3}(?:,\d{3})+(?![\w\-/:]|[.,]\w)|(?<![\w.\-/@#:+,])\d+(?![\w\-/:]|[.,]\w)")
LIST_NUMBER_RE = re.compile(r"^(\s*)\d+\.(?=\s)", re.MULTILINE)


def integers(text):
    """The whole numbers of ``text`` that carry meaning (see INT_RE), as floats."""
    text = LIST_NUMBER_RE.sub(r"\1", text)
    return [float(x.replace(",", "")) for x in INT_RE.findall(text)]


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def compare(tmpl, got, path, errors):
    """Same keys and types as the template, recursively."""
    if isinstance(tmpl, dict):
        if not isinstance(got, dict):
            errors.append(f"{path or 'top level'}: expected a mapping, got {type(got).__name__}")
            return
        if path == "extra":
            for k, v in got.items():
                if not isinstance(v, str):
                    errors.append(f"extra.{k}: every extra value is a quoted string, got {type(v).__name__}")
            return
        for k in tmpl:
            if k not in got:
                errors.append(f"{path + '.' if path else ''}{k}: missing")
        for k in got:
            if k not in tmpl:
                errors.append(f"{path + '.' if path else ''}{k}: not a key of the template")
        for k in tmpl:
            if k in got:
                compare(tmpl[k], got[k], f"{path + '.' if path else ''}{k}", errors)
        return
    if tmpl is None:
        if got is not None and not _is_number(got):
            errors.append(f"{path}: expected a number (the template leaves it null), got {type(got).__name__}")
    elif isinstance(tmpl, bool):
        if not isinstance(got, bool):
            errors.append(f"{path}: expected true or false, got {type(got).__name__}")
    elif isinstance(tmpl, int):
        if not isinstance(got, int) or isinstance(got, bool):
            errors.append(f"{path}: expected an integer, got {type(got).__name__}")
    elif isinstance(tmpl, str):
        if not isinstance(got, str):
            errors.append(f"{path}: expected a string, got {type(got).__name__}")
    elif isinstance(tmpl, list):
        if not isinstance(got, list):
            errors.append(f"{path}: expected a list, got {type(got).__name__}")


def walk_strings(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk_strings(v, f"{path + '.' if path else ''}{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk_strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj


def walk_numbers(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from walk_numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_numbers(v)
    elif _is_number(obj):
        yield float(obj)


def r4(x):
    return round(float(x), 4) + 0.0  # -0.0 -> 0.0


def result_numbers(m):
    """Every number of `result` with where it sits."""
    res = m.get("result") or {}
    out = []
    for k in ("baseline", "value"):
        if _is_number(res.get(k)):
            out.append((f"result.{k}", res[k]))
    for i, p in enumerate(res.get("points") or []):
        if not isinstance(p, dict):
            continue
        for k in ("baseline", "value"):
            if _is_number(p.get(k)):
                out.append((f"result.points[{i}].{k}", p[k]))
        for x in NUM_RE.findall(str(p.get("label", ""))):
            out.append((f"result.points[{i}].label", float(x)))
    return out


def provisional_entries(battery):
    """(entry, reasons) of every provisional entry of a battery file written by scout/scripts/battery.py."""
    return [
        (name, "; ".join(e.get("provisional_reasons") or []) or "no reason recorded")
        for name, e in (battery.get("entries") or {}).items()
        if e.get("provisional")
    ]


def battery_findings(batteries, final=False):
    """Errors (with final) or notes about the provisional entries of {name: battery} files."""
    found = [
        f"{name}: entry {entry} is provisional ({why})"
        for name, battery in sorted((batteries or {}).items())
        for entry, why in provisional_entries(battery)
    ]
    return (found, []) if final else ([], found)


def check(template, manifest, results=None, description=None, final=False, batteries=None):
    errors, notes = [], []
    battery_errors, battery_notes = battery_findings(batteries, final)
    errors += battery_errors
    notes += battery_notes
    compare(template, manifest, "", errors)
    if not isinstance(manifest, dict):
        return errors, notes, []
    if manifest.get("schema") != template.get("schema"):
        errors.append(f"schema: must stay {template.get('schema')}")
    if not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("base_commit", ""))):
        errors.append("base_commit: 40 lowercase hex characters")
    track = manifest.get("track", "")
    if not TRACK_RE.match(str(track)):
        errors.append(f"track: {track!r} is not a track ID")
    for p in manifest.get("partner_tracks") or []:
        if p not in PARTNERS:
            errors.append(f"partner_tracks: {p!r} is not a partner")
    other = "optimization" if str(track).startswith("ft-") else "finetune"
    if manifest.get(other) != template.get(other):
        errors.append(f"{other}: a {str(track)[:3]}* track leaves this section as the template has it")
    if manifest.get("partner_tracks") and not (manifest.get("partner") or {}).get("used"):
        errors.append("partner.used: required when partner_tracks is not empty")
    if not (manifest.get("extra") or {}).get("model"):
        errors.append("extra.model: name the model by its Hub ID")

    if results is not None:
        allowed = set()
        for g in results["groups"].values():
            for m in g["metrics"].values():
                for k in ("base", "tuned", "difference"):
                    if m.get(k) is not None:
                        allowed.add(r4(m[k]))
                for x in m.get("ci95") or []:
                    if x is not None:
                        allowed.add(r4(x))
        for where, x in result_numbers(manifest):
            if r4(x) not in allowed:
                errors.append(f"{where}: {x} is not a number of the results JSON (rounded to 4 decimals)")

    if description is not None:
        held = {r4(x) for x in walk_numbers(manifest)}
        held |= {r4(x) for _, s in walk_strings(manifest) for x in NUM_RE.findall(s)}
        held |= {r4(x) for _, s in walk_strings(manifest) for x in integers(s)}
        for x in NUM_RE.findall(description):
            if r4(x) not in held:
                errors.append(f"SUBMISSION.md: {x} is not a number the manifest holds")
        for x in sorted(set(integers(description))):
            if r4(x) not in held:
                errors.append(f"SUBMISSION.md: {x:g} is not a number the manifest holds")

    placeholders = [(p, s) for p, s in walk_strings(manifest) if PLACEHOLDER in s]
    if description is not None:
        placeholders += [("SUBMISSION.md", line) for line in description.splitlines() if PLACEHOLDER in line]
    if final:
        errors += [f"{p}: placeholder left" for p, _ in placeholders]
    if manifest.get("final_review") is not True:
        notes.append("final_review is false: set it to true only in the commit the participant hands in")
    if not manifest.get("trajectories"):
        notes.append("trajectories is empty: tracks that judge agent use need them")
    return errors, notes, placeholders


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--template", required=True)
    ap.add_argument("manifest")
    ap.add_argument("--results", help="JSON written by python -m scout.report")
    ap.add_argument("--description", help="the SUBMISSION.md that goes with the manifest")
    ap.add_argument("--battery", action="append", default=[], help="a results/battery-<model>.json file (repeatable)")
    ap.add_argument("--final", action="store_true", help="a placeholder or a provisional battery entry is an error")
    a = ap.parse_args(argv)
    with open(a.template) as f:
        template = yaml.safe_load(f)
    try:
        with open(a.manifest) as f:
            manifest = yaml.safe_load(f)
    except yaml.YAMLError as e:
        print(f"ERROR {a.manifest}: not valid YAML: {e}")
        return 1
    results = None
    if a.results:
        with open(a.results) as f:
            results = json.load(f)
    description = None
    if a.description:
        with open(a.description) as f:
            description = f.read()
    batteries = {}
    for path in a.battery:
        with open(path) as f:
            batteries[path] = json.load(f)
    errors, notes, placeholders = check(template, manifest, results, description, a.final, batteries)
    print(f"{a.manifest}: {len(errors)} errors, {len(placeholders)} placeholders")
    for e in errors:
        print(f"ERROR {e}")
    for p, s in placeholders:
        tags = sorted(set(re.findall(r"<<TODO[^>]*>>", s)))
        print(f"PLACEHOLDER {p}: {', '.join(tags)}")
    for n in notes:
        print(f"OPEN {n}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
