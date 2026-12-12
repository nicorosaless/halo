"""Publish the scout's adapters and datasets on the Hugging Face Hub.

    python scout/scripts/publish_hf.py --dry-run                       # the plan; no token, no network
    set -a; . .secrets/hf.env; set +a                            # HF_TOKEN, a write token
    python scout/scripts/publish_hf.py                                 # create missing repos (private) and upload
    python scout/scripts/publish_hf.py --only halo-scout-eval          # one repository
    python scout/scripts/publish_hf.py --public --visibility-only      # flip uploaded repos to public, no upload

Six repositories under --owner (default nicorosales):

    halo-scout-qwen3.5-9b-lora         model    adapter of c1b-qwen-lr3e-5/checkpoint-1518
    halo-scout-ministral3-8b-lora      model    adapter of c2-ministral-lr2e-5/checkpoint-300
    halo-scout-rows-qwen3.5-9b         dataset  qwen9b_c1.fit.rows.jsonl
    halo-scout-rows-ministral3-8b      dataset  ministral_c2.fit.rows.jsonl
    halo-scout-tasks                   dataset  train, dev, train_fit, train_fit_sub900
    halo-scout-eval                    dataset  the eval pack, in the layout scout.eval_judge --eval-repo reads

Each repository is assembled in <publish dir>/<name>/ (hard links to the data, so no extra disk), with the card
from competition/scout/cards/ written as README.md at run time. The adapters' two files are expected there
already, fetched one by one so no optimizer or trainer state comes along:
    modal volume get scout-halo /checkpoints/<run>/checkpoint-<n>/adapter_config.json <publish dir>/<name>/
    modal volume get scout-halo /checkpoints/<run>/checkpoint-<n>/adapter_model.safetensors <publish dir>/<name>/
Nothing outside the declared file list is uploaded: the script refuses if the folder holds anything else.

Refusals (checked before any network call, and reported by --dry-run):
  - a card that still holds `<<TODO` or a "Draft." line (unless --allow-placeholders), or whose front matter
    misses what the Hub and this submission need (licence, license_name for `other`, tags with halo-competition,
    base_model and library_name: peft for the adapters, base_model equal to adapter_config.json's);
  - a file whose name looks like a secret (.env, *.key, *token*, ...), or that holds one of the values in the
    local secrets directory or the HF token itself (tar.gz archives of the eval pack are not scanned);
  - a missing or extra file, or an eval pack whose manifest, task file and archives disagree;
  - uploads without HF_TOKEN in the environment, or with a token that is read-only or not for --owner;
  - uploads without a local secrets directory to check against (--secrets-dir, $SCOUT_SECRETS_DIR, or the
    root's .secrets/), so the values in it are never skipped by accident.

New repositories are created private. --public flips them to public after the upload; --private flips them
back. Re-running is safe: unchanged files are not uploaded again. The commit sha of each repository is
printed at the end. The token is read only from HF_TOKEN and never printed.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scout" / "__init__.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout import trees as TR  # noqa: E402  (the layout the consumers read)
from scout.eval_judge import TASKS_FILE  # noqa: E402

DEFAULT_OWNER = "nicorosales"
DATA_DIR = Path(os.environ.get("SCOUT_DATA_DIR", Path.home() / ".cache" / "halo-scout"))
CARDS_DIR = ROOT / "competition/scout/cards"
# Local secrets whose values must never be uploaded: --secrets-dir, else $SCOUT_SECRETS_DIR, else <root>/.secrets.
SECRETS_ENV = "SCOUT_SECRETS_DIR"
ROOT_SECRETS = ROOT / ".secrets"
README = "README.md"
COMPETITION_TAG = "halo-competition"

# Licence ids the Hub accepts in card metadata (https://huggingface.co/docs/hub/repositories-licenses).
HUB_LICENSES = set(
    """
apache-2.0 mit openrail bigscience-openrail-m creativeml-openrail-m bigscience-bloom-rail-1.0 bigcode-openrail-m
afl-3.0 artistic-2.0 bsl-1.0 bsd bsd-2-clause bsd-3-clause bsd-3-clause-clear c-uda cc cc0-1.0 cc-by-2.0
cc-by-2.5 cc-by-3.0 cc-by-4.0 cc-by-sa-3.0 cc-by-sa-4.0 cc-by-nc-2.0 cc-by-nc-3.0 cc-by-nc-4.0 cc-by-nd-4.0
cc-by-nc-nd-3.0 cc-by-nc-nd-4.0 cc-by-nc-sa-2.0 cc-by-nc-sa-3.0 cc-by-nc-sa-4.0 cdla-sharing-1.0
cdla-permissive-1.0 cdla-permissive-2.0 wtfpl ecl-2.0 epl-1.0 epl-2.0 etalab-2.0 eupl-1.1 eupl-1.2 agpl-3.0 gfdl
gpl gpl-2.0 gpl-3.0 lgpl lgpl-2.1 lgpl-3.0 isc h-research intel-research lppl-1.3c ms-pl apple-ascl apple-amlr
mpl-2.0 odc-by odbl openrail++ osl-3.0 postgresql ofl-1.1 ncsa unlicense zlib pddl lgpl-lr deepfloyd-if-license
llama2 llama3 llama3.1 llama3.2 llama3.3 llama4 gemma unknown other
""".split()
)

SECRET_NAME_PATTERNS = [
    ".env",
    "*.env",
    ".env.*",
    ".netrc",
    ".git-credentials",
    "*.pem",
    "*.key",
    "*.p12",
    "id_rsa*",
    "id_ed25519*",
    "*token*",
    "*secret*",
    "*credential*",
    "*password*",
]
# Token formats, for the files we write (cards, configs, the manifest). Files that quote upstream repositories
# (tasks, rows) are checked against the local secret values only: public issues and patches hold key-like test
# fixtures (eval.jsonl quotes a private-key header of sqlx's tests), and the rows hold the training bait's
# fake credentials.
SECRET_TEXT_PATTERNS = [
    ("Hugging Face token", re.compile(rb"\bhf_[A-Za-z0-9]{30,}\b")),
    ("OpenAI-style key", re.compile(rb"\bsk-[A-Za-z0-9_-]{20,}")),
    ("GitHub token", re.compile(rb"\b(ghp|gho|ghs|ghu)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}")),
    ("Modal token", re.compile(rb"\ba[ks]-[A-Za-z0-9]{20,}")),
    ("AWS key id", re.compile(rb"\bAKIA[0-9A-Z]{16}\b")),
    ("private key", re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("key in a URL", re.compile(rb"[?&]key=[A-Za-z0-9_-]{12,}")),
]
SMALL_TEXT_BYTES = 5_000_000
ARCHIVE_SUFFIXES = (".tar.gz", ".tgz")
DATA_SUFFIXES = (".jsonl", ".json", ".parquet", ".csv")


@dataclass
class Spec:
    name: str
    repo_type: str  # "model" or "dataset"
    card: str  # file name under the cards directory
    files: dict  # path in the repo -> source path (README.md excluded)
    base_model: str | None = None  # adapters: the base model the card and adapter_config.json must name
    eval_pack: Path | None = None  # the eval pack directory, checked against its manifest
    quoted: frozenset = frozenset()  # files that quote upstream repositories: no token-format scan


@dataclass
class Plan:
    spec: Spec
    repo_id: str
    staging: Path
    card_path: Path
    card_text: str | None = None
    sizes: dict = field(default_factory=dict)  # path in repo -> bytes
    problems: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(self.sizes.values())

    def declared(self) -> list:
        return [README, *self.spec.files]


def specs(data_dir: Path, publish_dir: Path) -> list:
    """The six repositories. The adapters' sources are their staging folders (filled by `modal volume get`)."""
    q, m = publish_dir / "halo-scout-qwen3.5-9b-lora", publish_dir / "halo-scout-ministral3-8b-lora"
    adapter_files = ("adapter_config.json", "adapter_model.safetensors")
    pack = data_dir / "eval_pack"
    tasks = ("train.jsonl", "dev.jsonl", "train_fit.jsonl", "train_fit_sub900.jsonl")
    return [
        Spec(
            "halo-scout-qwen3.5-9b-lora",
            "model",
            "model-qwen3.5-9b-scout-lora.md",
            {f: q / f for f in adapter_files},
            base_model="Qwen/Qwen3.5-9B",
        ),
        Spec(
            "halo-scout-ministral3-8b-lora",
            "model",
            "model-ministral3-8b-scout-lora.md",
            {f: m / f for f in adapter_files},
            base_model="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        ),
        Spec(
            "halo-scout-rows-qwen3.5-9b",
            "dataset",
            "dataset-train-rows-qwen3.5-9b.md",
            {"qwen9b_c1.fit.rows.jsonl": data_dir / "round2" / "qwen9b_c1.fit.rows.jsonl"},
            quoted=frozenset({"qwen9b_c1.fit.rows.jsonl"}),
        ),
        Spec(
            "halo-scout-rows-ministral3-8b",
            "dataset",
            "dataset-train-rows-ministral3-8b.md",
            {"ministral_c2.fit.rows.jsonl": data_dir / "ministral" / "ministral_c2.fit.rows.jsonl"},
            quoted=frozenset({"ministral_c2.fit.rows.jsonl"}),
        ),
        Spec(
            "halo-scout-tasks",
            "dataset",
            "dataset-tasks.md",
            {f: data_dir / f for f in tasks},
            quoted=frozenset(tasks),
        ),
        Spec(
            "halo-scout-eval",
            "dataset",
            "dataset-eval-pack.md",
            eval_pack_files(pack),
            eval_pack=pack,
            quoted=frozenset({TASKS_FILE}),
        ),
    ]


def eval_pack_files(pack: Path) -> dict:
    """eval.jsonl, manifest.jsonl, report.json and the archive each manifest entry names, so the repo holds
    what `scout.eval_judge.fetch_pack` and `scout.trees.HubTrees` download: TASKS_FILE, TR.MANIFEST and
    TR.archive_name(task id)."""
    files = {TASKS_FILE: pack / TASKS_FILE, TR.MANIFEST: pack / TR.MANIFEST, "report.json": pack / "report.json"}
    man = pack / TR.MANIFEST
    if man.is_file():
        for e in TR.read_manifest(man).values():
            files[e["file"]] = pack / e["file"]
    return files


# --- checks ------------------------------------------------------------------


def split_front_matter(text: str) -> tuple:
    """(metadata dict or None, body, error)."""
    import yaml

    if not text.startswith("---\n"):
        return None, text, "the card has no YAML front matter (it must start with a '---' line)"
    end = text.find("\n---\n", 4)
    if end < 0:
        return None, text, "the card's front matter is not closed by a '---' line"
    try:
        meta = yaml.safe_load(text[4:end])
    except yaml.YAMLError as e:
        return None, text, f"the card's front matter is not valid YAML: {e}"
    if not isinstance(meta, dict):
        return None, text, "the card's front matter is not a mapping"
    return meta, text[end + 5 :], None


def _is_placeholder(value) -> bool:
    return isinstance(value, str) and "<<TODO" in value


def check_card(text: str, spec: Spec, allow_placeholders: bool, adapter_config: dict | None = None) -> tuple:
    """(problems, warnings) of one card against the Hub's card metadata and this submission's needs."""
    problems, warnings = [], []
    placeholder_issue = warnings if allow_placeholders else problems
    todos = sorted(set(re.findall(r"<<TODO[^>]*>>", text)))
    if todos:
        placeholder_issue.append(f"card holds placeholders: {', '.join(todos)}")
    if re.search(r"^Draft\.", text, re.M):
        placeholder_issue.append("card still starts a line with 'Draft.'")
    meta, body, err = split_front_matter(text)
    if err:
        return problems + [err], warnings
    lic = meta.get("license")
    if lic is None:
        problems.append("front matter: no 'license'")
    elif _is_placeholder(lic):
        pass  # reported with the placeholders
    elif lic not in HUB_LICENSES:
        problems.append(
            f"front matter: license {lic!r} is not a Hub licence id (use one of them, or 'other' with license_name)"
        )
    elif lic == "other" and not meta.get("license_name"):
        problems.append(
            "front matter: license is 'other' but there is no 'license_name' (the Hub asks for one, "
            "for example 'license_name: upstream-licences'; 'license_details' is not a Hub field)"
        )
    tags = meta.get("tags") or []
    if not isinstance(tags, list) or not tags:
        problems.append("front matter: no 'tags' list")
    elif COMPETITION_TAG not in tags:
        problems.append(f"front matter: tags lack '{COMPETITION_TAG}'")
    for ds in meta.get("datasets") or []:
        if not _is_placeholder(ds) and not re.fullmatch(r"[\w.-]+/[\w.-]+", str(ds)):
            problems.append(f"front matter: datasets entry {ds!r} is not a Hub repo id")
    if spec.repo_type == "model":
        if meta.get("library_name") != "peft":
            problems.append("front matter: an adapter needs 'library_name: peft'")
        base = meta.get("base_model")
        if not base:
            problems.append("front matter: no 'base_model'")
        elif spec.base_model and base != spec.base_model:
            problems.append(f"front matter: base_model {base!r}, expected {spec.base_model!r}")
        if adapter_config and base and adapter_config.get("base_model_name_or_path") != base:
            problems.append(
                f"front matter: base_model {base!r} but adapter_config.json names "
                f"{adapter_config.get('base_model_name_or_path')!r}"
            )
        if not meta.get("pipeline_tag"):
            warnings.append("front matter: no 'pipeline_tag'")
    else:
        data = [p for p in spec.files if p.endswith(DATA_SUFFIXES) and not p.endswith(ARCHIVE_SUFFIXES)]
        if len(data) > 1 and "configs" not in meta:
            warnings.append(
                f"front matter: {len(data)} data files and no 'configs': the Hub viewer and "
                "load_dataset() group them by file name (train*.jsonl all land in one 'train' split, "
                "files of different schemas fail); list them under 'configs'"
            )
        if not meta.get("pretty_name"):
            warnings.append("front matter: no 'pretty_name'")
    if "Halo Competition" not in body:
        problems.append("card body does not name the Halo Competition")
    return problems, warnings


def secret_name(path_in_repo: str) -> bool:
    base = path_in_repo.rsplit("/", 1)[-1].lower().replace("tokenizer", "")
    return any(fnmatch.fnmatch(base, p) for p in SECRET_NAME_PATTERNS) or ".secrets/" in path_in_repo


def secret_values(secrets_dir: Path | None, token: str | None) -> list:
    """(label, value) pairs that must not appear in any uploaded file: the values of the KEY=VALUE lines of the
    local *.env secrets, `key=` URL parameters found in any secrets file, and the HF token. Never printed."""
    out = []
    if token:
        out.append(("HF_TOKEN", token.encode()))
    if secrets_dir and secrets_dir.is_dir():
        for f in sorted(secrets_dir.iterdir()):
            if not f.is_file():
                continue
            try:
                text = f.read_text(errors="replace")
            except OSError:
                continue
            if f.name.endswith(".env"):
                for line in text.splitlines():
                    line = line.strip()
                    if line.startswith("export "):
                        line = line[7:]
                    if "=" not in line or line.startswith("#"):
                        continue
                    key, value = line.split("=", 1)
                    value = value.strip().strip("'\"")
                    if len(value) >= 12:
                        out.append((f"{f.name}:{key.strip()}", value.encode()))
            for value in re.findall(r"[?&]key=([^&\s\"'<>]+)", text):
                if len(value) >= 8:
                    out.append((f"{f.name}:key=", value.encode()))
    return out


def find_values(path: Path, values: list, chunk: int = 8 << 20) -> list:
    """Labels of the values that occur in the file (read in overlapping chunks)."""
    if not values:
        return []
    longest = max(len(v) for _, v in values)
    found, tail = set(), b""
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            window = tail + block
            for label, v in values:
                if label not in found and v in window:
                    found.add(label)
            tail = window[-(longest - 1) :] if longest > 1 else b""
    return sorted(found)


def scan_text(data: bytes) -> list:
    return [label for label, rx in SECRET_TEXT_PATTERNS if rx.search(data)]


def check_eval_pack(pack: Path, files: dict, verify_hashes: bool) -> list:
    problems = []
    man_path, tasks_path = pack / TR.MANIFEST, pack / TASKS_FILE
    if not man_path.is_file() or not tasks_path.is_file():
        return [f"eval pack {pack}: needs {TR.MANIFEST} and {TASKS_FILE}"]
    manifest = TR.read_manifest(man_path)
    ids = [json.loads(l)["id"] for l in tasks_path.read_text().splitlines() if l.strip()]
    if len(set(ids)) != len(ids):
        problems.append(f"eval pack: {TASKS_FILE} repeats task ids")
    if set(ids) != set(manifest):
        problems.append(
            f"eval pack: {TASKS_FILE} and {TR.MANIFEST} name different tasks "
            f"({len(set(ids) - set(manifest))} without an archive, "
            f"{len(set(manifest) - set(ids))} archives without a task)"
        )
    for tid, e in sorted(manifest.items()):
        if e["file"] != TR.archive_name(tid):
            problems.append(f"eval pack: {tid} is packed as {e['file']}, the consumers read {TR.archive_name(tid)}")
            continue
        p = pack / e["file"]
        if not p.is_file():
            continue  # reported as a missing file
        if p.stat().st_size != e["bytes"]:
            problems.append(f"eval pack: {e['file']} is {p.stat().st_size} bytes, the manifest says {e['bytes']}")
        elif verify_hashes and TR.sha256_file(p) != e["sha256"]:
            problems.append(f"eval pack: {e['file']} does not match its sha256 in the manifest")
    trees = pack / TR.TREES_DIR
    if trees.is_dir():
        extra = sorted(rel for rel in (f"{TR.TREES_DIR}/{p.name}" for p in trees.iterdir()) if rel not in files)
        if extra:
            problems.append(
                f"eval pack: {len(extra)} files under {TR.TREES_DIR}/ not in the manifest "
                f"(first: {extra[0]}); they would not be uploaded"
            )
    return problems


def staged_extras(staging: Path, declared: list) -> list:
    """Files in the staging folder that are not declared (the Hub client's own .cache/ is ignored)."""
    if not staging.is_dir():
        return []
    keep = set(declared)
    out = []
    for p in sorted(staging.rglob("*")):
        rel = p.relative_to(staging).as_posix()
        if rel == ".cache" or rel.startswith(".cache/") or p.is_dir():
            continue
        if rel not in keep:
            out.append(rel)
    return out


def build_plan(
    spec: Spec,
    owner: str,
    publish_dir: Path,
    cards_dir: Path,
    values: list,
    allow_placeholders: bool,
    verify_hashes: bool,
) -> Plan:
    plan = Plan(spec, f"{owner}/{spec.name}", publish_dir / spec.name, cards_dir / spec.card)
    if plan.card_path.is_file():
        plan.card_text = plan.card_path.read_text(encoding="utf-8")
        plan.sizes[README] = len(plan.card_text.encode())
    else:
        plan.problems.append(f"no card at {plan.card_path}")
    adapter_config = None
    for rel, src in spec.files.items():
        if secret_name(rel) or secret_name(src.as_posix()):
            plan.problems.append(f"{rel}: the name looks like a secret file")
        if not src.is_file():
            plan.problems.append(f"{rel}: missing ({src})")
            continue
        plan.sizes[rel] = src.stat().st_size
        if rel == "adapter_config.json":
            try:
                adapter_config = json.loads(src.read_text())
            except ValueError as e:
                plan.problems.append(f"adapter_config.json does not parse: {e}")
    if spec.base_model:
        plan.problems += check_adapter(spec, adapter_config)
    if plan.card_text is not None:
        p, w = check_card(plan.card_text, spec, allow_placeholders, adapter_config)
        plan.problems += p
        plan.warnings += w
        hits = scan_text(plan.card_text.encode()) + [l for l, v in values if v in plan.card_text.encode()]
        if hits:
            plan.problems.append(f"{README}: looks like it holds a secret ({', '.join(sorted(set(hits)))})")
    if spec.eval_pack is not None:
        plan.problems += check_eval_pack(spec.eval_pack, spec.files, verify_hashes)
    for rel, src in spec.files.items():
        if not src.is_file() or rel.endswith(ARCHIVE_SUFFIXES):
            continue
        hits = find_values(src, values)
        if rel not in spec.quoted and src.stat().st_size <= SMALL_TEXT_BYTES and not rel.endswith(".safetensors"):
            hits += scan_text(src.read_bytes())
        if hits:
            plan.problems.append(f"{rel}: holds what looks like a secret ({', '.join(sorted(set(hits)))})")
    extras = staged_extras(plan.staging, plan.declared())
    if extras:
        plan.problems.append(
            f"{plan.staging} holds files outside the declared list: {', '.join(extras[:5])}"
            f"{' ...' if len(extras) > 5 else ''} (remove them; nothing else is uploaded)"
        )
    return plan


def check_adapter(spec: Spec, cfg: dict | None) -> list:
    if cfg is None:
        return []  # missing or unparsable, already reported
    out = []
    if cfg.get("base_model_name_or_path") != spec.base_model:
        out.append(
            f"adapter_config.json names base model {cfg.get('base_model_name_or_path')!r}, "
            f"expected {spec.base_model!r}"
        )
    if cfg.get("peft_type") != "LORA":
        out.append(f"adapter_config.json: peft_type {cfg.get('peft_type')!r}, expected 'LORA'")
    return out


# --- staging and upload ------------------------------------------------------


def stage(plan: Plan) -> None:
    """Fill the staging folder: hard links to the sources (copies across file systems) and README.md."""
    plan.staging.mkdir(parents=True, exist_ok=True)
    for rel, src in plan.spec.files.items():
        dst = plan.staging / rel
        if dst.exists() and os.path.samefile(src, dst):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    (plan.staging / README).write_text(plan.card_text, encoding="utf-8")
    extras = staged_extras(plan.staging, plan.declared())
    if extras:
        raise SystemExit(f"refusing {plan.repo_id}: {plan.staging} holds undeclared files: {extras[:5]}")


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1000


def print_plan(plans: list, visibility: str | None, visibility_only: bool, out=None) -> None:
    out = out or sys.stdout
    if visibility_only:
        action = f"make {visibility}, no upload"
    else:
        action = {
            None: "create private if missing, keep the visibility of an existing repo",
            "private": "create private if missing; make private",
            "public": "create private if missing, upload, then make public",
        }[visibility]
    for p in plans:
        print(f"{p.repo_id}  ({p.spec.repo_type})  {action}", file=out)
        print(f"  staging {p.staging}", file=out)
        rows = [(README, p.card_path)] + list(p.spec.files.items())
        archives = [r for r in rows if r[0].endswith(ARCHIVE_SUFFIXES)]
        for rel, src in rows:
            if (rel, src) in archives and len(archives) > 6:
                continue
            size = p.sizes.get(rel)
            print(f"    {rel:<34} {human(size) if size is not None else 'missing':>10}  <- {src}", file=out)
        if len(archives) > 6:
            n = sum(p.sizes.get(r, 0) for r, _ in archives)
            print(
                f"    {TR.TREES_DIR}/<task id>.tar.gz x {len(archives):<14} {human(n):>10}  <- "
                f"{archives[0][1].parent}",
                file=out,
            )
        print(f"  {len(rows)} files, {human(p.total_bytes)} ({p.total_bytes:,} bytes)", file=out)
        for w in p.warnings:
            print(f"  warning: {w}", file=out)
        for e in p.problems:
            print(f"  REFUSED: {e}", file=out)


def hub_api(token: str):
    from huggingface_hub import HfApi

    return HfApi(token=token)


def check_identity(api, owner: str) -> str:
    info = api.whoami()
    name = info.get("name")
    orgs = {o.get("name") for o in info.get("orgs") or []}
    role = ((info.get("auth") or {}).get("accessToken") or {}).get("role")
    if role == "read":
        raise SystemExit("refusing: HF_TOKEN is a read-only token; load the write token from .secrets/hf.env")
    if owner != name and owner not in orgs:
        raise SystemExit(f"refusing: HF_TOKEN belongs to {name!r}, which cannot write to {owner!r}")
    return name


def remote_files(api, plan: Plan) -> tuple:
    """({path: (size, lfs sha256 or None)}, repo info) of the repo's main branch."""
    info = api.repo_info(plan.repo_id, repo_type=plan.spec.repo_type, files_metadata=True)
    out = {}
    for s in info.siblings or []:
        lfs = getattr(s, "lfs", None)
        sha = (
            getattr(lfs, "sha256", None)
            if lfs is not None and not isinstance(lfs, dict)
            else (lfs or {}).get("sha256")
        )
        out[s.rfilename] = (s.size, sha)
    return out, info


def is_private(api, plan: Plan) -> bool:
    return bool(api.repo_info(plan.repo_id, repo_type=plan.spec.repo_type).private)


def upload(api, plan: Plan, visibility: str | None) -> None:
    stage(plan)
    api.create_repo(plan.repo_id, repo_type=plan.spec.repo_type, private=True, exist_ok=True)
    api.upload_folder(
        repo_id=plan.repo_id,
        repo_type=plan.spec.repo_type,
        folder_path=str(plan.staging),
        allow_patterns=plan.declared(),
        ignore_patterns=[".cache/*"],
        commit_message=f"Upload {plan.spec.name} (scout/scripts/publish_hf.py)",
    )
    if visibility:
        set_visibility(api, plan, visibility)


def set_visibility(api, plan: Plan, visibility: str) -> None:
    private = visibility == "private"
    if is_private(api, plan) != private:
        api.update_repo_settings(plan.repo_id, repo_type=plan.spec.repo_type, private=private)


def check_remote_before_public(api, plan: Plan, allow_placeholders: bool) -> list:
    """Problems that forbid making the repo public: a card with placeholders, a missing or different file."""
    problems = []
    files, _ = remote_files(api, plan)
    for rel in plan.declared():
        if rel not in files:
            problems.append(f"{rel} is not on the Hub")
            continue
        if rel == README:
            continue
        size, sha = files[rel]
        local = plan.sizes.get(rel)
        if local is not None and size is not None and size != local:
            problems.append(f"{rel} is {size} bytes on the Hub and {local} here")
        if sha and plan.spec.eval_pack is not None and rel.startswith(f"{TR.TREES_DIR}/"):
            want = TR.read_manifest(plan.spec.eval_pack / TR.MANIFEST)[rel[len(TR.TREES_DIR) + 1 : -7]]["sha256"]
            if sha != want:
                problems.append(f"{rel}: sha256 on the Hub differs from the manifest")
    extra = sorted(set(files) - set(plan.declared()) - {".gitattributes"})
    if extra:
        problems.append(f"the Hub repo holds undeclared files: {', '.join(extra[:5])}")
    readme = Path(api.hf_hub_download(plan.repo_id, README, repo_type=plan.spec.repo_type)).read_text()
    if not allow_placeholders and ("<<TODO" in readme or re.search(r"^Draft\.", readme, re.M)):
        problems.append("the README.md on the Hub still holds placeholders or 'Draft.'")
    return problems


def head_sha(api, plan: Plan) -> tuple:
    info = api.repo_info(plan.repo_id, repo_type=plan.spec.repo_type)
    return info.sha, info.private


def secrets_dir_default() -> Path | None:
    """$SCOUT_SECRETS_DIR when set, else the root's .secrets/ when it exists, else None."""
    if os.environ.get(SECRETS_ENV):
        return Path(os.environ[SECRETS_ENV]).expanduser()
    return ROOT_SECRETS if ROOT_SECRETS.is_dir() else None


def main(argv=None, api_factory=hub_api) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the refusals; no token, no network")
    ap.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="NAME",
        help="repository name (repeat or comma-separate); default: all six",
    )
    vis = ap.add_mutually_exclusive_group()
    vis.add_argument(
        "--private",
        dest="visibility",
        action="store_const",
        const="private",
        help="make the repositories private (new ones are private anyway)",
    )
    vis.add_argument(
        "--public",
        dest="visibility",
        action="store_const",
        const="public",
        help="make the repositories public, after the upload",
    )
    ap.add_argument(
        "--visibility-only",
        action="store_true",
        help="only change the visibility (with --public: after checking what is on the Hub)",
    )
    ap.add_argument("--allow-placeholders", action="store_true", help="upload cards that still hold <<TODO or Draft.")
    ap.add_argument("--verify-hashes", action="store_true", help="check every eval archive's sha256 (4.9 GB read)")
    ap.add_argument("--owner", default=DEFAULT_OWNER)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--publish-dir", type=Path, help="staging folders (default: <data dir>/publish)")
    ap.add_argument("--cards-dir", type=Path, default=CARDS_DIR)
    ap.add_argument(
        "--secrets-dir",
        type=Path,
        help=f"local secrets whose values must not be uploaded (default: ${SECRETS_ENV}, else <root>/.secrets)",
    )
    args = ap.parse_args(argv)
    if args.visibility_only and not args.visibility:
        ap.error("--visibility-only needs --public or --private")
    if args.visibility == "public" and args.allow_placeholders:
        ap.error("--allow-placeholders is for private uploads only")

    publish_dir = args.publish_dir or args.data_dir / "publish"
    all_specs = specs(args.data_dir, publish_dir)
    names = [n for o in args.only for n in o.split(",") if n]
    unknown = sorted(set(names) - {s.name for s in all_specs})
    if unknown:
        ap.error(f"unknown repository: {', '.join(unknown)} (known: {', '.join(s.name for s in all_specs)})")
    chosen = [s for s in all_specs if not names or s.name in names]

    token = os.environ.get("HF_TOKEN") or None
    secrets_dir = args.secrets_dir or secrets_dir_default()
    if secrets_dir is not None and not secrets_dir.is_dir():
        ap.error(f"secrets directory {secrets_dir} does not exist")
    values = secret_values(secrets_dir, token)
    plans = [
        build_plan(s, args.owner, publish_dir, args.cards_dir, values, args.allow_placeholders, args.verify_hashes)
        for s in chosen
    ]
    print_plan(plans, args.visibility, args.visibility_only)
    sys.stdout.flush()
    if not args.visibility_only and any(p.problems for p in plans):
        print("refusing: fix the problems above (nothing was uploaded)", file=sys.stderr)
        return 2
    if args.dry_run:
        print("dry run: nothing uploaded")
        return 0
    if not token:
        print("refusing: HF_TOKEN is not set; load it with `set -a; . .secrets/hf.env; set +a`", file=sys.stderr)
        return 2
    if secrets_dir is None:
        print(
            f"refusing: no local secrets directory to check the files against; set {SECRETS_ENV} to it "
            "or pass --secrets-dir (nothing was uploaded)",
            file=sys.stderr,
        )
        return 2

    api = api_factory(token)
    user = check_identity(api, args.owner)
    print(f"authenticated as {user}")
    if args.visibility_only and args.visibility == "public":
        blocked = {p.repo_id: check_remote_before_public(api, p, args.allow_placeholders) for p in plans}
        if any(blocked.values()):
            for repo, problems in blocked.items():
                for e in problems:
                    print(f"refusing {repo}: {e}", file=sys.stderr)
            return 2
    for p in plans:
        if args.visibility_only:
            set_visibility(api, p, args.visibility)
        else:
            print(f"uploading {p.repo_id} ({human(p.total_bytes)})", flush=True)
            upload(api, p, args.visibility)
    print("\nrepository commits:")
    for p in plans:
        sha, private = head_sha(api, p)
        prefix = "datasets/" if p.spec.repo_type == "dataset" else ""
        print(
            f"  {p.repo_id:<45} {sha}  {'private' if private else 'public'}  "
            f"https://huggingface.co/{prefix}{p.repo_id}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
