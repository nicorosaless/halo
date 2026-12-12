#!/usr/bin/env python
"""Check a running scout vLLM endpoint from our machine, without printing the API key.

Checks, each printed as OK/FAIL:
  1. GET /health answers 200 (vLLM leaves it unauthenticated).
  2. GET /v1/models without the key is refused (401), with the key lists the served names.
  3. POST /v1/completions on raw text answers, with latency and usage.
  4. The same request asking for logprobs is refused (the server runs with --max-logprobs 0).
  5. With --tokenizer, POST /tokenize on a rendered sample and compare the ids with transformers' tokenizer, the one
     Halo trains and the in-process eval runs with (a mismatch means rollouts and training see different tokens).

Usage:
    .venv/bin/python infra/modal/probe_endpoint.py https://<workspace>--scout-vllm-serve.modal.run \
        --model base --key-file .secrets/scout-vllm.env \
        [--tokenizer mistralai/Ministral-3-8B-Instruct-2512-BF16]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SAMPLE = (
    "You are a code scout. Read the issue and cite the files to change.\n"
    "Issue: `parse_config()` crashes with KeyError when the YAML file is empty.\n"
    "src/config/loader.py:10-42\n"
)


def read_key(path: Path) -> str:
    for line in path.read_text().splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and name.strip() == "VLLM_API_KEY":
            return value.strip().strip('"').strip("'")
    raise SystemExit(f"no VLLM_API_KEY in {path}")


def request(url: str, *, key: str | None, body: dict | None = None, timeout: float = 600) -> tuple[int, dict | str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if body is not None else "GET")
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode()
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw, status = exc.read().decode(errors="replace"), exc.code
    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


def report(ok: bool, label: str, detail: str = "") -> bool:
    print(f"[{'OK' if ok else 'FAIL'}] {label}{': ' + detail if detail else ''}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base_url")
    parser.add_argument("--model", default="base", help="served model name (base, scout)")
    parser.add_argument("--key-file", type=Path, required=True, help="dotenv file holding VLLM_API_KEY")
    parser.add_argument("--tokenizer", help="Hub id whose transformers tokenizer the ids are compared against")
    parser.add_argument(
        "--timeout", type=float, default=1500, help="seconds; the first call may wait for a cold start"
    )
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    key = read_key(args.key_file)
    results = []

    started = time.monotonic()
    status, _ = request(f"{base}/health", key=None, timeout=args.timeout)
    results.append(report(status == 200, "health", f"HTTP {status} after {time.monotonic() - started:.0f} s"))

    status, _ = request(f"{base}/v1/models", key=None)
    results.append(report(status == 401, "models without key is refused", f"HTTP {status}"))
    status, body = request(f"{base}/v1/models", key=key)
    names = [m.get("id") for m in body.get("data", [])] if isinstance(body, dict) else []
    results.append(report(status == 200 and args.model in names, "models with key", f"HTTP {status} {names}"))

    completion = {"model": args.model, "prompt": SAMPLE, "max_tokens": 16, "temperature": 0}
    started = time.monotonic()
    status, body = request(f"{base}/v1/completions", key=key, body=completion)
    elapsed = time.monotonic() - started
    text = body["choices"][0]["text"] if status == 200 and isinstance(body, dict) else body
    usage = body.get("usage") if isinstance(body, dict) else None
    results.append(report(status == 200, "raw completion", f"HTTP {status} {elapsed:.1f} s {usage} {text!r}"))

    status, body = request(f"{base}/v1/completions", key=key, body={**completion, "logprobs": 1})
    results.append(report(status == 400, "logprobs refused", f"HTTP {status}"))

    if args.tokenizer:
        from transformers import AutoTokenizer

        local = AutoTokenizer.from_pretrained(args.tokenizer, token=False)(SAMPLE, add_special_tokens=False)
        status, body = request(
            f"{base}/tokenize", key=key, body={"model": args.model, "prompt": SAMPLE, "add_special_tokens": False}
        )
        remote = body.get("tokens") if isinstance(body, dict) else None
        same = remote == local["input_ids"]
        detail = f"HTTP {status}, {len(local['input_ids'])} local ids" + ("" if same else f" vs {remote}")
        results.append(report(status == 200 and same, "server tokenizes like transformers", detail))

    print("all checks passed" if all(results) else "some checks failed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
