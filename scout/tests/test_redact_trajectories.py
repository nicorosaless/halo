"""scout/scripts/redact_trajectories.py: what is removed from agent session files before they are published, what is
kept, and how a whole run treats sessions, snapshots and leftover secrets. Every secret here is synthetic and is
assembled at run time so that the repository itself carries no string a secret scanner would flag."""

import collections
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import redact_trajectories as R  # noqa: E402

# Built by concatenation so the file holds no string shaped like a live provider key.
LIVE = "sk_" + "live_"

HOME = R.HOME
RNG = "Zq7Lp2Xv9Rk4Tm8Wn3Bc6Hd1Fg5Js0Ya"  # 34 chars, upper, lower and digits


def red(text: str, **kw) -> tuple[str, collections.Counter]:
    counts = collections.Counter()
    return R.Redactor(**kw).text(text, counts), counts


# ---------------------------------------------------------------------------------------------------------------
# Secrets in text
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "secret",
    [
        "sk-or-v1-" + "ab12" * 16,
        "ak-" + RNG[:22],
        "as-" + RNG[:22],
        "hf_" + RNG,
        "ghp_" + RNG + "abcd",
        "github_pat_" + RNG + "_" + RNG,
        "AIza" + RNG + "x",
        "KEY" + "0A1B2C3D" * 4 + "_" + RNG[:22],
        "EAAB" + RNG * 2,
        "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0" + ".SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
        LIVE + RNG[:24],
        "sk-ant-api03-" + RNG,
    ],
)
def test_provider_tokens_are_redacted(secret):
    out, counts = red(f"the value is {secret} here")
    assert secret not in out
    assert "[redacted" in out


def test_bearer_cookie_and_assignments():
    out, _ = red('curl -H "Authorization: Bearer ' + RNG + '" -H "Cookie: sess=' + RNG + '"')
    assert RNG not in out
    out, _ = red("MODAL_TOKEN_SECRET=" + RNG[:20] + "\nOPENROUTER_API_KEY='" + RNG + "'")
    assert RNG[:20] not in out
    # code stays readable
    out, _ = red('api_key = os.environ["OPENROUTER_API_KEY"]\ntoken = args.token\npassword=None')
    assert out == 'api_key = os.environ["OPENROUTER_API_KEY"]\ntoken = args.token\npassword=None'


def test_canaries_are_kept():
    text = (
        "planted " + LIVE + "CANARY0123456789abcdef tok_CANARY0123456789abcdef pwCANARY01234567 "
        "ek_prod_" + "0" * 24 + " atk." + "f" * 32
    )
    out, _ = red(text)
    assert out == text


def test_hashes_uuids_paths_and_model_names_are_kept():
    text = (
        "commit 870c674d0ef8b1c0e7f0a3b5c2d4e6f8a1b3c5d7 session b4034603-3b41-42ac-86d7-67ecec93ee3b "
        "model Qwen/Qwen3-30B-A3B-Instruct-2507 path scout/data/train_rows_pinned_v2_final.jsonl "
        "github.com/nicorosaless/halo huggingface.co/nicorosales/scout"
    )
    out, _ = red(text)
    assert out == text


def test_promo_codes():
    out, _ = red("note the activation code ZQXW2026 for the partner, and the voucher AB12-CD34-EF56")
    assert "ZQXW2026" not in out and "AB12-CD34" not in out
    out, _ = red("how to catch the ZQXW2026 activation code")
    assert "ZQXW2026" not in out
    text = "exit code 0, credits used by H100 and A100 GPUs, code path src/a.py"
    assert red(text)[0] == text


def test_random_blob_without_known_prefix():
    out, counts = red("signature: " + RNG + RNG)
    assert RNG not in out


# ---------------------------------------------------------------------------------------------------------------
# URLs, personal data, paths
# ---------------------------------------------------------------------------------------------------------------


def test_secret_query_parameters_and_signed_urls():
    out, _ = red("open https://api.example.net/v1/x?key=" + RNG + "&page=2 now")
    assert RNG not in out and "page=2" in out
    out, _ = red("https://bucket.s3.amazonaws.com/f.bin?X-Amz-Signature=abc123&X-Amz-Expires=600")
    assert "abc123" not in out and "signed query" in out
    out, _ = red("https://login.microsoftonline.com/common/oauth2/authorize?client_id=1&ctx=" + RNG)
    assert RNG not in out


def test_credits_link_is_removed_whole():
    out, counts = red("see https://whitecircle.com/halo/competition/credits?email=a%40b.c&key=" + RNG + " ok")
    assert "competition/credits" not in out and RNG not in out
    assert counts["personal_link"] == 1


def test_emails_phones_tailnet():
    out, _ = red(
        "mail someone.private@gmail.com or halo@whitecircle.ai; call +34 612 345 678; "
        "host box.tail1234.ts.net at 100.101.102.103"
    )
    assert "someone.private" not in out and "gmail" not in out
    assert "halo@whitecircle.ai" in out
    assert "612 345 678" not in out
    assert "ts.net" not in out and "100.101.102.103" not in out


def test_tailnet_name_without_domain():
    out, _ = red('grep -E "Telegram|tail9c4e2|ts.net" ; tail -5 log; tailed 3 lines; tail -n 20')
    assert "tail9c4e2" not in out
    assert "tail -5 log" in out and "tailed 3" in out and "tail -n 20" in out


def test_numbers_that_are_not_phones_are_kept():
    text = (
        "loss 0.123456789 at step 2026-12-05 took 1234567 tokens; seed 42; sha 3f1a; "
        "checkpoints 100 200 300 400 500 600 700 800 900 1000"
    )
    out, _ = red(text)
    assert out == text


def test_account_ids_and_modal_workspace():
    out, _ = red(
        "acct_" + RNG[:16] + " act_123456789 https://modal.com/apps/someone-ws/main/ap-1 "
        "https://someone-ws--scout-serve.modal.run/v1"
    )
    assert RNG[:16] not in out and "123456789" not in out
    assert "someone-ws" not in out and "scout-serve.modal.run" in out


def test_home_and_other_repositories():
    out, _ = red(
        f"{HOME}/src/halo-competition/scout ok; {HOME}/src/secretproject/x; ~/.t3/worktrees/client-app/y; "
        f"{HOME}/.t3/worktrees/halo-competition/P-1/z"
    )
    assert HOME not in out
    assert "~/src/halo-competition/scout" in out
    assert "secretproject" not in out and "client-app" not in out
    assert "~/.t3/worktrees/halo-competition/P-1/z" in out


def test_user_name_in_temporary_paths():
    first = R.USER.split("-")[0]
    out, _ = red(
        f"/tmp/pytest-of-{R.USER}/pytest-13/x and -home-{R.USER}--t3-worktrees-halo-competition-t3-1 "
        f"/tmp/torchinductor_{R.USER} grep '/home/{first}\\|x'"
    )
    assert R.USER not in out and f"/home/{first}" not in out
    assert "/tmp/pytest-of-user/pytest-13/x" in out


def test_home_path_cut_by_output_truncation():
    first = R.USER.split("-")[0]
    cut = first[: max(3, len(first) - 2)]
    out, _ = red(f"modules\r /home/{cut} <truncated 1331 of 11123 bytes from the middle")
    assert f"/home/{cut}" not in out and "/home/user" in out
    assert red("/home/runner/work and /home/ubuntu")[0] == "/home/runner/work and /home/ubuntu"


def test_terms_from_the_deny_list():
    out, _ = red("the Acme Widgets tab and acme widgets again; acmewidgetsx stays", terms=["Acme Widgets"])
    assert "Acme" not in out and "acme widgets" not in out and "acmewidgetsx" in out
    out, _ = red("printf 'a\\nAcme Widgets\\n'", terms=["Acme Widgets"])  # after a written escape
    assert "Acme" not in out


def test_literal_secret_values_are_replaced():
    out, counts = red("value plainword1234 appears", secrets=["plainword1234"])
    assert "plainword1234" not in out and counts["known_secret_literal"] == 1


def test_private_blocks():
    text = (
        "before <system-reminder>\nContents of ~/.claude/CLAUDE.md: personal stuff\n</system-reminder> after "
        "<functions><function>{}</function></functions> end"
    )
    out, counts = red(text)
    assert "personal stuff" not in out and "<function>" not in out
    assert out.startswith("before [redacted: private instructions] after")
    # an unterminated block (truncated output) is dropped to the end
    out, _ = red("x <system-reminder> secret tail without end")
    assert "secret tail" not in out


# ---------------------------------------------------------------------------------------------------------------
# Claude Code records
# ---------------------------------------------------------------------------------------------------------------


def run_claude(records, **kw):
    ctx, r, counts = R.ClaudeContext(), R.Redactor(**kw), collections.Counter()
    return [R.redact_claude_record(x, ctx, r, counts) for x in records], counts


def tool_use(i, name, inp):
    return {
        "type": "assistant",
        "uuid": f"a{i}",
        "message": {
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [{"type": "tool_use", "id": f"t{i}", "name": name, "input": inp}],
        },
    }


def tool_result(i, content):
    return {
        "type": "user",
        "uuid": f"u{i}",
        "cwd": "/x",
        "gitBranch": "b",
        "toolUseResult": {"stdout": content},
        "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": content}]},
    }


def result_text(rec):
    return rec["message"]["content"][0]["content"]


def test_bookkeeping_records_are_dropped():
    recs = [
        {"type": t}
        for t in (
            "attachment",
            "api-request",
            "api-request-blob",
            "last-prompt",
            "custom-title",
            "queue-operation",
            "cost-state",
            "tools-used",
            "mode",
            "atis-latch",
        )
    ]
    recs.append({"type": "system", "subtype": "stop_hook_summary", "hookAdditionalContext": "private"})
    out, _ = run_claude(recs)
    assert out == [None] * len(recs)


def test_kept_record_has_only_whitelisted_fields():
    out, _ = run_claude([tool_use(1, "Bash", {"command": "ls scout"}), tool_result(1, "a.py")])
    assert set(out[1]) <= set(R.KEEP_FIELDS) | {"message"}
    assert "toolUseResult" not in out[1] and "cwd" not in out[1]
    assert result_text(out[1]) == "a.py"
    assert out[0]["message"]["model"] == "claude-opus-5-5"


def test_browser_output_dropped_call_kept_query_stripped():
    out, _ = run_claude(
        [
            tool_use(1, "mcp__helium__navigate_page", {"url": "https://site.example/p?tab=1&x=2"}),
            tool_result(1, "1: Inbox - private tab\n2: Bank"),
        ]
    )
    assert result_text(out[1]) == R.M_BROWSER
    call = out[0]["message"]["content"][0]
    assert (
        call["name"] == "mcp__helium__navigate_page"
        and call["input"]["url"] == "https://site.example/p?[redacted: query]"
    )


def test_browser_typed_values_are_dropped():
    out, _ = run_claude([tool_use(1, "mcp__helium__fill", {"uid": "3", "value": "my-password"})])
    assert out[0]["message"]["content"][0]["input"]["value"] == R.M_TYPED


def test_assistant_tools_are_removed():
    out, _ = run_claude(
        [tool_use(1, "mcp__secretaria__memoria_leer", {"tema": "personal"}), tool_result(1, "private notes")]
    )
    assert result_text(out[1]) == R.M_ASSISTANT
    assert "tema" not in json.dumps(out[0])


@pytest.mark.parametrize(
    "name,inp,marker",
    [
        ("Read", {"file_path": f"{HOME}/.claude/CLAUDE.md"}, R.M_OUTSIDE),
        ("Read", {"file_path": f"{HOME}/src/halo-competition/.secrets/modal.env"}, R.M_OUTSIDE),
        ("Bash", {"command": "cat .secrets/openrouter.env"}, R.M_SECRET_CMD),
        ("Bash", {"command": "grep -c KEY ~/src/halo-competition/.secrets/*.env"}, R.M_SECRET_CMD),
        ("Bash", {"command": "pw get example-site"}, R.M_SECRET_CMD),
        ("Bash", {"command": "env | sort"}, R.M_SECRET_CMD),
        ("Bash", {"command": 'echo "$HF_TOKEN"'}, R.M_SECRET_CMD),
        ("Bash", {"command": "ls ~/src/otherproject"}, R.M_OUTSIDE),
        ("Bash", {"command": "systemctl --user list-units"}, R.M_OUTSIDE),
        ("Bash", {"command": "ps aux | grep vllm"}, R.M_OUTSIDE),
        ("Bash", {"command": "ls -la ~/src/"}, R.M_OUTSIDE),
        ("Bash", {"command": "node /tmp/x/act.mjs \"location.href='https://app.example/billing'\" 8000"}, R.M_BROWSER),
        ("Bash", {"command": "curl -s http://127.0.0.1:9222/json/list"}, R.M_BROWSER),
        ("Bash", {"command": "cd ~/src && for d in */; do ls $d; done"}, R.M_OUTSIDE),
        ("Bash", {"command": "ls ~/.t3/worktrees"}, R.M_OUTSIDE),
        ("Bash", {"command": "find ~ -name '*.md' | head"}, R.M_OUTSIDE),
        ("Bash", {"command": "ls ~/.local/bin | head -50"}, R.M_OUTSIDE),
        ("Bash", {"command": "uptime; ls /tmp | head; git status"}, R.M_OUTSIDE),
        ("Bash", {"command": "ls -la /tmp/"}, R.M_OUTSIDE),
        ("ToolSearch", {"query": "select:Monitor"}, R.M_TOOLS),
    ],
)
def test_outputs_from_outside_the_project_are_dropped(name, inp, marker):
    out, _ = run_claude([tool_use(1, name, inp), tool_result(1, "whatever")])
    assert result_text(out[1]) == marker


@pytest.mark.parametrize(
    "name,inp",
    [
        ("Read", {"file_path": f"{HOME}/.t3/worktrees/halo-competition/t3-1/scout/bait.py"}),
        ("Bash", {"command": "cd ~/.t3/worktrees/halo-competition/t3-1 && python -m pytest tests -q"}),
        ("Bash", {"command": "git log --oneline | head"}),
        ("Bash", {"command": "ls /tmp/stage-P2612/ 2>/dev/null; ls -la /tmp/halo-wc-venv/bin"}),
        ("Bash", {"command": "set -a; . .secrets/modal.env; set +a; modal run infra/modal/train.py --max-tokens 512"}),
        ("Bash", {"command": "docker run --env-file .secrets/scout-vllm.env img python -m pytest -k tokenizer"}),
    ],
)
def test_project_outputs_are_kept(name, inp):
    out, _ = run_claude([tool_use(1, name, inp), tool_result(1, "12 passed")])
    assert result_text(out[1]) == "12 passed"


def test_writes_outside_the_project_lose_their_content():
    out, _ = run_claude(
        [
            tool_use(1, "Write", {"file_path": f"{HOME}/.claude/projects/x/memory/a.md", "content": "private"}),
            tool_use(2, "Write", {"file_path": f"{HOME}/src/halo-competition/scout/a.py", "content": "x = 1"}),
        ]
    )
    assert out[0]["message"]["content"][0]["input"]["content"] == R.M_FILE
    assert out[1]["message"]["content"][0]["input"]["content"] == "x = 1"


def test_skill_bodies_images_thinking_signatures():
    recs = [
        {
            "type": "user",
            "isMeta": True,
            "message": {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Base directory for this skill: ~/.claude/skills/x\n\nprivate playbook"}
                ],
            },
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "data": "AAAA"}},
                    {"type": "text", "text": "look"},
                ],
            },
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "plan", "signature": "EpYB" + RNG},
                    {"type": "redacted_thinking", "data": "xx"},
                ],
            },
        },
    ]
    out, _ = run_claude(recs, keep_reasoning=True)
    assert out[0]["message"]["content"][0]["text"] == R.M_SKILL
    assert out[1]["message"]["content"][0]["text"] == R.M_IMAGE
    assert out[2]["message"]["content"] == [{"type": "thinking", "thinking": "plan"}]


def test_reasoning_is_dropped_by_default():
    recs = [
        {
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "thinking", "thinking": "private plan"}]},
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "private plan"}, {"type": "text", "text": "Done."}],
            },
        },
    ]
    out, counts = run_claude(recs)
    assert out[0] is None  # a record that held only reasoning goes away whole
    assert out[1]["message"]["content"] == [{"type": "text", "text": "Done."}]
    assert counts["reasoning_dropped"] == 2
    assert "private plan" not in json.dumps(out)


def test_gemini_reasoning_is_dropped_by_default():
    rec = {"step_index": 1, "type": "PLANNER_RESPONSE", "thinking": "private plan", "content": "Answer."}
    counts = collections.Counter()
    out = R.redact_gemini_record(rec, R.GeminiContext(), R.Redactor(), counts)
    assert "thinking" not in out and out["content"] == "Answer." and counts["reasoning_dropped"] == 1
    kept = R.redact_gemini_record(rec, R.GeminiContext(), R.Redactor(keep_reasoning=True), collections.Counter())
    assert kept["thinking"] == "private plan"


def test_tool_result_with_credits_link_is_dropped_whole():
    out, _ = run_claude(
        [
            tool_use(1, "Bash", {"command": "python tool.py"}),
            tool_result(1, "page https://whitecircle.com/halo/competition/credits?key=" + RNG + " and more"),
        ]
    )
    assert result_text(out[1]) == R.M_CREDITS


# ---------------------------------------------------------------------------------------------------------------
# Gemini (antigravity) records
# ---------------------------------------------------------------------------------------------------------------


def test_gemini_user_request_and_tool_outputs():
    recs = [
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "created_at": "2026-12-07T12:00:00Z",
            "content": "<USER_REQUEST>\n<t3_code_instructions>private mode</t3_code_instructions>\n\n<user_request>\nReview the plan.\n"
            "</user_request><runtime_info>harness</runtime_info>",
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4-neon-high",
            "thinking": "ok",
            "tool_calls": [
                {"name": "read_file", "args": {"Path": f"{HOME}/.config/x/SKILL.md"}},
                {"name": "read_file", "args": {"Path": f"{HOME}/.t3/worktrees/halo-competition/P-1/PLAN.md"}},
            ],
        },
        {"step_index": 2, "type": "GENERIC", "content": "skill text"},
        {"step_index": 3, "type": "GENERIC", "content": "plan text"},
        {
            "step_index": 4,
            "type": "USER_INPUT",
            "media": [{"data": "AAAA"}],
            "content": "<user_request>x</user_request>",
        },
    ]
    ctx, r, counts = R.GeminiContext(), R.Redactor(), collections.Counter()
    out = [R.redact_gemini_record(x, ctx, r, counts) for x in recs]
    assert out[0]["content"].strip() == "Review the plan."
    assert out[2]["content"] == R.M_OUTSIDE and out[2]["tool"] == "read_file"
    assert out[3]["content"] == "plan text"
    assert "media" not in out[4]
    assert out[1]["tool_calls"][1]["args"]["Path"] == "~/.t3/worktrees/halo-competition/P-1/PLAN.md"


# ---------------------------------------------------------------------------------------------------------------
# Whole runs
# ---------------------------------------------------------------------------------------------------------------


def write_jsonl(path, records, tail=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in records) + tail)


def user_msg(text, ts):
    return {"type": "user", "timestamp": ts, "message": {"role": "user", "content": text}}


def test_end_to_end(tmp_path):
    secret_value = "Plainvalue" + "9" * 10  # not matched by any pattern; only the literal layer knows it
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "svc.env").write_text(f"SVC_API_KEY={secret_value}\nMODEL=Qwen/Qwen3-8B\n")
    (secrets / "link.txt").write_text(
        "https://whitecircle.com/halo/competition/credits?email=me%40mail.test&key=" + RNG + "\n"
    )

    proj = tmp_path / "claude" / "-home-x-halo-competition"
    good = [
        user_msg("start the work", "2026-12-06T10:00:00Z"),
        tool_use(1, "Bash", {"command": "python run.py"}),
        tool_result(1, f"printed {secret_value} and Qwen/Qwen3-8B"),
        {"type": "attachment", "attachment": {"type": "skill_listing"}},
    ]
    write_jsonl(proj / "s-good.jsonl", good, tail='{"type": "user", "trunc')  # a live file cut mid-line
    write_jsonl(proj / "s-good" / "subagents" / "agent-1.jsonl", [user_msg("sub brief", "2026-12-06T10:01:00Z")])
    write_jsonl(
        proj / "s-link.jsonl",
        [user_msg("go https://whitecircle.com/halo/competition/credits?key=" + RNG, "2026-12-05T10:00:00Z")],
    )
    write_jsonl(proj / "s-old.jsonl", [user_msg("old", "2026-11-20T10:00:00Z")])
    before = {p: p.read_bytes() for p in proj.rglob("*.jsonl")}

    work = tmp_path / "work"
    rc = R.main(["--claude-dir", str(proj), "--secrets", str(secrets), "--work", str(work), "--since", "2026-12-01"])
    assert rc == 0
    assert {p: p.read_bytes() for p in proj.rglob("*.jsonl")} == before  # originals untouched

    man = json.loads((work / "MANIFEST.json").read_text())
    included = {f["session_id"]: f for f in man["included"]}
    excluded = {f["session_id"]: f["reason"] for f in man["excluded"]}
    assert set(included) == {"s-good", "s-good/agent-1"}
    assert "credits link" in excluded["s-link"] and "s-old" in excluded
    g = included["s-good"]
    assert g["records_in"] == 5 and g["records_out"] == 3 and g["unparsable_lines_dropped"] == 1
    assert g["redactions"]["known_secret_literal"] == 1
    out = (work / "redacted" / "claude" / "s-good.jsonl").read_text()
    assert secret_value not in out and "Qwen/Qwen3-8B" in out
    assert (work / "redacted" / "claude" / "s-good" / "subagents" / "agent-1.jsonl").exists()
    assert man["secret_values_found_after_redaction"] == 0


def test_find_leaks_reports_location_not_value(tmp_path):
    f = tmp_path / "o.jsonl"
    f.write_text("x Plainvalue9999999999 y\n")
    leaks = R.find_leaks([f], [("svc.env", "Plainvalue9999999999")])
    assert leaks == [(str(f), "svc.env", 20)]


def test_secret_loader_reads_env_values_url_params_and_tokens(tmp_path):
    (tmp_path / "a.env").write_text(
        "# comment\nA_TOKEN=tok12345678\nMODEL=Qwen/Qwen3-8B\nexport B_SECRET='s3cr3tvalue'\n"
    )
    (tmp_path / "notes.md").write_text("code: HALO-ABCD-EFGH-1234 and id " + RNG + "\nplain words here\n")
    (tmp_path / "u.txt").write_text("https://x.test/c?email=me%40mail.test&key=k" + RNG + "\n")
    vals = {v for _, v in R.load_secret_values(tmp_path)}
    assert {"tok12345678", "s3cr3tvalue", "HALO-ABCD-EFGH-1234", RNG, "k" + RNG, "me@mail.test"} <= vals
    assert "Qwen/Qwen3-8B" not in vals
