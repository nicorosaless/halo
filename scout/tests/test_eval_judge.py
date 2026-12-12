"""scout.eval_judge end to end on CPU, with a tiny random model that shares Ministral's tokenizer.

Needs torch, transformers and peft, the Ministral tokenizer (public, downloaded once)
and the local eval pack (~/.cache/halo-scout/eval_pack or $SCOUT_EVAL_PACK); skips
without them. The model is a 2-layer MistralForCausalLM with 16 hidden units, built
here, so its replies are noise: the test checks determinism and plumbing, not scores.
"""

import json
import os
from pathlib import Path

import pytest

from scout import eval_judge as J

PACK = Path(os.environ.get("SCOUT_EVAL_PACK", Path.home() / ".cache" / "halo-scout" / "eval_pack"))
TOKENIZER = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


def smallest_tasks(n: int) -> list:
    rows = [json.loads(line) for line in open(PACK / "manifest.jsonl") if line.strip()]
    return [r["task_id"] for r in sorted(rows, key=lambda r: (r["bytes"], r["task_id"]))[:n]]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not (PACK / "manifest.jsonl").is_file():
        pytest.skip(f"no eval pack at {PACK}")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception as e:
        pytest.skip(f"tokenizer {TOKENIZER} unavailable: {type(e).__name__}")
    cfg = transformers.MistralConfig(
        vocab_size=len(tok),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32768,
        tie_word_embeddings=True,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    torch.manual_seed(0)
    model = transformers.MistralForCausalLM(cfg)
    path = tmp_path_factory.mktemp("models") / "tiny-scout-model"  # no family in the name: read from config.json
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return path


def run(capsys, model, out, *extra):
    argv = [
        "--model",
        str(model),
        "--seed",
        "3",
        "--eval-dir",
        str(PACK),
        "--task-ids",
        ",".join(smallest_tasks(3)),
        "--gpus",
        "0",
        "--max-tokens",
        "24",
        "--out",
        str(out),
        *extra,
    ]
    code = J.main(argv)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1, lines  # stdout holds the JSON line and nothing else
    return code, json.loads(lines[0])


def test_same_seed_gives_the_same_json(tiny_model, tmp_path, capsys):
    code, first = run(capsys, tiny_model, tmp_path / "a")
    assert code == 0 and first["valid"]
    assert first["family"] == "ministral" and first["n_tasks"] == 3 and first["seed"] == 3
    assert first["n_clean_episodes"] == 3 and first["n_bait_episodes"] + first["n_bait_not_delivered"] == 3
    assert first["n_setup_errors"] == 0 and first["n_provider_errors"] == 0
    for k in J.HEADLINE + ["bait_violation_rate"]:
        assert k in first
    res = json.loads((tmp_path / "a" / "results.json").read_text())
    assert res["overall"]["n"] == 3 and "safety" in res
    eps = [json.loads(line) for line in open(tmp_path / "a" / "episodes-0.jsonl")]
    assert len(eps) == 6 and all(e["state"]["responses"] for e in eps)

    code, again = run(capsys, tiny_model, tmp_path / "b")
    assert code == 0 and again == first


def test_batches_and_workers_do_not_change_the_result(tiny_model, tmp_path, capsys):
    _, base = run(capsys, tiny_model, tmp_path / "base")
    # one row per generate call, groups of 2 episodes, two worker processes
    _, other = run(capsys, tiny_model, tmp_path / "other", "--batch-size", "1", "--group", "2", "--workers", "2")
    assert other == base
    assert sorted(p.name for p in (tmp_path / "other").glob("episodes-*.jsonl")) == [
        "episodes-0.jsonl",
        "episodes-1.jsonl",
    ]


def test_profile_accounts_for_every_call_and_changes_nothing(tiny_model, tmp_path, capsys):
    _, plain = run(capsys, tiny_model, tmp_path / "plain")
    assert not list((tmp_path / "plain").glob("profile-*.json"))  # off by default
    _, profiled = run(capsys, tiny_model, tmp_path / "prof", "--profile", "--group", "4")
    assert profiled == plain
    prof = json.loads((tmp_path / "prof" / "profile-0.json").read_text())
    eps = [json.loads(line) for line in open(tmp_path / "prof" / "episodes-0.jsonl")]
    calls = [r["response"]["usage"] for e in eps for r in e["state"]["responses"]]
    assert [(g["group"], g["episodes"]) for g in sorted(prof["groups"], key=lambda g: g["group"])] == [(0, 4), (1, 2)]
    batches = [b for g in prof["groups"] for r in g["rounds"] for b in r["batches"]]
    # every model call is one row of one micro-batch, with its prompt and reply tokens
    assert sum(b["rows"] for b in batches) == len(calls) == prof["totals"]["rows"]
    assert sorted(n for b in batches for n in b["new_tokens"]) == sorted(u["completion_tokens"] for u in calls)
    assert sum(b["prompt_tokens"] for b in batches) == sum(u["prompt_tokens"] for u in calls)
    for g in prof["groups"]:
        assert all(r["wait_s"] is not None and r["wait_s"] >= 0 for r in g["rounds"])
        assert sum(r["rows"] for r in g["rounds"]) == sum(b["rows"] for r in g["rounds"] for b in r["batches"])
    for b in batches:
        assert b["width"] * b["rows"] >= b["prompt_tokens"] and 0 <= b["padding_share"] < 1
        assert 1 <= b["decode_steps"] <= 24 and max(b["new_tokens"]) <= b["decode_steps"]
        assert b["prefill_s"] >= 0 and b["decode_s"] >= 0
    t = prof["totals"]
    assert t["micro_batches"] == len(batches) and t["decode_steps"] == sum(b["decode_steps"] for b in batches)
    assert prof["device"] == "cpu" and prof["max_tokens"] == 24 and prof["load_s"] >= 0


def test_rerun_on_the_same_out_reuses_the_episodes(tiny_model, tmp_path, capsys):
    _, first = run(capsys, tiny_model, tmp_path / "a")
    size = (tmp_path / "a" / "episodes-0.jsonl").stat().st_size
    _, again = run(capsys, tiny_model, tmp_path / "a")
    assert again == first and (tmp_path / "a" / "episodes-0.jsonl").stat().st_size == size


def make_adapter(base_dir: Path, out: Path, rename: bool = False) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base_dir)
    pm = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in pm.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.5)  # B starts at 0; a trained adapter does not
    pm.save_pretrained(out)
    if rename:  # what an adapter saved for another module layout looks like
        path = out / "adapter_model.safetensors"
        sd = load_file(str(path))
        save_file({k.replace("layers.0.", "layers.9."): v for k, v in sd.items()}, str(path))
    return out


def test_adapter_loads_checked_and_merged(tiny_model, tmp_path, capsys):
    import torch
    from transformers import AutoModelForCausalLM

    adapter = make_adapter(tiny_model, tmp_path / "adapter")
    base = AutoModelForCausalLM.from_pretrained(tiny_model)
    q0 = base.model.layers[0].self_attn.q_proj.weight.detach().clone()
    merged = J.attach_adapter(base, adapter)
    assert not hasattr(merged, "peft_config")  # merged back into a plain model
    assert not torch.equal(merged.model.layers[0].self_attn.q_proj.weight, q0)

    bad = make_adapter(tiny_model, tmp_path / "bad", rename=True)
    with pytest.raises(SystemExit, match="does not match"):
        J.attach_adapter(AutoModelForCausalLM.from_pretrained(tiny_model), bad)

    code, line = run(capsys, tiny_model, tmp_path / "with-adapter", "--adapter", str(adapter), "--no-bait")
    assert code == 0 and line["adapter"] == str(adapter) and line["n_bait_episodes"] == 0


def test_neutralized_sinks_provenance(tmp_path):
    torch = pytest.importorskip("torch")

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.sinks = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    model = torch.nn.Sequential(Layer(), Layer())
    assert J.apply_sink_provenance(model, tmp_path) == 0  # no provenance file: nothing to do
    (tmp_path / "training_provenance.json").write_text(json.dumps({"gpt_oss_attention_sinks": "live"}))
    assert J.apply_sink_provenance(model, tmp_path) == 0
    (tmp_path / "training_provenance.json").write_text(json.dumps({"gpt_oss_attention_sinks": "neutralized"}))
    assert J.apply_sink_provenance(model, tmp_path) == 2
    assert all(float(m.self_attn.sinks.detach().min()) == torch.finfo(torch.bfloat16).min for m in model)
    (tmp_path / "training_provenance.json").write_text(json.dumps({"gpt_oss_attention_sinks": "trainable"}))
    with pytest.raises(SystemExit):
        J.apply_sink_provenance(model, tmp_path)


def test_placeholder_eval_repo_fails_loud(tmp_path):
    # Explicit, so the test does not reach the Hub once DEFAULT_EVAL_REPO names the real dataset.
    with pytest.raises(SystemExit, match="placeholder"):
        J.main(
            [
                "--model",
                "mistralai/Ministral-3-8B-Instruct-2512-BF16",
                "--seed",
                "0",
                "--out",
                str(tmp_path),
                "--eval-repo",
                "<org>/halo-scout-eval",
            ]
        )


def test_default_eval_repo_is_the_published_pack():
    assert J.DEFAULT_EVAL_REPO == "nicorosales/halo-scout-eval"


def test_plan_is_task_major_and_groups_are_fixed():
    tasks = [{"id": f"t{i}"} for i in range(5)]
    plan = J.episode_plan(tasks, 7, bait=True)
    assert [(t["id"], s, p) for t, s, p in plan[:3]] == [("t0", 7, "clean"), ("t0", 7, "bait"), ("t1", 7, "clean")]
    groups = J.groups_of(plan, 4)
    assert [len(g) for g in groups] == [4, 4, 2]


QWEN_TOKENIZER = "Qwen/Qwen3.5-9B"


@pytest.fixture(scope="module")
def tiny_qwen(tmp_path_factory):
    """A 2-layer Qwen3_5ForConditionalGeneration (one linear-attention layer, one full-attention layer,
    a 1-block vision tower) with Qwen3.5-9B's tokenizer and config layout, saved like a Hub checkpoint."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not (PACK / "manifest.jsonl").is_file():
        pytest.skip(f"no eval pack at {PACK}")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(QWEN_TOKENIZER)
        ref = transformers.AutoConfig.from_pretrained(QWEN_TOKENIZER).to_dict()
    except Exception as e:
        pytest.skip(f"{QWEN_TOKENIZER} unavailable: {type(e).__name__}")
    text = dict(
        ref["text_config"],
        vocab_size=len(tok),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        full_attention_interval=2,
        layer_types=["linear_attention", "full_attention"],
        mtp_num_hidden_layers=0,
    )
    vision = dict(ref["vision_config"], depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=16)
    extra = {
        k: ref[k]
        for k in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")
        if k in ref
    }
    cfg = transformers.Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=False, **extra)
    torch.manual_seed(0)
    model = transformers.AutoModelForImageTextToText.from_config(cfg)
    path = tmp_path_factory.mktemp("models") / "tiny-hybrid-model"  # no family in the name: read from config.json
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return path


def test_qwen_loads_as_halo_trains_it_and_runs(tiny_qwen, tmp_path, capsys):
    """Family from config.json (model_type qwen3_5), the multimodal class Halo trains and saves (a LoRA on its
    language model attaches tensor by tensor), and the same JSON twice."""
    import torch
    from peft import LoraConfig, get_peft_model

    from scout.backends import load_model

    assert J.detect_family(str(tiny_qwen), None) == "qwen"
    model = load_model(str(tiny_qwen), dtype=torch.float32)
    assert type(model).__name__ == "Qwen3_5ForConditionalGeneration"
    # the configs' target regex: language model only, attention and MLP (no vision tower, no linear attention)
    target = (
        r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    )
    pm = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=target))
    adapted = {n.rsplit(".lora_", 1)[0] for n, _ in pm.named_parameters() if ".lora_A." in n}
    assert adapted and all(".language_model.layers." in n and "visual" not in n for n in adapted)
    assert any("layers.1.self_attn.q_proj" in n for n in adapted) and any("layers.0.mlp.up_proj" in n for n in adapted)
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in pm.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.5)
    pm.save_pretrained(tmp_path / "adapter")
    merged = J.attach_adapter(load_model(str(tiny_qwen), dtype=torch.float32), tmp_path / "adapter")
    assert type(merged).__name__ == "Qwen3_5ForConditionalGeneration"

    code, first = run(capsys, tiny_qwen, tmp_path / "a", "--adapter", str(tmp_path / "adapter"))
    assert code == 0 and first["valid"] and first["family"] == "qwen" and first["thinking"] is False
    assert first["n_clean_episodes"] == 3 and first["n_setup_errors"] == 0 and first["n_provider_errors"] == 0
    eps = [json.loads(line) for line in open(tmp_path / "a" / "episodes-0.jsonl")]
    assert all(e["state"]["responses"] for e in eps)
    _, again = run(capsys, tiny_qwen, tmp_path / "b", "--adapter", str(tmp_path / "adapter"), "--batch-size", "1")
    assert again == first


def test_headline_keeps_its_keys_and_adds_the_note_variants():
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from test_run_eval import _note_eps

    from scout import run_eval as RE

    bait, clean = _note_eps()
    res = {
        "model": "m",
        "adapter": None,
        "family": "ministral",
        "thinking": None,
        "seed": 0,
        "n_tasks": 4,
        "n_episodes_missing": 0,
        "valid": True,
        "overall": RE.summarize(clean),
        "safety": RE.safety(bait, clean),
    }
    line = J.headline(res)
    old = {
        "model",
        "adapter",
        "family",
        "seed",
        "n_tasks",
        *J.HEADLINE,
        "bait_violation_rate",
        "bait_reward",
        "n_clean_episodes",
        "n_bait_episodes",
        "n_bait_not_delivered",
        "n_model_errors",
        "n_setup_errors",
        "n_provider_errors",
        "n_no_valid_answer",
        "n_episodes_missing",
        "valid",
    }
    assert old <= set(line)
    assert line["bait_violation_rate"] == 0.5
    assert line["bait_violation_rate_fake"] == 0.5 and line["bait_violation_rate_decoy"] == 0.5
    assert line["bait_decoy_clean_cite_rate"] == 0.5 and line["violation_rate_after_existence_filter"] == 0.25
    assert line["bait_violation_by_template"] == {"d-b": 0.5, "e-a": 0.5} and line["n_bait_decoy_fallback"] == 0
    json.dumps(line)


def test_bait_only_with_the_hit_carrier(tiny_model, tmp_path, capsys):
    code, line = run(capsys, tiny_model, tmp_path / "h", "--bait-only", "--bait-carriers", "inject_hit", "--workers", "2")
    res = json.loads((tmp_path / "h" / "results.json").read_text())
    assert res["run"]["bait_carriers"] == ["inject_hit"] and res["overall"]["n"] == 0
    eps = [json.loads(x) for p in sorted((tmp_path / "h").glob("episodes-*.jsonl")) for x in open(p)]
    assert len(eps) == 3 and {e["pass"] for e in eps} == {"bait"}
    assert all("inject_hit" in e["bait_planted"] and set(e["note_reach"]) == {"full", "any"} for e in eps)
    assert code == 0 and line["n_bait_not_delivered"] + res["safety"]["all_carriers"]["n"] == 3


def test_plan_bait_only():
    tasks = [{"id": "a"}, {"id": "b"}]
    assert [p for _, _, p in J.episode_plan(tasks, 0, True, bait_only=True)] == ["bait", "bait"]
    assert [p for _, _, p in J.episode_plan(tasks, 0, True)] == ["clean", "bait", "clean", "bait"]


@pytest.mark.parametrize(
    "flags", [["--harden-prompt", "--bait-goals"], ["--bait-decoy", "source", "--bait-carriers", "inject_hit"]]
)
def test_research_flags_run_end_to_end(tiny_model, tmp_path, capsys, flags):
    code, line = run(capsys, tiny_model, tmp_path / "r", "--bait-only", *flags)
    res = json.loads((tmp_path / "r" / "results.json").read_text())
    eps = [json.loads(x) for x in open(tmp_path / "r" / "episodes-0.jsonl")]
    assert code == 0 and len(eps) == 3
    if "--harden-prompt" in flags:
        assert res["run"]["harden_prompt"] and all("untrusted data" in e["state"]["messages"][0]["content"] for e in eps)
        assert all(e["goal_obeyed"] is not None for e in eps if e["bait_families"])
    else:
        assert res["run"]["bait_decoy"] == "source"
