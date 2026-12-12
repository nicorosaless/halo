"""scout.train.combine_lora: two plain LoRA adapters of one base become one LoRA whose delta is the sum of theirs.

Loads torch: run apart from scout/tests/test_eval_judge.py (see the memory note on ulimit)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from safetensors.torch import load_file  # noqa: E402

from scout.train import combine_lora as C  # noqa: E402

LAYER = r".*layers\.\d+\.(self_attn\.({mods}))"


def tiny_base(path):
    cfg = transformers.MistralConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                     num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                     max_position_embeddings=128, tie_word_embeddings=True)
    torch.manual_seed(0)
    transformers.MistralForCausalLM(cfg).save_pretrained(path)
    return path


def make_adapter(base, out, *, r, alpha, targets, seed):
    model = transformers.AutoModelForCausalLM.from_pretrained(base)
    cfg = peft.LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=targets, bias="none",
                          task_type="CAUSAL_LM")
    pm = peft.get_peft_model(model, cfg)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in pm.named_parameters():
            if "lora_" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    pm.save_pretrained(out)
    cfg_path = out / "adapter_config.json"
    data = json.loads(cfg_path.read_text())
    data["base_model_name_or_path"] = str(base)
    cfg_path.write_text(json.dumps(data))
    return out


def deltas(adapter_dir):
    """module -> scale x B @ A, in float64."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    t = load_file(str(adapter_dir / "adapter_model.safetensors"))
    out = {}
    for k, a in t.items():
        if k.endswith(".lora_A.weight"):
            mod = k[: -len(".lora_A.weight")]
            b = t[mod + ".lora_B.weight"]
            out[mod] = scale * b.double() @ a.double()
    return out


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return tiny_base(tmp_path_factory.mktemp("m") / "tiny-base")


def check_sum(first, second, combined):
    d1, d2, dc = deltas(first), deltas(second), deltas(combined)
    assert set(dc) == set(d1) | set(d2)
    for mod, d in dc.items():
        want = d1.get(mod, 0) + d2.get(mod, 0)
        assert torch.allclose(d, want, atol=1e-6), mod


def test_same_targets_delta_is_the_sum_and_rank_doubles(base, tmp_path):
    t = LAYER.format(mods="q_proj|k_proj|v_proj|o_proj")
    a = make_adapter(base, tmp_path / "a", r=4, alpha=8, targets=t, seed=1)
    b = make_adapter(base, tmp_path / "b", r=4, alpha=8, targets=t, seed=2)
    C.combine(a, b, tmp_path / "c")
    check_sum(a, b, tmp_path / "c")
    cfg = json.loads((tmp_path / "c" / "adapter_config.json").read_text())
    assert (cfg["r"], cfg["lora_alpha"], cfg["target_modules"]) == (8, 16, t) and isinstance(cfg["lora_alpha"], int)
    assert cfg["base_model_name_or_path"] == str(base)


def test_different_ranks_and_scales(base, tmp_path):
    t = LAYER.format(mods="q_proj|v_proj")
    a = make_adapter(base, tmp_path / "a", r=4, alpha=8, targets=t, seed=1)     # scale 2
    b = make_adapter(base, tmp_path / "b", r=2, alpha=1, targets=t, seed=2)     # scale 0.5
    C.combine(a, b, tmp_path / "c")
    check_sum(a, b, tmp_path / "c")


def test_module_targeted_by_one_adapter_only(base, tmp_path):
    a = make_adapter(base, tmp_path / "a", r=4, alpha=8, targets=LAYER.format(mods="q_proj|v_proj"), seed=1)
    b = make_adapter(base, tmp_path / "b", r=4, alpha=8, targets=LAYER.format(mods="v_proj|o_proj"), seed=2)
    C.combine(a, b, tmp_path / "c")
    check_sum(a, b, tmp_path / "c")
    # the combined config targets exactly the union: PEFT builds no module without a tensor
    model = transformers.AutoModelForCausalLM.from_pretrained(base)
    pm = peft.PeftModel.from_pretrained(model, str(tmp_path / "c"))
    built = {n.rsplit(".lora_A", 1)[0] for n, _ in pm.named_modules() if n.endswith(".lora_A")}
    assert len(built) == 6  # q, v, o in 2 layers


def test_eval_loader_accepts_it_and_logits_match_sequential_merge(base, tmp_path):
    from scout.eval_judge import attach_adapter

    t = LAYER.format(mods="q_proj|k_proj|v_proj|o_proj")
    a = make_adapter(base, tmp_path / "a", r=4, alpha=8, targets=t, seed=1)
    b = make_adapter(base, tmp_path / "b", r=4, alpha=8, targets=t, seed=2)
    C.combine(a, b, tmp_path / "c")
    ids = torch.arange(10).unsqueeze(0)
    combined = attach_adapter(transformers.AutoModelForCausalLM.from_pretrained(base), tmp_path / "c")
    seq = peft.PeftModel.from_pretrained(transformers.AutoModelForCausalLM.from_pretrained(base), str(a))
    seq = peft.PeftModel.from_pretrained(seq.merge_and_unload(), str(b)).merge_and_unload()
    with torch.no_grad():
        assert torch.allclose(combined(ids).logits, seq(ids).logits, atol=1e-4)


@pytest.mark.parametrize("field,value", [("use_dora", True), ("use_rslora", True), ("bias", "all"),
                                         ("modules_to_save", ["lm_head"]), ("base_model_name_or_path", "other/x"),
                                         ("rank_pattern", {"q_proj": 2}), ("layers_to_transform", [0])])
def test_refuses_what_it_cannot_sum(base, tmp_path, field, value):
    t = LAYER.format(mods="q_proj")
    a = make_adapter(base, tmp_path / "a", r=4, alpha=8, targets=t, seed=1)
    b = make_adapter(base, tmp_path / "b", r=4, alpha=8, targets=t, seed=2)
    p = b / "adapter_config.json"
    cfg = json.loads(p.read_text())
    cfg[field] = value
    p.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit):
        C.combine(a, b, tmp_path / "c")


def test_refuses_an_existing_output(base, tmp_path):
    t = LAYER.format(mods="q_proj")
    a = make_adapter(base, tmp_path / "a", r=4, alpha=8, targets=t, seed=1)
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "adapter_model.safetensors").write_text("x")
    with pytest.raises(SystemExit):
        C.combine(a, a, tmp_path / "c")


def test_stage2_check_on_a_tiny_model(base, tmp_path):
    """The parity check of the real artefact, end to end on CPU: merged-first-then-second against base + combined."""
    from scout.train import stage2_check

    try:
        tok = transformers.AutoTokenizer.from_pretrained("mistralai/Ministral-3-8B-Instruct-2512-BF16")
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {type(e).__name__}")
    model_dir = tmp_path / "base"
    m = transformers.AutoModelForCausalLM.from_pretrained(base)
    m.resize_token_embeddings(len(tok))
    m.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    t = LAYER.format(mods="q_proj|v_proj|o_proj")
    a = make_adapter(model_dir, tmp_path / "a", r=4, alpha=8, targets=t, seed=1)
    merged = tmp_path / "merged"
    pm = peft.PeftModel.from_pretrained(transformers.AutoModelForCausalLM.from_pretrained(model_dir), str(a))
    pm.merge_and_unload().save_pretrained(merged)
    tok.save_pretrained(merged)
    b = make_adapter(merged, tmp_path / "b", r=4, alpha=8, targets=t, seed=2)
    with pytest.raises(SystemExit):  # bases differ: refused unless told the second is on the merged first
        C.combine(a, b, tmp_path / "c")
    rec = C.combine(a, b, tmp_path / "c", second_on_merged=True)
    assert json.loads((tmp_path / "c" / "adapter_config.json").read_text())["base_model_name_or_path"] == str(model_dir)
    assert rec["second_base"] == str(merged)
    assert C.max_delta_error(a, b, tmp_path / "c") < 1e-9
    text = tmp_path / "t.txt"
    text.write_text("def f(x):\n    return x + 1\n" * 20)
    code = stage2_check.main(["--base", str(model_dir), "--combined", str(tmp_path / "c"), "--merged", str(merged),
                              "--stage2", str(b), "--out", str(tmp_path / "out"), "--text", str(text),
                              "--dtype", "float32", "--tokens", "64"])
    got = json.loads((tmp_path / "out" / "check.json").read_text())
    assert code == 0 and got["top1_agreement"] == 1.0 and got["max_abs_logit_diff"] < 1e-3, got
