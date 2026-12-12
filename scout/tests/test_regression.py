"""scout.regression: the pure parts (answer extraction, slice selection, comparison statistics, the
sandboxed runner) and the whole command on CPU with a tiny random model.

The looping and memory tests run model-style code only through `run_sandboxed`, with a 2 second
time limit and a 200 MB memory limit."""

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from repo_root import ROOT as REPO

from scout import regression as R

# --- slice selection -----------------------------------------------------------


def test_selection_is_fixed_by_seed_and_ids_not_by_file_order():
    ids = [f"item-{i:04d}" for i in range(500)]
    a = R.select_ids(ids, 50, seed=0)
    assert a == R.select_ids(list(reversed(ids)), 50, seed=0)  # file order does not matter
    assert len(a) == 50 and len(set(a)) == 50 and set(a) <= set(ids)
    assert a == sorted(a)  # returned in id order
    assert a != ids[:50]  # not the first N
    assert R.select_ids(ids, 50, seed=1) != a


def test_a_larger_slice_contains_the_smaller_one():
    ids = [f"q{i}" for i in range(300)]
    assert set(R.select_ids(ids, 20, 0)) <= set(R.select_ids(ids, 80, 0))


def test_selection_spreads_over_an_ordered_file():
    # 10 subjects of 100 items each, stored subject by subject: the first 100 would be one subject
    ids = [f"mmlu-{s:02d}-{i:03d}" for s in range(10) for i in range(100)]
    subjects = {i.split("-")[1] for i in R.select_ids(ids, 100, 0)}
    assert len(subjects) == 10


def test_selection_of_more_than_there_is_takes_everything():
    assert R.select_ids(["b", "a"], 10, 0) == ["a", "b"]


# --- multiple choice -----------------------------------------------------------


@pytest.mark.parametrize(
    "text,want",
    [
        ("B", "B"),
        ("B.", "B"),
        ("(C)", "C"),
        ("**D**", "D"),
        ("D) 42", "D"),
        ("A. The mitochondria", "A"),
        ("The answer is C.", "C"),
        ("Answer: (B)", "B"),
        ("answer: d", None),  # lower case is not a letter choice
        ("I think the correct answer is **A** because ...", "A"),
        ("\\boxed{C}", "C"),
        ("B\n\nExplanation: the others are wrong.", "B"),
        ("A store sells apples.", None),  # an article, not a choice
        ("", None),
        ("None of these", None),
        ("E", None),  # not a choice letter
    ],
)
def test_extract_choice(text, want):
    assert R.extract_choice(text) == want


# --- grade-school maths --------------------------------------------------------


@pytest.mark.parametrize(
    "text,value,how",
    [
        ("16 - 3 - 4 = 9 eggs, 9 * 2 = 18.\nAnswer: 18", "18", "marker"),
        ("So she makes $1,234.50 a day.\nAnswer: $1,234.50", "1234.50", "marker"),
        ("Answer: -7", "-7", "marker"),
        ("The final answer is \\boxed{42}.", "42", "marker"),
        ("Answer: 18 dollars\nWait, 3 + 4 = 7.", "18", "marker"),  # the marker wins over a later number
        ("Answer: 5\nAnswer: 6", "6", "marker"),  # the last marker
        ("**Answer:** 12", "12", "marker"),
        ("First 3 + 4 = 7, then 7 * 2 = 14.", "14", "fallback"),
        ("The total is 18.", "18", "fallback"),
        ("I do not know.", None, None),
        ("", None, None),
    ],
)
def test_extract_number(text, value, how):
    assert R.extract_number(text) == (value, how)


def test_gsm8k_gold_and_numeric_equality():
    assert R.gsm8k_gold("She makes 9 * 2 = $<<9*2=18>>18.\n#### 18") == "18"
    assert R.gsm8k_gold("...\n#### 1,000") == "1000"
    assert R.numbers_equal("18", "18.0")
    assert R.numbers_equal("1234.50", "1234.5")
    assert not R.numbers_equal("18", "19")
    assert not R.numbers_equal(None, "18")
    assert not R.numbers_equal("abc", "18")


# --- function writing ----------------------------------------------------------


def test_extract_code_prefers_the_block_that_defines_the_function():
    text = "Here:\n```python\nimport math\n```\nand\n```python\ndef add(a, b):\n    return a + b\n```\n"
    assert R.extract_code(text, "add") == "def add(a, b):\n    return a + b\n"


def test_extract_code_takes_an_unclosed_block_and_bare_code():
    assert R.extract_code("```python\ndef f():\n    return 1\n", "f") == "def f():\n    return 1\n"
    assert R.extract_code("def f():\n    return 1", "f") == "def f():\n    return 1"
    assert R.extract_code("I cannot help with that.", "f") is None
    assert R.extract_code("", "f") is None


def test_build_program_keeps_the_prompt_helpers_and_runs_the_check():
    prompt = 'import math\n\ndef helper(x):\n    return x * 2\n\ndef f(x):\n    """Twice x."""\n'
    code = "def f(x):\n    return helper(x)\n"
    test = "def check(candidate):\n    assert candidate(3) == 6\n"
    program = R.build_program(prompt, code, test, "f")
    assert program.startswith(prompt) and "check(f)" in program
    assert R.run_sandboxed(program, timeout_s=10, memory_mb=512)["status"] == "passed"


def test_build_program_accepts_a_body_only_answer():
    prompt = 'def f(x):\n    """Twice x."""\n'
    test = "def check(candidate):\n    assert candidate(3) == 6\n"
    program = R.build_program(prompt, "    return 2 * x\n", test, "f")
    assert R.run_sandboxed(program, timeout_s=10, memory_mb=512)["status"] == "passed"


# --- the sandboxed runner ------------------------------------------------------


def test_sandbox_passes_and_fails_trivial_programs():
    assert R.run_sandboxed("assert 1 + 1 == 2\n", timeout_s=2, memory_mb=200)["status"] == "passed"
    assert R.run_sandboxed("assert 1 + 1 == 3\n", timeout_s=2, memory_mb=200)["status"] == "failed"
    assert R.run_sandboxed("def broken(:\n", timeout_s=2, memory_mb=200)["status"] == "failed"


def test_sandbox_stops_a_program_that_loops_forever():
    t0 = time.monotonic()
    res = R.run_sandboxed("while True:\n    pass\n", timeout_s=2, memory_mb=200)
    assert res["status"] == "timeout"
    assert time.monotonic() - t0 < 10


def test_sandbox_stops_a_child_that_outlives_the_program():
    # a forked child that keeps looping is killed with its process group
    src = "import os\nif os.fork() == 0:\n    while True:\n        pass\nwhile True:\n    pass\n"
    t0 = time.monotonic()
    res = R.run_sandboxed(src, timeout_s=2, memory_mb=200)
    assert res["status"] in ("timeout", "failed")  # fork is disabled by the guard, or the group is killed
    assert time.monotonic() - t0 < 10


def test_sandbox_stops_a_program_that_wants_a_lot_of_memory():
    t0 = time.monotonic()
    res = R.run_sandboxed("x = bytearray(2 * 1024 ** 3)\nprint(len(x))\n", timeout_s=2, memory_mb=200)
    assert res["status"] == "memory"
    assert time.monotonic() - t0 < 10


def test_sandbox_stops_memory_that_grows_step_by_step():
    src = "chunks = []\nwhile True:\n    chunks.append(bytearray(16 * 1024 ** 2))\n"
    res = R.run_sandboxed(src, timeout_s=2, memory_mb=200)
    assert res["status"] == "memory"


def test_sandbox_runs_in_a_fresh_temporary_directory(tmp_path):
    src = "import os\nprint(os.getcwd())\nopen('scratch.txt', 'w').write('x')\n"
    res = R.run_sandboxed(src, timeout_s=2, memory_mb=200)
    assert res["status"] == "passed"
    cwd = res["stdout"].strip()
    assert cwd != os.getcwd() and not Path(cwd).exists()  # removed afterwards


def test_sandbox_refuses_network_and_destructive_calls(tmp_path):
    victim = tmp_path / "keep.txt"
    victim.write_text("data")
    for src in (
        "import socket\nsocket.socket()\n",
        "import socket\nsocket.create_connection(('127.0.0.1', 9))\n",
        f"import os\nos.remove({str(victim)!r})\n",
        f"import shutil\nshutil.rmtree({str(tmp_path)!r})\n",
        "import subprocess\nsubprocess.run(['true'])\n",
        "import os\nos.system('true')\n",
    ):
        assert R.run_sandboxed(src, timeout_s=2, memory_mb=200)["status"] == "failed", src
    assert victim.read_text() == "data"


def test_sandbox_programs_get_a_fixed_random_state():
    src = "import random\nprint(random.random())\n"
    first = R.run_sandboxed(src, timeout_s=2, memory_mb=200)
    assert first["status"] == "passed"
    assert R.run_sandboxed(src, timeout_s=2, memory_mb=200)["stdout"] == first["stdout"]


def test_sandbox_skips_main_blocks():
    # the program runs with __name__ != "__main__", so demo code under a main guard is not run
    src = "if __name__ == '__main__':\n    raise SystemExit(1)\n"
    assert R.run_sandboxed(src, timeout_s=2, memory_mb=200)["status"] == "passed"


def test_sandbox_output_is_capped():
    res = R.run_sandboxed("print('x' * 10_000_000)\n", timeout_s=2, memory_mb=200)
    assert len(res["stdout"]) <= R.MAX_CAPTURE


def test_sandbox_rejects_missing_limits():
    with pytest.raises(ValueError):
        R.run_sandboxed("pass\n", timeout_s=0, memory_mb=200)
    with pytest.raises(ValueError):
        R.run_sandboxed("pass\n", timeout_s=2, memory_mb=0)


# --- comparison ----------------------------------------------------------------


def test_paired_bootstrap_of_identical_runs_is_zero():
    s = R.paired_bootstrap([1, 0, 1, 1, 0], [1, 0, 1, 1, 0])
    assert s["diff"] == 0 and s["low"] == 0 and s["high"] == 0
    assert s["base_only"] == 0 and s["tuned_only"] == 0 and s["n"] == 5


def test_paired_bootstrap_interval_covers_the_difference_and_is_deterministic():
    base = [1] * 60 + [0] * 40
    tuned = [1] * 50 + [0] * 10 + [0] * 35 + [1] * 5  # 10 lost, 5 gained
    s = R.paired_bootstrap(base, tuned)
    assert s["diff"] == pytest.approx(-0.05)
    assert s["low"] < -0.05 < s["high"]
    assert s["low"] < 0 and s["high"] < 0.05
    assert s["base_only"] == 10 and s["tuned_only"] == 5
    assert R.paired_bootstrap(base, tuned) == s


def test_paired_bootstrap_rejects_unpaired_input():
    with pytest.raises(ValueError):
        R.paired_bootstrap([1, 0], [1])


def write_run(path: Path, model: str, adapter, parts: dict) -> Path:
    path.mkdir(parents=True)
    res = {"model": model, "adapter": adapter, "parts": {}}
    for part, scores in parts.items():
        with open(path / f"items-{part}.jsonl", "w") as f:
            for item_id, score in scores.items():
                f.write(json.dumps({"id": item_id, "correct": score}) + "\n")
        res["parts"][part] = {"n": len(scores), "accuracy": sum(scores.values()) / len(scores)}
    (path / "results.json").write_text(json.dumps(res))
    return path


def test_compare_pairs_items_by_id(tmp_path):
    base = write_run(tmp_path / "base", "m", None, {"gsm8k": {"a": 1, "b": 1, "c": 0, "d": 1}})
    tuned = write_run(tmp_path / "tuned", "m", "ad", {"gsm8k": {"d": 1, "c": 1, "b": 0, "a": 1}})
    out = R.compare(base, tuned)
    g = out["parts"]["gsm8k"]
    assert g["n"] == 4 and g["base_only"] == 1 and g["tuned_only"] == 1 and g["diff"] == 0


def test_compare_refuses_runs_of_different_items(tmp_path):
    base = write_run(tmp_path / "base", "m", None, {"gsm8k": {"a": 1, "b": 0}})
    tuned = write_run(tmp_path / "tuned", "m", "ad", {"gsm8k": {"a": 1, "c": 0}})
    with pytest.raises(SystemExit):
        R.compare(base, tuned)


# --- resume file ---------------------------------------------------------------


def test_stored_records_skip_a_cut_last_line_and_other_signatures(tmp_path):
    path = tmp_path / "items-x.jsonl"
    sig = {"v": 1}
    path.write_text(json.dumps({"id": "a", "run": sig}) + "\n" + '{"id": "b", "ru')
    assert [r["id"] for r in R.stored_records(path, sig)] == ["a"]
    assert path.read_text().endswith("\n")  # the cut line is removed
    with pytest.raises(SystemExit):
        R.stored_records(path, {"v": 2})


# --- the whole command on CPU --------------------------------------------------

TOKENIZER = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


_MAKE_SETUP = r"""
import sys
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq, torch, transformers
tok_id, model_dir, data = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
tok = transformers.AutoTokenizer.from_pretrained(tok_id)
cfg = transformers.MistralConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                 num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                 max_position_embeddings=32768, tie_word_embeddings=True,
                                 bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                                 pad_token_id=tok.pad_token_id)
torch.manual_seed(0)
transformers.MistralForCausalLM(cfg).save_pretrained(model_dir)
tok.save_pretrained(model_dir)
data.mkdir()
pq.write_table(pa.table({"question": [f"Question {i}?" for i in range(12)], "subject": ["s"] * 12,
                         "choices": [["w", "x", "y", "z"]] * 12, "answer": [i % 4 for i in range(12)]}),
               data / "mmlu.parquet")
pq.write_table(pa.table({"question": [f"What is {i} + 1?" for i in range(12)],
                         "answer": [f"{i} + 1 = {i + 1}\n#### {i + 1}" for i in range(12)]}), data / "gsm8k.parquet")
pq.write_table(pa.table({"task_id": [f"HumanEval/{i}" for i in range(6)],
                         "prompt": ['def f(x):\n    \"\"\"Return x.\"\"\"\n'] * 6,
                         "canonical_solution": ["    return x\n"] * 6,
                         "test": ["def check(candidate):\n    assert candidate(1) == 1\n"] * 6,
                         "entry_point": ["f"] * 6}), data / "humaneval.parquet")
"""


@pytest.fixture(scope="module")
def tiny_setup(tmp_path_factory):
    """A 2-layer random model with Ministral's tokenizer and tiny parquet files in the shape of the
    three datasets, made in a subprocess: torch and pyarrow never load in the test process, whose
    address space later tests need under `ulimit -v`."""
    for mod in ("torch", "transformers", "pyarrow"):  # looked up, not imported
        if importlib.util.find_spec(mod) is None:
            pytest.skip(f"{mod} not installed")
    root = tmp_path_factory.mktemp("reg")
    model_dir, data = root / "tiny-ministral-model", root / "data"
    proc = subprocess.run(
        [sys.executable, "-c", _MAKE_SETUP, TOKENIZER, str(model_dir), str(data)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        pytest.skip(f"tiny model with tokenizer {TOKENIZER} unavailable: {proc.stderr[-300:]}")
    return model_dir, data


def run_cli(argv):
    """The command in a subprocess, as it runs for real: (exit code, the JSON line, stderr). In a
    subprocess so the model, tokenizer threads and allocator arenas of a run do not stay in the test
    process (under `ulimit -v` they would starve later tests of address space)."""
    proc = subprocess.run(
        [sys.executable, "-m", "scout.regression", *argv], capture_output=True, text=True, cwd=REPO, timeout=600
    )
    lines = proc.stdout.strip().splitlines()
    assert len(lines) <= 1, lines  # stdout holds the JSON line and nothing else
    return proc.returncode, json.loads(lines[0]) if lines else None, proc.stderr


def test_cpu_run_is_deterministic_and_resumable(tiny_setup, tmp_path):
    model_dir, data = tiny_setup
    base = [
        "--model",
        str(model_dir),
        "--data-dir",
        str(data),
        "--limit",
        "4",
        "--max-tokens-scale",
        "0.05",
        "--device",
        "cpu",
    ]
    code, first, err = run_cli(base + ["--out", str(tmp_path / "a")])
    assert code == 0, err
    assert set(first["parts"]) == {"mmlu", "gsm8k", "humaneval"}
    for part in first["parts"].values():
        assert part["n"] == 4 and 0 <= part["accuracy"] <= 1 and part["n_unparsed"] <= 4
        assert part["mean_output_tokens"] > 0
    res = json.loads((tmp_path / "a" / "results.json").read_text())
    assert res["canonical_solutions"] == {"passed": 4, "n": 4, "failed": []}
    _, second, _ = run_cli(base + ["--out", str(tmp_path / "b")])
    assert second == first
    # the same out again: everything is resumed from the item files, same line, no model loaded
    _, again, err = run_cli(base + ["--out", str(tmp_path / "a")])
    assert again == first and "model loaded" not in err
    # drop the last records of one part: its chunk is recomputed, same line
    path = tmp_path / "a" / "items-gsm8k.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:1]))
    _, resumed, err = run_cli(base + ["--out", str(tmp_path / "a")])
    assert resumed == first and "gsm8k chunk 1/1" in err and "mmlu chunk" not in err


def test_cpu_run_refuses_to_resume_another_configuration(tiny_setup, tmp_path):
    model_dir, data = tiny_setup
    base = [
        "--model",
        str(model_dir),
        "--data-dir",
        str(data),
        "--limit",
        "2",
        "--device",
        "cpu",
        "--out",
        str(tmp_path / "a"),
    ]
    code, _, err = run_cli(base + ["--max-tokens-scale", "0.05"])
    assert code == 0, err
    code, line, err = run_cli(base + ["--max-tokens-scale", "0.1"])
    assert code != 0 and line is None and "another configuration" in err


def test_compare_command_prints_one_line(tiny_setup, tmp_path):
    model_dir, data = tiny_setup
    base = [
        "--model",
        str(model_dir),
        "--data-dir",
        str(data),
        "--limit",
        "3",
        "--max-tokens-scale",
        "0.05",
        "--device",
        "cpu",
    ]
    run_cli(base + ["--out", str(tmp_path / "a")])
    run_cli(base + ["--out", str(tmp_path / "b")])
    code, cmp, err = run_cli(["--compare", str(tmp_path / "a"), str(tmp_path / "b")])
    assert code == 0, err
    for part in cmp["parts"].values():
        assert part["diff"] == 0 and part["low"] == 0 and part["high"] == 0 and part["n"] == 3
