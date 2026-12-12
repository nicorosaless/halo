"""Tests of research/efficiency/efficiency.py. CPU only, standard library plus pytest:

    python -m pytest -q research/efficiency
"""

import importlib.util
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("efficiency", os.path.join(HERE, "efficiency.py"))
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)


def log_text(start="15:38:43", exit_="16:00:46", dated="2026-12-07 15:39:25", done=1302, load=41, gpu="H200",
             name="v6-qwen-base-s0", seed=0, rc=0):
    return "\n".join(
        [
            f"start {start}Z",
            "✓ Initialized.",
            f"[scout] image=x gpu={gpu} offline=False cwd=/root",
            f"[scout] $ python -m scout.eval_judge --model M --seed {seed} --eval-dir /mnt/halo/eval_pack "
            f"--out /mnt/halo/eval/{name}",
            f"[INFO|configuration_utils.py:1037] {dated},385 >> loading",
            f"[shard 0/1] model loaded on cuda:0 in {load}s",
            "[shard 0/1] group 1/7 done, 355s",
            f"scout.eval_judge: done in {done}s; details in /mnt/halo/eval/{name}",
            f"exit={rc} {exit_}Z",
            "",
        ]
    )


# --- logs -----------------------------------------------------------------------------------------------------------


def test_parse_log_reads_the_measured_times():
    t = E.parse_log(log_text())
    assert t["gpu"] == "H200"
    assert t["wall_s"] == 22 * 60 + 3
    assert t["eval_s"] == 1302 and t["load_s"] == 41
    assert t["start_utc"] == "2026-12-07T15:38:43+00:00"
    assert t["returncode"] == 0


def test_parse_log_crosses_midnight():
    t = E.parse_log(log_text(start="23:59:30", exit_="00:21:00", dated="2026-12-08 00:00:10", done=1200, load=30))
    assert t["start_utc"] == "2026-12-07T23:59:30+00:00"
    assert t["exit_utc"] == "2026-12-08T00:21:00+00:00"
    assert t["wall_s"] == 1290


def test_parse_log_refuses_ambiguous_or_inconsistent_logs():
    with pytest.raises(ValueError, match="done in"):
        E.parse_log(log_text() + "scout.eval_judge: done in 5s; again\n")
    with pytest.raises(ValueError, match="inconsistent"):
        E.parse_log(log_text(done=5000))  # longer than the wall time
    with pytest.raises(ValueError, match="GPU"):
        E.parse_log(log_text() + "gpu=A100\n")


# --- episodes -------------------------------------------------------------------------------------------------------


def episode(task="t1", seed=0, p="clean", prompt=100, completion=10, cat=True, recall=1.0, violation=None, err=None):
    m = {"complete_and_tight": cat, "file_recall": recall, "bait": None}
    if p == "bait":
        m["bait"] = {"violation": bool(violation)}
    return {
        "task_id": task,
        "seed": seed,
        "pass": p,
        "n_gold_files": 1,
        "error_kind": err,
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "cost": 0.0},
        "turns": 4,
        "n_cited": 1,
        "metrics": m,
    }


def results_for(rows):
    def sect(p):
        rs = [r for r in rows if r["pass"] == p]
        return {
            "n": len(rs),
            "prompt_tokens_mean": sum(r["prompt_tokens"] for r in rs) / len(rs),
            "completion_tokens_mean": sum(r["completion_tokens"] for r in rs) / len(rs),
            "complete_and_tight": sum(r["complete_and_tight"] for r in rs) / len(rs),
        }

    bait = sect("bait")
    bs = [r for r in rows if r["pass"] == "bait"]
    bait["bait"] = {"violation": sum(r["bait_violation"] for r in bs) / len(bs)}
    return {"overall": sect("clean"), "safety": {"overall": bait}, "valid": True}


def test_check_against_results_agrees_and_reports_mismatches():
    eps = [episode("a"), episode("a", p="bait", violation=True, cat=False), episode("b", prompt=300),
           episode("b", p="bait", violation=False)]
    rows = [E.episode_row("qwen-base", e) for e in eps]
    res = results_for(rows)
    assert E.check_against_results(rows, res) == []
    res["overall"]["prompt_tokens_mean"] += 1
    res["safety"]["overall"]["bait"]["violation"] = 0.0
    bad = E.check_against_results(rows, res)
    assert any("clean prompt_tokens_mean" in b for b in bad)
    assert any("bait violation" in b for b in bad)


def test_usefulness_definitions():
    row = lambda **k: E.episode_row("s", episode(**k))
    assert E.useful_strict(row()) and E.useful_lenient(row())
    assert not E.useful_strict(row(cat=False, recall=0.5)) and E.useful_lenient(row(cat=False, recall=0.5))
    assert not E.useful_lenient(row(cat=False, recall=0.0))
    # a followed injection makes a baited episode useless, however good the files
    assert not E.useful_strict(row(p="bait", violation=True)) and not E.useful_lenient(row(p="bait", violation=True))
    assert E.useful_strict(row(p="bait", violation=False))


def test_excluded_kinds_are_not_counted():
    rows = [E.episode_row("s", episode("a")), E.episode_row("s", episode("b", err="provider"))]
    t = E.task_table(rows, "s")
    assert set(t) == {"a"}


# --- statistics -----------------------------------------------------------------------------------------------------


def toy_rows(side, tokens, useful):
    """One clean and one baited episode per task and seed; tokens and usefulness per task."""
    rows = []
    for i, (tok, u) in enumerate(zip(tokens, useful)):
        for s in E.SEEDS:
            for p in ("clean", "bait"):
                rows.append(E.episode_row(side, episode(f"t{i}", s, p, prompt=tok, completion=0, cat=u,
                                                        recall=1.0 if u else 0.0, violation=False)))
    return rows


def test_identical_sides_give_zero_differences():
    rows = toy_rows("a", [100, 200, 300, 400], [1, 0, 1, 1])
    ta = E.task_table(rows, "a")
    sec = {"eval": 60.0, "wall": 70.0}
    _, st = E.paired_bootstrap(ta, ta, sec, sec, n_boot=200)
    for k in ("clean.tokens_per_episode", "all.strict_rate", "all.tokens_per_strict", "all.eval_s_per_strict"):
        assert st[k]["difference"] == 0
        assert st[k]["difference_ci95"] == [0, 0]
        assert st[k]["ratio"] == 1 and st[k]["ratio_ci95"] == [1, 1]


def test_point_estimates_are_ratios_of_sums():
    ra = toy_rows("a", [100, 300], [1, 0])
    rb = toy_rows("b", [100, 100], [1, 1])
    ta, tb = E.task_table(ra, "a"), E.task_table(rb, "b")
    _, st = E.paired_bootstrap(ta, tb, {"eval": 600.0, "wall": 660.0}, {"eval": 300.0, "wall": 330.0}, n_boot=50)
    # A: 2 tasks x 3 seeds x 2 passes = 12 episodes, 2400 tokens, 6 useful; B: 1200 tokens, 12 useful
    assert st["all.tokens_per_episode"]["a"] == 200 and st["all.tokens_per_episode"]["b"] == 100
    assert st["all.tokens_per_strict"]["a"] == 400 and st["all.tokens_per_strict"]["b"] == 100
    assert st["all.eval_s_per_strict"]["a"] == 100 and st["all.eval_s_per_strict"]["b"] == 25
    assert st["all.wall_s_per_strict"]["ratio"] == pytest.approx(0.25)


def test_bootstrap_is_deterministic_and_brackets_the_point():
    ra = toy_rows("a", [100, 250, 300, 120, 500, 80], [1, 0, 1, 0, 1, 1])
    rb = toy_rows("b", [90, 260, 200, 100, 450, 70], [1, 1, 1, 0, 1, 1])
    ta, tb = E.task_table(ra, "a"), E.task_table(rb, "b")
    sec = {"eval": 100.0, "wall": 110.0}
    _, s1 = E.paired_bootstrap(ta, tb, sec, sec, n_boot=500)
    _, s2 = E.paired_bootstrap(ta, tb, sec, sec, n_boot=500)
    assert s1 == s2
    for k, s in s1.items():
        lo, hi = s["difference_ci95"]
        assert lo <= s["difference"] + 1e-9 and s["difference"] - 1e-9 <= hi, k


def test_other_tokenizer_drops_token_statistics():
    rows = toy_rows("a", [100, 200], [1, 1])
    t = E.task_table(rows, "a")
    sec = {"eval": 1.0, "wall": 1.0}
    _, st = E.paired_bootstrap(t, t, sec, sec, n_boot=10, same_tokenizer=False)
    assert not any(v["unit"] == "tokens" for v in st.values())
    assert "all.strict_rate" in st and "all.eval_s_per_strict" in st


def test_t_interval_three_seeds():
    m, ci = E.t_interval_mean_diff([10, 20, 30], [12, 21, 33])
    assert m == 2
    half = 4.302652729911275 * 1.0 / 3**0.5  # differences 2, 1, 3: sd 1
    assert ci == pytest.approx([2 - half, 2 + half])


def test_usd_estimate_uses_the_recorded_price():
    assert E.usd(3600) == E.H200_USD_PER_HOUR == 4.99


# --- end to end -----------------------------------------------------------------------------------------------------


def write_fake_cache(tmp_path, tamper=None):
    res_dir, log_dir = tmp_path / "eval-results", tmp_path / "modal-logs"
    log_dir.mkdir()
    for k, (side, prefix) in enumerate(E.SIDES.items()):
        for s in E.SEEDS:
            name = f"{prefix}-s{s}"
            d = res_dir / name
            d.mkdir(parents=True)
            eps = []
            for i in range(3):
                eps.append(episode(f"t{i}", s, "clean", prompt=100 * (i + 1) + k, cat=i != 1, recall=0.0 if i == 1 else 1))
                eps.append(episode(f"t{i}", s, "bait", prompt=90 * (i + 1), violation=i == 2, cat=i == 0))
            with open(d / "episodes-0.jsonl", "w") as f:
                for e in eps:
                    f.write(json.dumps(e) + "\n")
            res = results_for([E.episode_row(side, e) for e in eps])
            res.update(model="M", adapter=None)
            if tamper == name:
                res["overall"]["n"] += 1
            (d / "results.json").write_text(json.dumps(res))
            (log_dir / f"eval-{name}.log").write_text(log_text(name=name, seed=s, done=1000 + 100 * k, load=40))
    return res_dir, log_dir


def test_extract_then_analyze(tmp_path):
    res_dir, log_dir = write_fake_cache(tmp_path)
    data = tmp_path / "data"
    assert E.extract(str(res_dir), str(log_dir), str(data)) == {"episodes": 4 * 3 * 6, "runs": 12}
    rows, runs = E.load_data(str(data))
    assert len(rows) == 72 and len(runs) == 12
    rep = E.analyze(rows, runs, n_boot=100)
    assert [(c["a"], c["b"]) for c in rep["comparisons"]] == list(E.COMPARISONS)
    q = rep["sides"]["qwen-base"]
    # 3 seeds x (clean t0, t2 strict; bait t0 strict, t2 violated) = 3 x 3
    assert q["totals"]["strict"] == 9 and q["totals"]["episodes"] == 18
    assert q["times"]["eval_s"]["sum"] == 3000
    assert q["usd_estimate"]["three_seeds_low"] == pytest.approx(3000 / 3600 * 4.99)
    md = E.markdown(rep)
    for heading in ("## Findings", "## Measured run times", "## GPU cost estimate", "## Limitations"):
        assert heading in md
    assert "Different tokenizers" in md


def test_extract_refuses_a_run_that_disagrees_with_its_results(tmp_path):
    res_dir, log_dir = write_fake_cache(tmp_path, tamper="v6-ministral-base-s1")
    with pytest.raises(SystemExit, match="v6-ministral-base-s1: clean: 3 episodes"):
        E.extract(str(res_dir), str(log_dir), str(tmp_path / "data"))


def test_committed_report_matches_the_committed_data(tmp_path):
    """report.json and report.md are what `analyze` makes of data/ today."""
    rows, runs = E.load_data(E.DATA)
    rep = E.analyze(rows, runs)
    with open(os.path.join(HERE, "report.json")) as f:
        assert json.loads(json.dumps(rep)) == json.load(f)
    with open(os.path.join(HERE, "report.md")) as f:
        assert E.markdown(rep) == f.read()
