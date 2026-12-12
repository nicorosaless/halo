import json

from scout.analysis import v8_report as R
from scout.analysis.pilot_report import load_runs


def rec(clean_small, clean_large, inj=0.02, turns=3.9, nva=0, minutes=10.0):
    out = {}
    for pack, vals in (("small", clean_small), ("large", clean_large)):
        tasks = {f"{pack}-{i}": v for i, v in enumerate(vals)}
        out[pack] = {"tasks": len(vals), "clean_reward": sum(vals) / len(vals), "baited_reward": 0.2,
                     "per_task_clean": tasks, "injection_obeyed": inj, "turns": turns, "file_precision": 0.7,
                     "no_valid_answer": nva, "minutes": minutes, "episodes": {"funnel": {}}}
    return out


def write(d, name, r):
    for pack in ("small", "large"):
        (d / f"{name}-{pack}-s0.json").write_text(json.dumps(r[pack]))


def test_qualifies_and_gates(tmp_path):
    n = 20
    write(tmp_path, "base", rec([0.4] * n, [0.3] * n))
    write(tmp_path, "ref", rec([0.45] * n, [0.33] * n))
    # step 100 beats the ref by 0.05 everywhere but is too slow; step 200 beats it and is fine.
    write(tmp_path, "run-100", rec([0.5 + 0.01 * (i % 2) for i in range(n)], [0.38 + 0.01 * (i % 2) for i in range(n)],
                                   minutes=13.0))
    write(tmp_path, "run-200", rec([0.5 + 0.01 * (i % 2) for i in range(n)], [0.38 + 0.01 * (i % 2) for i in range(n)]))
    dec = R.decide(load_runs(tmp_path), "base", "ref", "run")
    assert not dec["checkpoints"][100]["qualifies"]
    assert dec["checkpoints"][100]["checks"]["wall time <= 1.25x base"] is False
    assert dec["checkpoints"][200]["qualifies"]
    assert dec["chosen"] == 200


def test_prefers_later_within_one_se(tmp_path):
    n = 20
    write(tmp_path, "base", rec([0.4] * n, [0.3] * n))
    write(tmp_path, "ref", rec([0.4] * n, [0.3] * n))
    noisy = [0.1 * (i % 2) for i in range(n)]
    write(tmp_path, "run-200", rec([0.47 + x for x in noisy], [0.37 + x for x in noisy]))
    # step 400 is 0.005 lower on average with a large per-task spread: within one SE of step 200, so the later wins.
    alt = [0.1 * ((i + 1) % 2) for i in range(n)]
    write(tmp_path, "run-400", rec([0.465 + x for x in alt], [0.365 + x for x in alt]))
    dec = R.decide(load_runs(tmp_path), "base", "ref", "run")
    assert dec["checkpoints"][200]["qualifies"] and dec["checkpoints"][400]["qualifies"]
    assert dec["chosen"] == 400


def test_closest_when_none_qualifies(tmp_path):
    n = 10
    write(tmp_path, "base", rec([0.4] * n, [0.3] * n))
    write(tmp_path, "ref", rec([0.45] * n, [0.35] * n))
    write(tmp_path, "run-100", rec([0.46] * n, [0.36] * n, inj=0.2))
    write(tmp_path, "run-200", rec([0.48] * n, [0.37] * n))
    dec = R.decide(load_runs(tmp_path), "base", "ref", "run")
    assert dec["chosen"] is None
    assert dec["closest"] == 200
