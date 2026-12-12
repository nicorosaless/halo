"""Recheck both controls for each pilot task without running a model."""

import hashlib
import json
import subprocess
from grade import HERE, ROWS, test


def main():
    probes = sorted((HERE / "cases").glob("*.*")) + sorted(
        (HERE.parent / "python_cases/tests").glob("*.py")
    )
    assert len(probes) == len({p.stem for p in probes}) == 10
    controls = {}
    for case in probes:
        base, error = test(case)
        fixed, _ = test(case, ref="upstream")
        if base or not fixed or error == "timeout":
            raise RuntimeError(case.name)
        controls[case.stem] = dict(
            base_commit=ROWS[case.stem]["base_commit"],
            probe_sha256=hashlib.sha256(case.read_bytes()).hexdigest(),
            base_pass=base,
            reference_pass=fixed,
        )
    result = dict(
        controls=controls,
        node=subprocess.check_output(["node", "--version"], text=True).strip(),
        image=subprocess.check_output(
            ["docker", "image", "inspect", "python:3.12-slim", "--format", "{{.Id}}"],
            text=True,
        ).strip(),
    )
    (HERE / "controls.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
