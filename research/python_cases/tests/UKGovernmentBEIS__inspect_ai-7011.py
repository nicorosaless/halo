"""Hidden regression test for UKGovernmentBEIS__inspect_ai-7011.

Issue: there is a `max` epoch reducer but no `min`; `Epochs(3, "min")` fails with
`RegistryNameNotFound min was not found in the registry`. Asked for: a `min`
reducer, the `max` reducer with the comparison flipped, giving the worst score
across epochs.

Scope: the real reducer package src/inspect_ai/scorer/_reducer/ (its
`__init__.py` and every module it imports, such as reducer.py), executed with
stand-ins for what needs pydantic or the rest of inspect_ai: a dataclass `Score`
with the fields and methods the reducers use (value, answer, explanation, reason,
metadata, history, as_dict, as_list, model_copy, unscored), a `value_to_float`
that maps numbers and the C/I/P/N letters like upstream's default, and a
`score_reducer` decorator that records each reducer under its registry name (the
`name=` argument, else the function name). The reducer is looked up by the name
the issue uses, "min", and called on scores. Behaviour only; no source text is
compared. Expected values follow the issue ("max with the comparison flipped")
and the min rows added upstream to tests/scorer/test_reducers.py (MIT,
UKGovernmentBEIS/inspect_ai).

Run: python3 -I /tests/UKGovernmentBEIS__inspect_ai-7011.py from /repo.
"""

from __future__ import annotations

import dataclasses
import importlib.abc
import importlib.machinery
import importlib.util
import math
import sys
import traceback
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from unittest import mock

REPO = Path("/repo") if Path("/repo").is_dir() else Path.cwd()
REDUCER_DIR = REPO / "src" / "inspect_ai" / "scorer" / "_reducer"
PKG = "inspect_ai.scorer._reducer"
NAN = float("nan")

FAILURES: list[str] = []
REGISTRY: dict[str, Callable[..., Any]] = {}


def check(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"ok   {label}")
    else:
        print(f"FAIL {label}\n     {detail[:2000]}")
        FAILURES.append(label)


# --- stand-ins ------------------------------------------------------------------

@dataclass
class Score:
    value: Any
    answer: str | None = None
    explanation: str | None = None
    reason: Any = None
    metadata: dict | None = None
    history: list = field(default_factory=list)

    @classmethod
    def unscored(cls, *, reason=None, answer=None, explanation=None, metadata=None) -> "Score":
        return cls(value=NAN, reason=reason, answer=answer, explanation=explanation, metadata=metadata)

    def as_dict(self) -> dict:
        if isinstance(self.value, dict):
            return self.value
        raise ValueError("This score is not a dictionary")

    def as_list(self) -> list:
        if isinstance(self.value, list):
            return self.value
        raise ValueError("This score is not a list")

    def as_float(self) -> float:
        return float(self.value)

    def model_copy(self, *, update: dict | None = None, deep: bool = False) -> "Score":
        return dataclasses.replace(self, **(update or {}))


def value_to_float(correct="C", incorrect="I", partial="P", noanswer="N") -> Callable[[Any], float]:
    def to_float(value: Any) -> float:
        if value == correct:
            return 1.0
        if value == partial:
            return 0.5
        if value == incorrect or value == noanswer:
            return 0.0
        if isinstance(value, (int, float, bool)):
            return float(value)
        if isinstance(value, str):
            low = value.lower()
            if low in ("yes", "true"):
                return 1.0
            if low in ("no", "false"):
                return 0.0
            try:
                return float(low)
            except ValueError:
                return 0.0
        return 0.0

    return to_float


def score_reducer(func=None, *, name: str | None = None):
    def wrap(reducer_type):
        REGISTRY[name or reducer_type.__name__] = reducer_type
        return reducer_type

    return wrap(func) if func is not None else wrap


class StubModule(types.ModuleType):
    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        value = mock.MagicMock(name=f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


class InspectStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Any inspect_ai module outside the reducer package (and third-party libraries) is a stub."""

    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if fullname == PKG or fullname.startswith(PKG + "."):
            return None
        if top == "inspect_ai" or top in {"pydantic", "pydantic_core", "numpy", "typing_extensions"}:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = StubModule(spec.name)
        module.__path__ = []
        return module

    def exec_module(self, module):
        pass


def load_reducer_package():
    sys.meta_path.insert(0, InspectStubFinder())
    metric = importlib.import_module("inspect_ai.scorer._metric")
    metric.Score = Score
    metric.Value = Any
    metric.ValueToFloat = Callable[[Any], float]
    metric.value_to_float = value_to_float

    registry = StubModule(PKG + ".registry")
    registry.score_reducer = score_reducer
    sys.modules[PKG + ".registry"] = registry
    rtypes = StubModule(PKG + ".types")
    rtypes.ScoreReducer = Callable[[list], Any]
    rtypes.ScoreReducers = Any
    sys.modules[PKG + ".types"] = rtypes

    spec = importlib.util.spec_from_file_location(
        PKG, str(REDUCER_DIR / "__init__.py"), submodule_search_locations=[str(REDUCER_DIR)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[PKG] = package
    spec.loader.exec_module(package)
    # Modules in the package that __init__ does not import still register their reducers.
    for path in sorted(REDUCER_DIR.glob("*.py")):
        if path.stem not in {"__init__", "registry", "types"} and f"{PKG}.{path.stem}" not in sys.modules:
            try:
                importlib.import_module(f"{PKG}.{path.stem}")
            except Exception:  # noqa: BLE001
                pass
    return package


# --- checks -----------------------------------------------------------------

def is_nan(x: Any) -> bool:
    return isinstance(x, float) and math.isnan(x)


def same(got: Any, want: Any) -> bool:
    if is_nan(want):
        return is_nan(got)
    if isinstance(want, dict):
        return isinstance(got, dict) and got.keys() == want.keys() and all(same(got[k], want[k]) for k in want)
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(same(g, w) for g, w in zip(got, want))
    if want is None:
        return got is None
    return got == want


def run_case(reducer, scores: list[Score], want: Any, label: str) -> None:
    try:
        got = reducer(scores).value
    except Exception as exc:  # noqa: BLE001
        check(False, label, f"raised {exc!r}")
        return
    check(same(got, want), label, f"got={got!r} want={want!r}")


def main() -> int:
    if not (REDUCER_DIR / "__init__.py").is_file():
        print(f"FAIL reducer package missing: {REDUCER_DIR}")
        return 1
    try:
        load_reducer_package()
    except Exception:  # noqa: BLE001
        check(False, "reducer package loads with the stand-ins", traceback.format_exc())
        return 1

    check("max" in REGISTRY, "control: the max reducer is registered", sorted(REGISTRY))
    if "max" in REGISTRY:
        run_case(REGISTRY["max"](), [Score(value=v) for v in (0.9, 0.2, 0.7)], 0.9,
                 "control: max of the issue's epochs is 0.9")

    check("min" in REGISTRY, "a reducer is registered under the name 'min'", sorted(REGISTRY))
    if "min" not in REGISTRY:
        print(f"\n{len(FAILURES)} failure(s)")
        return 1
    try:
        reduce_min = REGISTRY["min"]()
    except Exception:  # noqa: BLE001
        check(False, "min reducer builds with its default arguments", traceback.format_exc())
        print(f"\n{len(FAILURES)} failure(s)")
        return 1

    # Scalars: the issue's example and the usual edge cases.
    run_case(reduce_min, [Score(value=v) for v in (0.9, 0.2, 0.7)], 0.2, "min of the issue's epochs is 0.2")
    run_case(reduce_min, [Score(value=v) for v in (3, 1, 2)], 1, "min of integer scores keeps the value")
    run_case(reduce_min, [Score(value=v) for v in (-1, 0, 5)], -1, "min handles negative scores")
    run_case(reduce_min, [Score(value=v) for v in ("C", "I", "C")], "I", "min of C/I scores is I")
    run_case(reduce_min, [Score(value=NAN), Score(value=0.5), Score(value=0.3)], 0.3,
             "unscored (NaN) epochs are left out of the min")
    run_case(reduce_min, [Score(value=NAN)] * 3, NAN, "all epochs unscored gives NaN")
    run_case(reduce_min, [], NAN, "no epochs gives NaN")

    # Lists, element by element.
    list_scores = [Score(value=[1, 2]), Score(value=[4, 3]), Score(value=NAN), Score(value=[3, 1]),
                   Score(value=[1, 2]), Score(value=NAN), Score(value=[1, 2])]
    run_case(reduce_min, list_scores, [1, 1], "list scores: element-wise min with NaN epochs left out")
    run_case(reduce_min, [Score(value=[NAN, 2]), Score(value=[NAN, 5])], [NAN, 2],
             "list scores: an element unscored on every epoch stays NaN")

    # Dicts, key by key.
    dict_scores = [Score(value={"coolness": 5, "spiciness": 1}), Score(value={"coolness": 4, "spiciness": 1}),
                   Score(value=NAN), Score(value={"coolness": 3, "spiciness": 1}),
                   Score(value={"coolness": 2, "spiciness": 1}), Score(value={"coolness": 1, "spiciness": 21}),
                   Score(value=NAN)]
    run_case(reduce_min, dict_scores, {"coolness": 1, "spiciness": 1},
             "dict scores: key-wise min with NaN epochs left out")
    run_case(reduce_min, [Score(value=NAN), Score(value={"coolness": 4, "spiciness": 1}),
                          Score(value={"coolness": 2, "spiciness": 1})],
             {"coolness": 2, "spiciness": 1}, "dict scores: a first NaN epoch does not hide the dict shape")
    for epochs, want in (([1, None], 1), ([0, None], 0), ([None, None], None), ([1, None, None], 1),
                         ([-1, None], -1), ([NAN, None], NAN)):
        run_case(reduce_min, [Score(value={"k": v}) for v in epochs], {"k": want},
                 f"dict key with epochs {epochs!r} reduces to {want!r}")

    # The reduced score keeps the shared fields, like max does.
    try:
        reduced = reduce_min([Score(value=0.4, answer="a", explanation="e", metadata={"m": 1}),
                              Score(value=0.1, answer="a", explanation="e", metadata={"m": 1})])
        check(reduced.value == 0.1 and reduced.answer == "a" and reduced.explanation == "e",
              "the reduced score keeps an answer and explanation shared by all epochs", repr(reduced))
    except Exception as exc:  # noqa: BLE001
        check(False, "the reduced score keeps shared fields", repr(exc))

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
