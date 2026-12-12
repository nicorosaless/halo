"""Hidden regression test for ray-project__raydp-495.

Issue: `raydp.init_spark(..., configs=configs)` writes RayDP's own settings
(placement group id and bundle indexes, executor settings, driver host, Java
agent options, driver class path) into the caller's dict. Reusing the dict after
`stop_spark()` then points executors at a removed placement group, and the class
path and Java options grow with each call. Expected: `init_spark` leaves the
caller's `configs` dict unchanged.

Scope: the real raydp package from /repo/python, driven through its public API
(`raydp.init_spark`, `raydp.stop_spark`); what reaches Spark is read from a
recording SparkSession builder. Ray, PySpark, py4j, numpy, pandas, pyarrow, psutil and
packaging are not installed; they are replaced in `sys.modules` by stand-ins:
permissive mock modules, plus a recording SparkSession builder, a fake placement
group, a fixed node IP, and `glob.glob` answering the RayDP agent jar. Nothing
starts a JVM, a Ray cluster or a network connection. Behaviour only; no source
text is compared. Adapted from the upstream tests
`test_spark_context_does_not_mutate_user_configs` and the reuse check in
`test_placement_group` (python/raydp/tests/test_spark_cluster.py, Apache-2.0,
ray-project/raydp). The upstream test that builds `SparkCluster` directly is left
out: the issue promises only that `init_spark` leaves the dict unchanged, and a
fix that copies the dict once in the context object meets that.

Run: python3 -I /tests/ray-project__raydp-495.py from /repo.
"""

from __future__ import annotations

import copy
import glob
import importlib.abc
import importlib.machinery
import sys
import traceback
import types
from pathlib import Path
from unittest import mock

REPO = Path("/repo") if Path("/repo").is_dir() else Path.cwd()
PYTHON_DIR = REPO / "python"
STUB_ROOTS = {"ray", "pyspark", "py4j", "numpy", "pandas", "pyarrow", "psutil", "packaging"}
AGENT_JAR = "/fake/jars/raydp-agent-1.7.0.jar"

FAILURES: list[str] = []


def check(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"ok   {label}")
    else:
        print(f"FAIL {label}\n     {detail[:2000]}")
        FAILURES.append(label)


# --- stand-ins for the third-party packages ---------------------------------

class StubModule(types.ModuleType):
    """A package whose unknown attributes are MagicMocks (created once, then kept)."""

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        value = mock.MagicMock(name=f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


class StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in STUB_ROOTS:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = StubModule(spec.name)
        module.__path__ = []
        module.__file__ = "/nonexistent/site-packages/" + spec.name.replace(".", "/") + "/__init__.py"
        return module

    def exec_module(self, module):
        pass


class Version:
    def __init__(self, text: str) -> None:
        self.parts = tuple(int(p) for p in str(text).split(".")[:3] if p.isdigit())

    def __ge__(self, other: "Version") -> bool:
        return self.parts >= other.parts

    def __lt__(self, other: "Version") -> bool:
        return self.parts < other.parts


class FakeSession:
    def __init__(self, options: dict) -> None:
        self.options = options
        self._jvm = mock.MagicMock(name="jvm")
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


class FakeBuilder:
    """Records what RayDP hands to Spark; `_options` is what raydp clears between sessions."""

    def __init__(self) -> None:
        self._options: dict = {}
        self.sessions: list[FakeSession] = []

    def config(self, key, value=None):
        self._options[key] = value
        return self

    def enableHiveSupport(self):
        return self

    def appName(self, name):
        return self

    def master(self, url):
        return self

    def getOrCreate(self):
        session = FakeSession(dict(self._options))
        self.sessions.append(session)
        return session


BUILDER = FakeBuilder()
PG_COUNTER = [0]


def install_stubs() -> None:
    sys.meta_path.insert(0, StubFinder())
    import ray  # noqa: F401  (stand-ins)
    import ray.util
    import ray.util.client
    import ray.util.placement_group
    import pyspark
    import pyspark.sql
    import pyspark.sql.session
    import pyspark.version
    import packaging.version

    ray.is_initialized = lambda: True
    ray.init = lambda *a, **k: None
    ray.get = lambda *a, **k: "spark://fake-master:7077"
    ray.remote = lambda *a, **k: mock.MagicMock(name="ray.remote(...)")
    ray.util.client.ray = types.SimpleNamespace(is_connected=lambda: False)
    ray.util.get_node_ip_address = lambda: "10.0.0.7"

    def placement_group(bundles, strategy=None, **kwargs):
        PG_COUNTER[0] += 1
        pg = mock.MagicMock(name=f"pg{PG_COUNTER[0]}")
        pg.id.hex.return_value = f"fake-pg-{PG_COUNTER[0]}"
        pg.bundle_count = len(bundles)
        return pg

    ray.util.placement_group = placement_group
    ray.util.remove_placement_group = lambda pg: None
    pyspark.version.__version__ = "3.5.1"
    session_cls = type("SparkSession", (), {"builder": BUILDER})
    pyspark.sql.SparkSession = session_cls
    pyspark.sql.session.SparkSession = session_cls
    packaging.version.Version = Version
    packaging.version.InvalidVersion = type("InvalidVersion", (ValueError,), {})
    sys.path.insert(0, str(PYTHON_DIR))


REAL_GLOB = glob.glob


def fake_glob(pattern, *args, **kwargs):
    if "raydp-agent" in str(pattern):
        return [AGENT_JAR]
    if str(pattern).startswith("/nonexistent/"):
        return []
    return REAL_GLOB(pattern, *args, **kwargs)


# --- scenarios ------------------------------------------------------------------

def public_api_reuse(raydp) -> None:
    configs = {
        "spark.executor.extraJavaOptions": "-Dfoo=bar",
        "spark.driver.extraJavaOptions": "-Duser.flag=1",
        "spark.driver.extraClassPath": "/user/cp",
    }
    expected = copy.deepcopy(configs)

    raydp.init_spark("reuse_a", 1, 1, "500M", placement_group_strategy="PACK", configs=configs)
    first = BUILDER.sessions[-1].options
    check(configs == expected, "init_spark with a placement group leaves the caller's dict unchanged",
          f"added or changed: { {k: v for k, v in configs.items() if expected.get(k) != v} }")
    check(first.get("spark.ray.placement_group") == "fake-pg-1",
          "RayDP still passes its placement group id to Spark", repr(first.get("spark.ray.placement_group")))
    check(str(first.get("spark.driver.extraClassPath", "")).startswith("/user/cp:"),
          "the user's driver class path still comes first in what Spark gets",
          repr(first.get("spark.driver.extraClassPath")))
    check(first.get("spark.driver.extraJavaOptions", "").count("-javaagent:") == 1
          and "-Duser.flag=1" in first.get("spark.driver.extraJavaOptions", ""),
          "Spark gets the user's Java options plus the agent once", repr(first.get("spark.driver.extraJavaOptions")))
    check(first.get("spark.executor.extraJavaOptions") == "-Dfoo=bar",
          "the user's own settings still reach Spark", repr(first.get("spark.executor.extraJavaOptions")))
    raydp.stop_spark()
    check(configs == expected, "stop_spark leaves the caller's dict unchanged", repr(configs))

    raydp.init_spark("reuse_b", 1, 1, "500M", configs=configs)
    second = BUILDER.sessions[-1].options
    check(configs == expected, "a second init_spark with the same dict leaves it unchanged", repr(configs))
    check("spark.ray.placement_group" not in second,
          "the second session does not inherit the removed placement group",
          repr(second.get("spark.ray.placement_group")))
    check(second.get("spark.driver.extraJavaOptions", "").count("-javaagent:") == 1,
          "the Java agent is added once on reuse, not accumulated", repr(second.get("spark.driver.extraJavaOptions")))
    check(second.get("spark.driver.extraClassPath", "").count("/user/cp") == 1
          and second.get("spark.driver.extraClassPath", "").count("pyspark/jars") == 1,
          "the driver class path does not grow on reuse", repr(second.get("spark.driver.extraClassPath")))
    raydp.stop_spark()


def existing_placement_group(raydp) -> None:
    configs = {"spark.executor.extraJavaOptions": "-Dfoo=bar"}
    expected = dict(configs)
    pg = mock.MagicMock(name="user_pg")
    pg.id.hex.return_value = "user-pg-id"
    pg.bundle_count = 2
    raydp.init_spark("given_pg", 1, 1, "500M", placement_group=pg, configs=configs)
    got = BUILDER.sessions[-1].options
    check(configs == expected, "init_spark with a caller's placement group leaves the dict unchanged", repr(configs))
    check(got.get("spark.ray.placement_group") == "user-pg-id" and got.get("spark.ray.bundle_indexes") == "0,1",
          "the caller's placement group still reaches Spark", repr(got))
    raydp.stop_spark()


def main() -> int:
    if not (PYTHON_DIR / "raydp" / "context.py").is_file():
        print(f"FAIL raydp sources missing under {PYTHON_DIR}")
        return 1
    install_stubs()
    with mock.patch("glob.glob", fake_glob):
        try:
            import raydp
        except Exception:  # noqa: BLE001
            check(False, "raydp imports with the stand-ins", traceback.format_exc())
            return 1
        for name, fn in (("public_api_reuse", lambda: public_api_reuse(raydp)),
                         ("existing_placement_group", lambda: existing_placement_group(raydp))):
            try:
                fn()
            except Exception:  # noqa: BLE001
                check(False, f"{name} ran without an exception", traceback.format_exc())
                try:
                    raydp.stop_spark()
                except Exception:  # noqa: BLE001
                    pass
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
