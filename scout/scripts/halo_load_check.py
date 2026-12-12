"""Load a rows file with Halo's own dataset loader, as infra/mn5/train.sbatch's CHECK=1 path does, on this machine.

halo.data.sources.loading imports s3fs at module level (for S3 URIs). When s3fs (or its aiobotocore) is not
installed here, a stand-in module is registered first; a local .jsonl never reaches it (load_dataset_from_source
sends a local path to datasets.load_dataset("json", data_files=...), pyarrow's JSON reader). Prints the dataset,
its features and the row count; exits 1 when the count differs from the file's lines.

  PYTHONPATH=$HALO_SRC:... python scout/scripts/halo_load_check.py rows.jsonl
"""

import sys
import types


def main() -> int:
    path = sys.argv[1]
    try:
        import s3fs  # noqa: F401
    except ImportError:
        stub = types.ModuleType("s3fs")
        stub.S3FileSystem = type("S3FileSystem", (), {})
        sys.modules["s3fs"] = stub
        print("[check] s3fs not installed: stand-in module registered (unused for a local file)")
    from halo.data.sources.loading import load_dataset_from_source as L

    ds = L(path)
    print("halo loads the rows:", ds)
    split = ds["train"] if hasattr(ds, "keys") else ds
    print("features:", split.features)
    with open(path, encoding="utf-8") as f:
        lines = sum(1 for line in f if line.strip())
    print(f"rows loaded {len(split)}, lines in file {lines}")
    return 0 if len(split) == lines else 1


if __name__ == "__main__":
    raise SystemExit(main())
