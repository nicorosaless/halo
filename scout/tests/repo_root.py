"""The root of the checkout that holds the scout package: this repository, or the Halo fork it is staged into."""

from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scout" / "__init__.py").is_file())
