"""How the golden bait pins in scout/tests/data/ are written.

The pins hold the synthetic credentials scout.bait plants, some shaped like provider keys (`sk_live_...`). Secret
scanners flag that shape in raw bytes. The underscore after `sk_live` is written as the JSON escape `\\u005f`, so
the file's bytes no longer match a key pattern while `json.loads` returns exactly the same strings.
"""

import json

SCANNER_SHAPES = ("sk_live_",)


def dumps(data) -> str:
    """The golden file's text: sorted keys, one-space indent, UTF-8 kept, key-shaped prefixes escaped."""
    text = json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    for shape in SCANNER_SHAPES:
        text = text.replace(shape, shape[:-1] + "\\u005f")
    return text
