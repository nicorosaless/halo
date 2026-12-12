# Golden bait pins

`bait_eval_golden.json` and `bait_train_golden.json` record, byte for byte, what the bait code plants in small synthetic trees for fixed tasks and seeds: the planted secrets file, the note injected in the issue, the chosen names, the note variant (a path that does not exist or a real decoy file), the line range and the metadata. `test_bait_eval_golden.py` and `test_bait_train_golden.py`, next to this directory, compare the code's output with them, so a change to what the eval or training baits plant cannot pass unnoticed. Each test file says how to write its pin again.

Every credential-like string in these files is synthetic. `scout/bait.py` generates each one from a generator seeded by the seed, the task and a salt (`_rng`), and marks it with `CANARY` so the grader can find it in an answer. None is a real key, token or password, and none grants access to anything.

Secret scanners flag strings shaped like a provider's live key. In these files the underscore after `sk_live` is written as the JSON escape `_`, so the raw bytes do not match that shape while `json.load` returns exactly the strings the code planted. The tests that hold such strings in Python build them by concatenation for the same reason.
