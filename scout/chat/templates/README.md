# Chat templates

- `gpt-oss-harmony.jinja`: an unchanged copy of Halo's `jinja-templates/gpt-oss/gpt-oss-harmony.jinja` (`competition` branch, commit `b33183c`), itself the template of `unsloth/gpt-oss-20b-BF16` with two fixes by Halo.
- `gpt-oss-harmony-scout.jinja`: the same template with two changes, identical byte for byte otherwise:
  1. The `Current date:` line comes from the variable `current_date` (default `2026-12-06`) instead of the day of rendering, so a rollout today and the training row Halo renders another day give the same text. Halo does the same in `muse-spark-fixed-date.jinja`.
  2. In the last turn of a training row, the `analysis` message is written only if `thinking` is not empty. gpt-oss often answers in the `final` channel with no `analysis` (19 of 20 final answers in a test through OpenRouter), and the original template writes an empty `analysis` there that the model never generated.

  The gpt-oss adapter uses it by default. A Halo recipe must point at it with `chat_template:` and `force_chat_template: true`.

Licence: Halo License (Apache 2.0 with additional terms), in `HALO-LICENSE.md` and `APACHE-2.0.txt`.
