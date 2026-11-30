# Preset catalog source

These 34 generation preset JSON files were copied from
[DTLine](https://github.com/Alexthestampede/dtline), directory
`settings/presets/`, at commit
[`b32543494bdb255c9be48a0d5e3925305eb2fda5`](https://github.com/Alexthestampede/dtline/commit/b32543494bdb255c9be48a0d5e3925305eb2fda5)
(2026-11-21). The JSON files are unmodified.

`../presets.py` loads this catalog and converts both DTLine's simplified keys
and native Draw Things preset-export keys into `ImageGenerationConfig` values.
Prompt-expander system prompts remain available as preset metadata; the gRPC
client does not call an external LLM itself.

After syncing a newer catalog, run `python tests/test_presets.py` and update the
expected catalog count in that test.
