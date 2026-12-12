# Does a code scout help a patch writer?

Exploratory paired pilot on the clean held-out issues. Locked before patch generation. Include the four JS/TS probes here and every benign Python probe independently supplied during this run that fails on the original tree and passes after applying the upstream source fix. Record exclusions. Probes test specific behaviors, sometimes using extracted functions and stubs. They are neither full-repository CI nor a new held-out split. The same 198-task pool supplied the earlier localization results.

Every arm gets the original issue, a ranked lexical shortlist and the same two-call Qwen3 Coder Next editor at temperature zero. It can select up to four files, then replace exact substrings in those files. In the control the editor works alone. Four other arms add only clean seed-0 citations from one of the two frozen base or tuned scouts. The editor sees neither arm names nor evaluation metadata, reference patches, gold paths, or tests. Shortlist and reading budgets are identical. Use only public source and issues. Do not retry failed edits or give test feedback. Transport failures are reported separately and may be retried. Order arms by a deterministic hash per task.

Primary outcome is a valid patch that passes the behavioral test. Invalid edits count as failures. Report paired wins/losses and all task outcomes, model tokens, charge and elapsed editor API time. Separate the scout overhead. No tuning on these outcomes, no conclusions from small differences, no changing the original contest metric. Do not run any generated code on the host. Cap editor API credit use at USD 2 including retries, stop on a low balance.

## Exploratory replication

After observing no successful repairs on the first three JavaScript/TypeScript issues with the initial editor, repeat all arms with OpenAI GPT-5.4 mini (low reasoning). Keep the same request text, choices, grading, and task set. Give the second model extra completion headroom for its reasoning (1,200 and 3,600 tokens). Do not combine the two measures. Same overall USD 2 ceiling. Report cached identical requests as simulated repeated costs and actual unique spend separately.
