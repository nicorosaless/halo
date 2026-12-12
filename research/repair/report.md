# Clean repair pilot

10 tasks. A success is an applicable edit that passes a focused regression probe. These checks cover a behavior from the upstream change. They do not run the full project suite. The task sample is selected for executable tests and is too small to rank the scouts.

All arms use two model calls, the same search index, four file slots and a fixed character allowance. Only the optional location hints change. The editor sees public issue text and source excerpts. Tests and upstream edits stay hidden. The scouts ran earlier on clean issues at seed 0. See [protocol](PROTOCOL.md) for the selection rule and the reason for adding the second editor.

## openai/gpt-5.4-mini

| Arm | All files selected | Applicable | Passed | Wins / losses vs solo | Editor tokens | Scout tokens | API seconds | USD / attempt | USD / pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| solo | 5 | 10 | 5 | 0 / 0 | 7992 | 0 | 4.8 | 0.0090 | 0.0180 |
| qbase | 7 | 8 | 4 | 0 / 1 | 8006 | 26566 | 4.8 | 0.0133 | 0.0333 |
| qtuned | 7 | 8 | 4 | 0 / 1 | 7905 | 19072 | 4.4 | 0.0128 | 0.0320 |
| mbase | 7 | 9 | 4 | 1 / 2 | 7925 | 13336 | 3.8 | 0.0119 | 0.0298 |
| mtuned | 7 | 8 | 3 | 0 / 2 | 7913 | 23689 | 3.9 | 0.0142 | 0.0475 |

| Issue | solo | qbase | qtuned | mbase | mtuned |
|---|---|---|---|---|---|
| `EveryInc__compound-engineering-plugin-2105` | pass | pass | pass | pass | pass |
| `UKGovernmentBEIS__inspect_ai-7011` | pass | no applicable edit | no applicable edit | failed probe | no applicable edit |
| `UKGovernmentBEIS__inspect_ai-7025` | pass | pass | pass | pass | pass |
| `bdfinst__agentic-dev-team-2479` | failed probe | failed probe | failed probe | failed probe | failed probe |
| `chekusu__yobiru-123` | failed probe | failed probe | failed probe | failed probe | failed probe |
| `gramps-project__gramps-web-1725` | failed probe | no applicable edit | no applicable edit | no applicable edit | failed probe |
| `igrigorik__videospeed-1669` | failed probe | failed probe | failed probe | pass | failed probe |
| `open-gsd__gsd-core-7033` | failed probe | failed probe | failed probe | failed probe | failed probe |
| `porsager__postgres-1318` | pass | pass | pass | pass | pass |
| `ray-project__raydp-495` | pass | pass | pass | failed probe | no applicable edit |

## qwen/qwen3-coder-next

| Arm | All files selected | Applicable | Passed | Wins / losses vs solo | Editor tokens | Scout tokens | API seconds | USD / attempt | USD / pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| solo | 6 | 2 | 0 | 0 / 0 | 7753 | 0 | 9.7 | 0.0014 | undefined |
| qbase | 7 | 2 | 1 | 1 / 0 | 8229 | 26566 | 12.0 | 0.0062 | 0.0619 |
| qtuned | 8 | 2 | 0 | 0 / 0 | 7832 | 19072 | 10.4 | 0.0058 | undefined |
| mbase | 7 | 2 | 1 | 1 / 0 | 8238 | 13336 | 11.4 | 0.0053 | 0.0530 |
| mtuned | 7 | 2 | 0 | 0 / 0 | 8282 | 23689 | 11.5 | 0.0076 | undefined |

| Issue | solo | qbase | qtuned | mbase | mtuned |
|---|---|---|---|---|---|
| `EveryInc__compound-engineering-plugin-2105` | no applicable edit | pass | no applicable edit | no applicable edit | no applicable edit |
| `UKGovernmentBEIS__inspect_ai-7011` | no applicable edit | no applicable edit | no applicable edit | no applicable edit | no applicable edit |
| `UKGovernmentBEIS__inspect_ai-7025` | no applicable edit | no applicable edit | no applicable edit | pass | no applicable edit |
| `bdfinst__agentic-dev-team-2479` | no applicable edit | no applicable edit | no applicable edit | no applicable edit | no applicable edit |
| `chekusu__yobiru-123` | no applicable edit | no applicable edit | no applicable edit | no applicable edit | no applicable edit |
| `gramps-project__gramps-web-1725` | failed probe | no applicable edit | failed probe | no applicable edit | no applicable edit |
| `igrigorik__videospeed-1669` | failed probe | failed probe | failed probe | failed probe | failed probe |
| `open-gsd__gsd-core-7033` | no applicable edit | no applicable edit | no applicable edit | no applicable edit | no applicable edit |
| `porsager__postgres-1318` | no applicable edit | no applicable edit | no applicable edit | no applicable edit | no applicable edit |
| `ray-project__raydp-495` | no applicable edit | no applicable edit | no applicable edit | no applicable edit | failed probe |

## Reading the numbers

Solo uses lexical search. qbase and qtuned add Qwen3.5 9B hints, mbase and mtuned add Ministral 3 8B hints. The all-files column counts shortlists containing every upstream source path. An applicable edit can still be incorrect. The editor and scout token columns are means for different tokenizers. API seconds measure both editor requests, excluding Docker, retrieval and the scout. Identical request bodies reuse their first response, time and price in the comparison. Provider routing and sampling may vary.

The cost estimate charges each attempt for its two editor calls plus a share of the seed-0 scout batch, if used. That share uses measured eval time over both passes divided by episode count at the H200 list price of $4.99/h. It is an amortized estimate, not interactive latency or a bill. USD per pass divides the cost of all attempts by successful repairs.

Unique editor requests in this experiment cost $0.4451 across 180 recorded calls. The experiment repeats no identical API call. No additional scout GPU run was required.
