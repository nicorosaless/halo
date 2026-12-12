# Does a short handoff show the reader where the patch lands?

A scout can identify the right file yet cite an unrelated section. For each of 198 clean issues we reconstructed the reader’s context from the original repository, kept the citations in order, and checked where the upstream patch changed that revision. See the [fixed protocol](PROTOCOL.md).

At 200 lines, both tuned scouts more often show a relevant location in **at least one** file. The stricter question is whether every required file is represented. The intervals for that change include zero for both models. Context length is a cap, so many handoffs are shorter. A line hit is evidence about navigation only. It does not show that the recipient can fix the issue.

| Scout | Cap | Reached | Base | Tuned | Change in points [95% CI] |
|---|---:|---|---:|---:|---:|
| Qwen | 80 | Every file | 31.8% | 34.2% | +2.4 [-0.3, +5.2] |
| Qwen | 80 | At least one | 55.2% | 61.1% | +5.9 [+2.2, +9.9] |
| Qwen | 200 | Every file | 33.2% | 35.0% | +1.9 [-0.7, +4.5] |
| Qwen | 200 | At least one | 56.2% | 62.0% | +5.7 [+2.0, +9.6] |
| Qwen | 500 | Every file | 33.2% | 35.0% | +1.9 [-0.7, +4.5] |
| Qwen | 500 | At least one | 56.2% | 62.5% | +6.2 [+2.5, +10.1] |
| Ministral | 80 | Every file | 24.6% | 27.9% | +3.4 [+0.2, +6.7] |
| Ministral | 80 | At least one | 44.6% | 50.3% | +5.7 [+1.5, +9.9] |
| Ministral | 200 | Every file | 26.4% | 29.0% | +2.5 [-0.8, +5.7] |
| Ministral | 200 | At least one | 47.3% | 53.7% | +6.4 [+2.0, +10.6] |
| Ministral | 500 | Every file | 26.8% | 29.0% | +2.2 [-1.0, +5.4] |
| Ministral | 500 | At least one | 48.7% | 54.2% | +5.6 [+1.3, +9.8] |

The unit of analysis is a task, with all three seeds kept together. Intervals use 10,000 paired task bootstrap resamples. Intervals are pointwise, with no adjustment for multiple comparisons. This was an exploratory analysis of previously evaluated tasks. The annotated pre-patch ranges approximate useful context. For example, an insertion may be represented by an adjacent line. A citation may still be useful even if the patch is elsewhere.
