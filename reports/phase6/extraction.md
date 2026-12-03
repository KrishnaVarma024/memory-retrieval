# Phase 6: extraction with claude-haiku-5-5

The temporal suite with claude-haiku-5-5 extracting the facts instead of the written ones. 43 API calls, 32,673 input and 3,770 output tokens. Machine: macOS-26.7.4-arm64-arm-64bit, 8 CPUs.

**Suite checks passed: 57 of 58**; 58 of 58 counting a slot value worded differently, with at least half its words shared, as right.

| Facts | Strict | Lenient |
| --- | --- | --- |
| Recall (written facts found) | 95.2% | 95.2% |
| Precision (extracted facts that were written) | 93.0% | 93.0% |

Written facts: 42; extracted: 43. Strict: same slot and value; lenient: one value contains the other. Standalone facts match on half their words either way. Facts the parser repaired or dropped: 0.

| Scenario | Checks passed |
| --- | --- |
| moving city | 5 of 5 |
| restating is not repeating | 3 of 3 |
| changing back | 4 of 4 |
| late news about the past | 4 of 4 |
| future plans | 4 of 4 |
| a correction | 3 of 3 |
| two reports about the same day | 3 of 3 |
| correcting a plan, then forgetting the mistake | 5 of 5 |
| moving the same day | 3 of 3 |
| an earlier start, learned later | 3 of 3 |
| forgetting the change | 4 of 4 |
| forgetting a standalone fact | 4 of 4 |
| evidence from two turns | 3 of 3 |
| two deadlines | 3 of 3 |
| nothing to remember | 2 of 2 |
| the assistant's words aren't the user's facts | 2 of 2 |
| before we knew anything | 2 of 3 |

## Where the model differs from the written facts

| Scenario | Message | Written | Extracted |
| --- | --- | --- | --- |
| changing back | Stripe wasn't for me, I'm back at Acme now. | employer = acme | employer = acme; No longer works at Stripe. |
| forgetting a standalone fact | I've started learning the cello. | Is learning the cello | Has recently started learning the cello. |
| before we knew anything | I have a golden retriever called Maple. | pet = golden retriever called maple | pet = golden retriever named maple |

## Failed checks

| Scenario | Check | Got | Close |
| --- | --- | --- | --- |
| before we knew anything | `{"slot": "pet", "expect": "golden retriever called Maple"}` | golden retriever named maple | yes |
