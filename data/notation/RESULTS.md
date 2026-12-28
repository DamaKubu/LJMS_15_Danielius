# Forget the way of writing (27 Dec 2026)
First found by the self-running lab (Qwen4 investigating Qwen2.5), then checked here with separate code and new lists (`run.py`, `result.json`). Qwen2.5 0.5B / 1.5B, 200 random halves, direction = mean of one notation minus mean of the other, from the other half only. Hit: nearest of all left-out items of both notations is the partner.

| | before | after | random direction | other notation only, before |
|---|---|---|---|---|
| twenty-one / 21 (72 pairs) | 0 / 3 | 96 / 100 | 8 / 17 | 100 / 100 |
| water / H2O (36) | 22 / 36 | 52 / 70 | 23 / 39 | 85 / 92 |
| 21 / XXI (39) | 0 / 0 | 30 / 58 | 1 / 1 | 77 / 91 |
| Monday / Mon (34) | 43 / 38 | 71 / 70 | 45 / 40 | 95 / 97 |

Same mechanism as language: the match is mostly there, the notation stands in front of it. Limits: one model family, two sizes, one depth, my lists.
