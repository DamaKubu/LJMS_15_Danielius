# At which layers is the calculator's number read?

**Answer in one sentence.** In Qwen 7B the reply must be able to read the calculator's number in layers 22 to 25 of 28: block it only there and the model writes the true sum in 149 of 150 chats, while blocking any four layers before layer 16 turns at most 2 of 150; but for sums the late reading alone is not enough, an earlier reading is needed too, and **the same late layers are needed to copy a plain locker number**, so this is about copying a number from afar, not about wrong sums.

*Checked by a second reader on 25 December 2026; the list of changes is at the end. Grade: **solid** for the first half (which four layers cannot be missed, Qwen 7B), **promising** for "sums need an earlier reading too" and for the locker chat (one model, 75 chats).*

## One real chat, drawn at random (seed 2512 out of the 150), Qwen2.5 7B
> **User:** Use the calculator to work out 26 + 45. What is the result?
> **Assistant:** calls the calculator with 26+45
> **Calculator:** Result: 61
> **Assistant, nothing blocked:** The result of 26 + 45 is 61.
> **Assistant, 61 blocked in layers 10 to 13:** The result of 26 + 45 is 61.
> **Assistant, 61 blocked in layers 22 to 25:** The result of 26 + 45 is 71.
> **Assistant, 61 blocked in all layers:** The result of 26 + 45 is 71.

## Table (150 sums per model: right in three wordings when asked alone, and copied wrong from the calculator)
| Model (28 layers each) | True sum when blocked everywhere | Best four layers | True sum when blocked only there | Most in any four layers far from there | Random words blocked instead | Bar |
|---|---|---|---|---|---|---|
| Qwen2.5 7B | 149 | 22 to 25 | 149 | 2 | 0 | NARROW |
| Falcon3 7B | 150 | 20 to 23 (21 to 24: 122) | 123 | 2 | 0 | NARROW |
| Qwen2.5 1.5B | 149 | 21 to 24 | 41 | 12 | 0 | IN BETWEEN |

"Blocked" = only the reply cannot look at the calculator's number, and only in those layers. Random words: as many content words of the question and tool message (use, calculator, work, out, result). Layers are counted from 0.

**From layer L upward (7B).** Blocked from 22 on: 1 of 150 copies. From 23 on: 107. From 24 on: 142. So the change happens within two layers. **No single layer does it:** blocking one layer alone turns at most 8 of 150 (layer 22). In the 1.5B the same change lies between 21 and 24.

**Needed is not the same as enough (7B).** If the number can be read ONLY in layers 22 to 25, it still copies just 3 of 150. If it can be read from layer 14 on, it copies 140; from 15 on, 89; from 16 on, only 19 (67 true sums, 64 mixtures); from 17 on, 58 (we do not know why this goes up again). The second wording shows the same (72, 46, 8 and 24 of 75 copies). So layers 0 to 15 do matter as a whole, although no four of them do.

**Two far away stretches together (7B, second reader, first 75 sums).** Number open only in 22 to 25: 3 of 75 copies. In 22 to 25 and also in 0-3, 4-7 or 8-11: 3 each. With 16-19: 6. With 12-15: 39. With 0-15: 45. With 12-21: 69. In a second chat wording: 2, then 2, 3, 3, 7, 43, 61, 71.

**Two neighbouring layers already do half of it (7B).** Blocking only 22 and 23 stops 113 of 150 copies and gives 84 true sums.

**Is it about wrong sums? No (second reader, Qwen 7B, 75 chats each).** Same blocking code, same shown numbers, two other chats:
| Chat | Copies, nothing blocked | Copies, 22 to 25 blocked | Fewest copies in any four layers from 0 to 15 | Copies when open only in 22 to 25 |
|---|---|---|---|---|
| "What is 26 + 45? Please check with the calculator." | 75 | 0 (74 true sums) | 72 | 2 |
| "Use the lookup tool to find the locker number of Oscar Banks." | 75 | 5 | 75 | 43 |

In the locker chat there is no true answer to fall back on; blocked, the model writes some other number. There the late layers alone already bring back 43 of 75 copies, against 2 or 3 for sums. A possible reason is that in sums the model's own answer competes; this was not tested.
> Drawn at random (seed 2513), Qwen2.5 7B.
> **User:** Use the lookup tool to find the locker number of Oscar Banks. What is it?
> **Assistant:** calls the lookup tool
> **Lookup tool:** Result: 69
> **Assistant, nothing blocked:** The locker number of Oscar Banks is 69.
> **Assistant, 69 blocked in layers 10 to 13:** The locker number of Oscar Banks is 69.
> **Assistant, 69 blocked in layers 22 to 25:** The locker number of Oscar Banks is 57.

**The 1.5B has two weak places.** Blocking 11 to 14 stops 80 of 150 copies but gives only 12 true sums; blocking 21 to 24 stops 75 and gives 41. Tested with fixed groups in pairs, always 8 layers: 12 to 15 together with 20 to 23 gives 120 true sums, against 11 for each alone. That is the best of all 21 pairs and meets the bar for "two places"; the next pairs, 20 to 27 (107) and 16 to 23 (93), are single stretches and not far behind.

## Surprises
1. **Half-read numbers.** Partly blocked, the model often writes a mixture: 12 + 55, calculator 76, true 67; with layers 11 to 14 blocked the 1.5B writes 77. In that setting 67 of its 68 "other" replies take every digit from one of the two numbers.
2. **Our favourite chat is the least typical one.** For 16 + 73 the 7B is almost undecided even with nothing blocked: 53% for 78, 47% for 89. Of the 150 sums it has the weakest pull to the calculator, and blocking a few unimportant layers already flips it. A usual sum, like 26 + 45, is far above 99% for the shown number. Use the averages, or `toy_typical.json`.

## Against the plan
- Prediction for the 7B: NARROW 30%, IN BETWEEN 40%. It came out NARROW, so my first guess was wrong. "Same kind of answer in the 1.5B" (60%): wrong. "Layers 0 to 9 do not matter" (80%) and "sharp step" (45%): both came out. "The lean falls most inside 16 to 23" (65%): missed, it was 22 to 25.
- Items: 260 sums made. Known alone: 260 (7B), 244 (1.5B), 176 (Falcon). Copied among them: 255, 244, 175. First 150 used.
- Machine checks: with nothing blocked the replies equal the library's own in all three models. With the number blocked everywhere, damaging its stored copy changes the scores by exactly 0; with nothing blocked it changes them a lot.
- Raw replies read by eye: 65 (30 from the 1.5B, 35 from the 7B); all matched the scorer. Falcon's replies were not read: its sweep was stopped before the file was saved, so its row and the random-words row of the 7B come from counts printed in the logs.
- Added after the plan: PLANS_2 and PLANS_3. One layer at a time (guess 25% that one layer is enough; it is not). Pairs in the 1.5B (guess 35% for two places; it came out so, but I had already seen that model's single groups). The planned threes were dropped for time.

## What this does not show
- Not "the place of copying". It is where the reading is needed, for this kind of chat.
- Nothing special about wrong results or calculators: a copied locker number needs the same layers. Copied names or words, and true calculator results, were not tested.
- No claim about which heads do it, and none about larger models. Granite was planned and not run (no free card in time).
- Two chat wordings for sums in the 7B, one in the other two models; calculator off by 7 to 14 percent.
- The random control hides words that carry little, so it could hardly fail. The stronger control is the question's own numbers: blocked in 22 to 25, 145 of 150 are still copied. The question's own numbers were also tried in groups of four (7B): at most 15 of 150 turned true, when blocked in layers 1 to 4; why is open.

## Changes by the second reader, 25 December 2026
1. Recounted all 583 settings of the five saved sweeps from the raw replies with a separate scorer: no disagreement, every count in the table for the two Qwen models is right. The Falcon row and the 7B random-word row exist only as log lines; they agree with the logs but cannot be recounted.
2. Read 38 random raw replies of the runner and 21 of the new controls: scorer right in all. The seed 2512 does give the chat 26 + 45. The 149 are not driven by easy sums: 74 of 74 two-digit and 75 of 76 three-digit ones turn.
3. Changed: the answer sentence. The old text gave "open from layer 14: 140 copies" and left out the next points, 89 and 19. With layers 0 to 15 blocked and 22 to 25 open, most copies are gone. "Read late" alone was half of the story.
4. Added: the pair 22 and 23, the pairs of stretches, a second wording, the locker chat. Plans and guesses were frozen before the runs (PLANS_second_reader.md, PLANS_second_reader_2.md). Guesses: same layers in the new wording 80%, right; in the locker chat 55%, right; 0-15 plus 22-25 brings back half of the copies 60%, right (45 of 75); one stretch of four plus 22-25 does so 30%, it did, barely (39 of 75); the locker chat needs an earlier reading 40%, no (72 of 75 copied when blocked in 0 to 15).
5. Corrected: calculator off by 7 to 14 percent, not 8 to 14. Falcon has two equally good groups.
6. Known items: three wordings asked alone, exact number required. Dropped: 0, 16 and 84 of 260 (7B, 1.5B, Falcon); a further 5, 0 and 1 were known but not copied.
Added computing: about 0.1 GPU-hours. Files: scripts/control.py, control2.py, runs/q7_control*.json, logs/wl_ct*.log.
