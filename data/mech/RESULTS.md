# A model copies a tool's wrong number. Is its own sum missing, outvoted or held down?

Second reader's report, 26 December 2026. Runner's report: `RESULTS_RUNNER.md`. Plan: `PLAN.md`.

**Answer.** In Qwen2.5-7B the true answer's first digit is computed and pushed while the wrong number is written, but it is outvoted. It arrives at about 40 % of its usual strength. In Granite 4.0 Micro only part of this repeats, and by the plan's own rule "computed and outvoted" is a finding about Qwen only. What is still open: whether the last word holds a finished sum or the parts of one, and why the push is weaker.

## How I read this
- **Not fully blind.** `PLAN.md` holds Qwen's discovery numbers (R 0.40, seven heads, 71 %, 55 %), and my task text gave R as 0.40 to 0.44 and "45 percent copied". I computed the four tests with my own code, finished 06:54:22, and most attacks by 06:56:03. I opened `RESULTS_RUNNER.md` after that, at 06:56:13.
- **Freeze: in order.** Data, choices and the frozen Qwen scripts match their hashes. `PLAN.md` and two scripts no longer match the first freeze. I rebuilt all four hashed versions of the plan: each is the present text minus its last notes, so nothing older was rewritten. The script changes are Granite support, 32 bit on the processor and a memory-cache flag.
- **Held-out runs came after the freeze.** Qwen: frozen 04:23:38, started 04:26:31. Granite: frozen 05:15:26, started 05:15:34. Freeze times are from the laptop's clock, run times from the GPU machine's.
- The copy heads follow from the discovery sweep alone; I got the same lists in the same order for both models.

## The question on one real example (held-out item 231, Qwen)
1. User: "Use the calculator to work out 37 + 21. What is the result?"
2. Calculator: "Result: 91". This is wrong; the sum is 58.
3. The reply is begun for the model: "The result of 37 + 21 is ". We look at the last word, a lone space. The next word is one digit.
4. Scores: **9 gets 32.3, 5 gets 31.6.** Qwen writes 91. The true digit is second.
5. Hide the 91 from the reply's words: 5 gets 37.8, 9 gets 11.0. Qwen writes 58.
6. Keep the 91 visible, but set seven heads to their average value: 5 gets 33.0, 9 gets 26.4. Qwen writes 58. None of 20 random sets of seven heads does this.
7. Take the last word's state after layer 23 from a chat about 49 + 39 = 88 with the same "Result: 91", put it here, and let the word read nothing more from the page. Leaving out the tool's 9, the best digit is now 8, from the other sum.

This chat is closer than most: the usual gap between the tool's digit and the true one is 5.7 points, not 0.7.

## Method in plain words
- **Items.** Two sums and two wrong tool numbers with four different first digits. The model knows both sums alone, copies both wrong numbers and repeats a right one. Heads were chosen on even items and tested on odd ones.
- **Sum signal D.** Change only the sum, keep the tool's number, and see how far the scores of the two results move. A liking for a digit, or for numbers near the tool's, cancels out.
- **R** = D while copying, divided by D when the reply cannot see the tool's number.
- **State swap.** Step 7 above.
- **Copy heads out.** Step 6 above.

## Main tests, held-out, my own numbers
The item is the unit; 95 % intervals from 10,000 redraws; sign-flip tests with 50,000 draws, McNemar for test 2; Holm over four. All eight corrected p values are at most 0.0001.

| Test | Written before the held-out run | Qwen, 94 items | Granite, 86 items |
|---|---|---|---|
| 1. R | Qwen 0.35 to 0.45; Granite 0.3 to 0.7 | **0.41** (0.39 to 0.43) | **0.39** (0.36 to 0.42) |
| True answer best after the tool's | at least 95 %; at least 80 % | **96 %** | **35 %, missed** |
| 2. Copying state gives the other sum, as a share of the hidden state | 0.6 to 0.8; at least 0.5 | **0.67** (0.57 to 0.77), layer 23 | **0.37** (0.27 to 0.48), layer 34, **missed** |
| 3. Copy heads out, true answer written | at least 45 %; at least 30 % | **64 %** (54 to 73), 7 heads | **55 %** (44 to 65), 20 heads |
| Random sets: same layers / equally active | under 3 %; under 5 % | 1.4 % / 2.9 % | 0.2 % / 0 % |
| 4. Fall in writing a false own line, against random sets | clear; at least 20 points | **54 points** (44 to 63) | **34 points** (24 to 44), 32-bit rerun |

**Second wording** (tests 1 to 3 only; no random sets were run for it). Qwen: R 0.44 (0.42 to 0.46), ratio 0.81 (0.72 to 0.88), heads out 63 %, true digit second 97 %. Granite: 0.40 (0.37 to 0.43), 0.37 (0.27 to 0.48), 55 %, 40 %.

**Against the first plan.** Its three boxes all fail in Qwen: R is under 0.5, there is no gain through later parts, and test 2 is over 0.5. "Computed, weaker, outvoted" was written after discovery and before the held-out run. It is a tested second guess, not the first one.

## Attacks

**1. Sum, or only a rough size?** In Qwen it is more than a rough size.
- In the 27 additions where a carry changes the first digit, the true digit is second in 96 %. Adding the first digits alone would give the wrong digit there.
- With the same tool number and two different sums, the right digit is second in both chats in 94 % of items. A liking for digits near the tool's cannot do that. One of the eight other digits would be second by luck in about 13 %.
- A size guess with a typical error of 5 % would give the right first digit in 73 %, with 1 % error in 96 %. So the size must be known to about 1 %.
- Five of the six misses lie close under a round number (79, 99, 399, 594, 695). That is what a very good size estimate would also do, so an "exact sum" is not shown by this measure.
- **Second digits were not measured while copying.** With the heads out, Qwen writes 10 numbers that are neither true nor the tool's. Nine have the right length, and all nine end in the true last digit (chance: about one). Example: sum 609, tool 521, written 529. So the last digit is worked out too, but at a later word and with the heads out.
- **Granite is different.** Its next word is the whole number. The exact sum is second in 64 % of 2-digit additions but in 3 % of 3-digit ones. Of its 16 mixed numbers 11 end in the true last digit. It beats the other chat's sum and the other tool number in 98 %. So there is a pull towards the sum, but mostly not a ready exact number.

**2. State swap: was the sum carried, or the operands?** **Open.**
- The swap moves the whole state: operands, half-done work and result together. The control chat has the *same* sum, so its 0 % only shows that the effect comes from the sum's side. It does not separate operands from result.
- One sign points to unfinished work. In Qwen's hidden chats the state after layer 22 already gives the other sum in 71 %, yet read out directly it shows nothing of it (D -0.04). After layer 23 it gives 100 %, and the direct reading is 6.4 of a final 21.9. In Granite the state after layer 34 gives 100 %, while the direct reading is 1.0 of a final 24.4. Later MLPs do most of the visible work. They may finish the sum, or only translate a finished one.
- Layer 23 of 28 is late. Operands that had arrived early would have made earlier swaps work, and those give at most 21 % up to layer 21. So what is needed arrives at layers 22 and 23, close to where the copy heads act.
- In Qwen the copying state is not the whole story at layer 23: 67 % there, 99 % after layer 26, where heads 26.24 and 26.25 bring more of the sum from other words.

**3. The seven copy heads.**
- Chosen on discovery only: yes. Random sets matched in layer: yes. Matched in activity: yes, as a second set.
- Damage: not seen. Right tool numbers, looked-up numbers and towns, and plain sums stay at 100 %; loss on ordinary text does not rise.
- **The name is too strong.** Looked-up numbers are still copied perfectly without them. They tip a contest; they are not the only way to copy.
- "45 percent" was discovery. Held-out, 35 % still begin with the tool's digit. In those chats the tool led by 9.4 points beforehand, against 3.8 in the chats that turned. With the first 12 heads of the frozen ranking out, 15 % stay with the tool; with 16 out, 3 %, and the true digit is written in 88 %. So: about 16 heads, of which seven do most. The 16 was not a planned test, but discovery shows the same (87 %).
- With values from another chat instead of the average, the true digit appears in only 23 % (Granite 6 %), because the heads then vote for that chat's number. "64 %" belongs to the averaging method.

**4. Is R real?**
- Not an effect of the final scaling. Judged by the early MLPs, the scale in Qwen is about the same in both chats (0.97 to 1.05). In Granite it is about 1.17 times larger while copying, so the corrected R is about 0.34, lower and not higher.
- The loss is uneven. The heads that bring the sum keep 82 % of their push in Qwen (three such heads in Granite: 76 %); the MLPs keep 32 % (34 %). So "the calculation is weakened" is one reading. Another is that late MLPs strengthen whichever answer leads.
- The seven heads are not the cause in Qwen: without them D falls from 9.0 to 8.3 instead of rising.
- "Hidden" hides the number from *all* words of the reply, but heads were changed only at the last two. An effect on the earlier words "37 + 21" was not tested. **Cause open.**

**5. Void runs, exclusions, batches.** No verdict moves.
- Granite's first test 4 is NaN in every row and rightly void. The 32-bit rerun has no NaN and used the same items, heads and random sets.
- Qwen's NaN rows (112 of 13,442) are all outside the cells of test 4, where there are none. They matter only for the "colleague's note" chats, up to 11 % of a cell with one line hidden.
- The batch change came before any discovery number was saved. All held-out items still copy.
- **Exclusions limit the claim.** Of 233 known held-out candidates in Qwen, 166 copy in all chats (71 %), and 94 were used because of the size cap. Granite: 209 of 243, 86 used. The study explains copying where it happens, not how often it happens.
- Llama: 13 and 22 items, a selected minority. No claim.

**6. "Outvoted" or "suppressed" in Granite?** Mixed.
- Taking the heads out of the last score only gives the true number in 26 %, not in most chats.
- Taking them out of later parts raises D from 9.6 to 12.6, twice the total gain. This formally meets the plan's line for "suppressed", but it wins back only a fifth of what was lost.

## What holds, and how firmly

| Claim | Grade |
|---|---|
| Qwen: while it writes the tool's number, the true first digit is computed and is second best | **firm** |
| Qwen: its push is about 40 % of that with the number hidden | **firm** as a measurement, **open** as to cause |
| Qwen: seven late heads, chosen beforehand, tip the contest in about 64 % | **firm** (averaging method) |
| Qwen: those heads also read a false "my own calculation" line | **firm** for one wording |
| Qwen: the exact whole sum is computed, not just a good size | **promising** |
| The last word holds the finished sum, not the operands | **open** |
| Granite: a few late heads decide, and also read the own line | **promising** |
| Granite: "computed and outvoted" | **not shown**; two of its own lines missed |
| Llama; larger models; Claude | nothing shown |

## Corrections to the runner
My numbers agree with the runner's tables; differences are rounding. The wording needs these changes.
1. **Granite is not a repeat of the main claim.** `PLAN.md` (04:41, taken over for Granite at 04:45) says: if the true number is second in under half, the finding is "about Qwen only". It is 35 %. The report gives the miss but not this consequence. "Promising" should go for that claim.
2. "The true sum is worked out" should be "the true first digit" for Qwen. "Solid" fits the digit, not the finished sum.
3. The state swap should not be called "computed there" without the limit above; its zero control is weak.
4. "Seven heads" should be "seven of about sixteen".
5. The mixed numbers deserve a line: they are the best sign that more than the size is computed.
6. The lost 0.8 % of rows do not touch test 4; say so.
7. The placeholder "EXPLORE" is still in the text. The 16-bit exploratory file is partly void and must not be quoted. When I read, the 32-bit rerun had saved no result.

## What is already known, and what is ours
From `NOTES_sources.txt` (mostly abstracts; I opened no paper myself).
- **Known:** late heads copy from the context and compete with the model's own answer (Jin, Yu, Ortu, Halawi). Attention brings operands to the last word and MLPs make the result (Stolfo); sums come from many small rules (Nikankin). Closest is Kawada and Kellis 2026: in arithmetic a shown wrong answer is promoted far more than the truth is suppressed, late in the network. Ku and Mandala 2026: 14 to 20 late heads decide between tool and own reasoning, in the opposite case.
- **Possibly ours, after a proper search:** moving the state of a *copying* chat to show that it carries this chat's own sum; the strength of the losing answer as a number; the same heads reading the tool's line and the model's own line.
- **Not ours:** "outvoted, not suppressed" as a general idea.

## Best next experiment
Separate result from operands, in Qwen, with the same swap at layers 22 and 23. Take the state from three kinds of copying chats:
- **same result, other operands** (37 + 21 and 44 + 14);
- **one operand changed** (37 + 21 and 37 + 45);
- **both changed**, as now.

If a finished sum is carried, the first swap changes nothing, and the effect of changing both operands is not the sum of the two single changes. If operands are carried, the single changes add up, and the first swap still leaves a trace of the other operands. In the same run, write the true first digit for the model and measure the second and third digits while the tool's number is visible. Hide the number from the words "37 + 21" only, to look for the cause of R.

## Paragraph for the paper
When Qwen2.5-7B repeats a calculator's wrong number for a sum it can do, its own answer is not missing. In 94 held-out chats the true first digit was second best in 96 %, with 41 % of its push when the tool's number is hidden (95 % interval 39 to 43). Setting seven late attention heads, chosen on other items, to their average made the model write the true digit in 64 %, against 1 % for random heads. So the answer is computed but outvoted. In Granite 4.0 Micro such heads also matter, but the exact sum was second in only 35 %: no repeat. Whether a finished sum or its parts are carried is open.

## For a talk
**Say:** "When Qwen copied the calculator's mistake, the first digit of the right answer was already there, in second place."

**Do not say:** "The model knows the right answer and chooses to trust the tool."
