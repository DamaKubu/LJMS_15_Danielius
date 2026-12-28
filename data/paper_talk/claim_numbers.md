# Numbers in claim.tex and where they come from

> Version of 28 December 2026, "Three small experiments" (claim.tex), rewritten to follow the talk: Section 2 asking (the game with the password), Section 3 the wrong calculator, Section 4 dog and perro, Section 5 what we do not know, Appendix A the rotation between two models, Appendix B with Table 1, "Details of the experiments". Figures 1 and 3 are sketches, Figure 2 is reliance on the calculator, Figure 4 is translation by layer. The paper now states only a few numbers; the other rows below (number words, agreement of 14 networks, attention heads, Gemma, Pythia, single layers) are measurements that are no longer in the text, and the words "check (a)", "check (b)", "hidden", "missing", "Table 2" and the section numbers inside the tables refer to earlier drafts. No number changed in this version.

Recomputed on 28 December 2026 with `python3 claim_check.py` (reads only; paths below are relative to `results/deep/`). "Recomputed" gives the value from the json or npz file before rounding. Figures: `python3 claim_figures.py`.

## Translation (Section 4; Table 1, rows "Translation"; Figure 4)

| In the text | Recomputed | Source |
|---|---|---|
| 31 % plain test, Qwen2.5 1.5B, Spanish | 30.9 | second_reader/lang_q1.5B.json, main, none.all (500 divisions) |
| 79 % after the language direction is removed | 78.6 | same, pc1.all |
| 87 % among Spanish candidates, nothing removed | 86.8 | same, none.other |
| "changes its rate by one point" | 86.8 -> 88.3 | same, pc1.other |
| random direction 31 % ("changes nothing") | 30.9 / 31.1 | same, rand_whole.all / rand_span.all |
| 119 other words, 120 words, 60 + 60 pairs, ten groups, eight sentences, depth 0.45 | - | shapes/RESULTS_languages.md, method |
| layer 13 of 28; 500 divisions | - | second_reader/RESULTS.md |
| direction = difference of language means, cosine above 0.99 | 0.996 | second_reader/lang_q1.5B.json, cos_pc1_mean |
| part (a) above 80 % through the middle layers | layers 4 to 21 | same file, key layers |
| plain test 67 % after layer 6 | 66.5 | same |
| "first layers part (a) fails" | 30, 35, 43 % at layers 0, 1, 2 | same |
| 14 models, 11 languages, 154 cells, 132 with a shared map | 154, 132 | shapes/runs/langs/*.json (Qwen2.5 0.5B left out, as in shapes/RESULTS_languages.md) |
| 132 cells: plain 17, (a) 68, (b) 54, random 17 | 16.9, 67.5, 54.5 (54.497), 16.9 | same; shapes/RESULTS_languages.md gives 17, 68, 54, 17 |
| part (a) rises from 68 to 78 % on removal (limits) | 67.5 -> 77.8 | same |
| rank correlation 0.93 over 154 cells | 0.926 | same; **computed for this draft, one program, not second-checked** |
| largest excess over the bound outside Gemma 3 4B: 4 points | 4.2 | same; new |
| 8 of 11 cells of Gemma 3 4B above the bound | 8 | same; new |
| Gemma 3 4B Spanish: part (a) 34 % before, 86 % after (limits) | 34.0, 85.8 | shapes/runs/langs/gemma3-4b.json |
| nine transformers, two state space, three mixed | - | shapes/RESULTS_languages.md (87, 18 and 27 cells of 11) |
| number word and digits: 3, 100, 100, random 17 | 2.7, 100.0, 100.0, 17.1 | notation/result.json, Qwen1.5B, 72 pairs |
| four of the 14 models are one family | - | shapes/RESULTS_languages.md |

## Rotation and agreement of models (Appendix A; Table 1, row "Rotation")

| In the text | Recomputed | Source |
|---|---|---|
| seven other trained models: agreement 0.76 to 0.85 | 0.761 to 0.850 | recomputed from one_map/conv_*.npz and points.npz at depth 0.45; equal to one_map/judge.json, plain |
| Gemma 3 4B and 12B: 0.24 and 0.30 | 0.245, 0.296 | same |
| with five largest coordinates removed: 0.80 and 0.83 | 0.795, 0.829 | same; judge.json, drop |
| other trained models change by less than 0.03 | at most 0.027 | same |
| five untrained networks: within 0.02 of zero, both ways; mean 0.00 | -0.016 to 0.007 | same |
| one coordinate holds 82 % of the variance in Gemma 3 4B | 0.818 (coordinate 443) | one_map/points.npz; one_map/recheck.md |
| rotation test with Gemma 28 to 53 % | 28.3 to 53.2 (my 10 divisions) | one_map/RESULTS.md, recheck.md (30 to 52 with 50 divisions) |
| with the largest coordinate removed at least 88 % | 89.7 to 98.8 (my 10 divisions) | one_map/recheck.md: 88 to 100 |
| among the 13 other models the same | 87.8 to 100 | one_map/RESULTS.md: 88 to 100 |
| 13 other models, nine outside models, 120 words | - | one_map/judge.py, RESULTS.md |
| Pythia near zero at steps 0 and 64, both ways | -0.002 to 0.024 | one_map/judge_pythia.json (one training run per size) |
| Figure 3b end values | 0.70, 0.78, 0.79 | same |

Not planned in advance: one_map/RESULTS.md calls the rotation analysis exploratory. The converge predictions (P4) named "a few huge coordinates" as one of two possibilities before the run.

## Sum (Section 3; Table 1, rows "Reliance" and "Trace"; Figure 2)

| In the text | Recomputed | Source |
|---|---|---|
| 61 for 26 + 45; 71 | - | drill/which_layers/RESULTS.md (the chat) |
| correct first digit best after the tool's: 96 % of 94 items | 95.7, n 94 | mech/runs/q7/test_main.npz (ST rest); mech/RESULTS.md |
| seven heads replaced: correct first digit written in 64 % | 63.8 | same (ST_both top) |
| random sets of seven heads: 1 % ("almost never") | 1.38 | mech/runs/q7/test_sets.npz |
| Granite 4.0 Micro: 35 % of 86; heads 55 %; random 0 | 34.9, n 86; 54.7; 0.23 | mech/runs/granite/*.npz (20 heads there, see mech/RESULTS.md) |
| chance about 13 % | - | mech/RESULTS.md |
| plain test 0 (selected) | tool's digit on top in 100 % | same files |
| 149 of 150 with layers 22 to 25 blocked | 149, start layer 22 | drill/which_layers/runs/q7_tool.json |
| "four early layers almost never" | at most 2 of 150 before layer 16 | same |
| 150 items; layers counted from 0; 28 layers | - | drill/which_layers/RESULTS.md |
| empty tool response had the same effect (limits) | - | the log of an earlier study, not in this repository, as in paper.tex |
| linear reader also for problems the model cannot solve | - | know_say_act/stats/exp1b.txt, README.md, as in paper.tex |

## Not found (Section 5; Table 1, row "Lithuanian")

| In the text | Recomputed | Source |
|---|---|---|
| Qwen2.5 0.5B Lithuanian: plain 1, (a) 5, (b) 0, random 1 | 0.6, 4.7, 0.4, 0.6 | shapes/runs/langs/qwen2.5-0.5b.json |
| translates 1 % on request | 0.8 | why_lt/qwen2.5-0.5B.json |
| same model, Spanish: 25 % before, 65 % after | 24.6, 65.0 | shapes/runs/langs/qwen2.5-0.5b.json; second_reader/RESULTS.md 25, 65 |
| Llama 3.1 8B Lithuanian: plain 0, (a) 34, (b) 12, random 0 | 0.3, 33.9, 11.7, 0.3 | shapes/runs/langs/llama3.1-8b.json |
| translates 80 % on request | 80.0 | why_lt/llama3.1-8b.json |
| five models translate 1 to 86 % | 0.8, 16.7, 50.0, 80.0, 85.8 | why_lt/*.json (one program) |
| rate among Lithuanian candidates after removal rises with it | 5.0, 12.5, 34.6, 44.9, 49.0 | same |
| Lithuanian sentence: 49 % after removal | 49.3 | why_lt/llama3.1-8b.context.json |

A point that does not fit and is in the paper: before removal, part (a) for Lithuanian in Gemma 3 4B is 13 %, below Llama's 34 %, although Gemma translates more. This is the large coordinate again (limits, "the two parts can disagree").

## Additions for the version with worked examples and an appendix

Main text now states few measured numbers (Table 2, 0.93, 82 %, 96 %, and 0.16 quoted from Huh and others); the rest is in Appendix A and is covered by the tables above. Further items:

| In the text | Recomputed | Source |
|---|---|---|
| "about a third ... about four fifths" (Section 3) | 30.9, 78.6 | second_reader/lang_q1.5B.json |
| "part (a) holds for a third of them and the plain test after removal for an eighth" (Section 6) | 33.9, 11.7 | shapes/runs/langs/llama3.1-8b.json |
| "over all models part (a) rises by about ten points" (limits) | 67.5 -> 77.8 | shapes/runs/langs/*.json |
| Appendix: plain test 21 % after layer 19; after removal 72 to 79 % in layers 5 to 22; part (a) 30 to 43 % in layers 0 to 2 | 21.0; 71.7 to 79.1; 30.3, 34.5, 42.7 | second_reader/lang_q1.5B.json, layers |
| Appendix: wrong pairs "almost the same" | 78 against 79 | second_reader/RESULTS.md |
| Appendix: second program 17 and 55 % | - | langs_check/RESULTS.md |
| Appendix: map fitted on shuffled words 2 % | - | one_map/RESULTS.md |
| Appendix: other words blocked: none; 255 of 260; off by 7 to 14 % | 0; 255, 260 | drill/which_layers/summary.json, runs/q7_items.json, RESULTS.md |
| Appendix: tool's digit still written in 35 % with heads replaced | 35.1 | mech/runs/q7/test_main.npz |
| Appendix: Granite random sets below 1 %, 20 heads | 0.23 | mech/runs/granite/test_sets.npz, mech/RESULTS.md |
| Appendix: Llama Lithuanian 12 % and 49 % by sentence | 11.6, 49.3 | why_lt/llama3.1-8b.context.json |

## Invented numbers (illustrations, marked as such in the text)

| Where | Numbers | Check |
|---|---|---|
| Table 1 | dog (0, +1), cat (1.5, +1), perro (0.5, -1), gato (2, -1), šuo (3, -1); distances 1.5, 2.1, 2.8, 3.6 and 1.5, 0.5, 2, 3 | Euclidean distances, computed: 1.5, 2.06, 2.83, 3.61 |
| Section 4 | dog (3, 1, 0), cat (-3, 0.9, 0.1), car (3, 0, 1); cosines -0.82, 0.90; without the first coordinate 0.99, 0 | computed: -0.817, 0.900, 0.994, 0 |
| Section 5 | scores 9, 4, below 1 | none needed |
