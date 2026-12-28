# Second reader: forget the language, 14 models x 11 languages (27 Dec 2026)

**Verdict: the table holds; the label "first look" can go.** One statement needs a correction: Granite4-micro does not fail by nature. It fails only when a start token is put in front of the text, which its own tokenizer does not do.

## Method
- Own code for states (`extract_states.py`: no padding, texts of equal length together, hook on the layer) and for analysis (`measure.py`, `count.py`). Reused: the word lists, the eight sentence starts, and from `engines.py` (not `setup.py`, which has no paths) the model paths, the config fixes for Falcon-H1, xLSTM and OLMo2, and the Zamba2 and xLSTM loading patches.
- 200 new divisions, 6 of the 12 words of each group to fit. Read after layer round(0.45 n), last token, mean over 8 sentence starts.
- Two ways to start a text. **A**: a start token always in front if the tokenizer has one (this is what the first look did). **B**: the tokenizer's own default. They differ for Granite4-micro, Granite4-h-micro, OLMo2, xLSTM, Falcon3-Mamba and Falcon-H1.
- My numbers were computed for 13 models before the first look JSON was opened; its summary (RESULTS_languages.md) had been read before.
- With A, my states agree with the stored ones: median cosine at least 0.9996 in every model.

## First look and mine
| | first look | mine, A (same start) | mine, B (tokenizer default) | verdict |
|---|---|---|---|---|
| cells that replicate / testable | 101 / 132 | 103 / 131 | 108 / 135 | holds |
| hit rate before -> after | 17 -> 54 % | 17 -> 55 % | 17 -> 55 % | holds |
| random direction | 17 % | 17 % (20 % if drawn with the weight of the words) | 20 % (weighted) | holds |
| difference of the two means instead of u | 55 % | 55 % | 55 % | holds |
| other language only, before -> after | 69 -> 78 % | 68 -> 78 % | 68 -> 79 % | holds; 68 with centring, 69 is without |
| without look-alike spellings | 15 -> 53 % | 15 -> 53 % | 15 -> 54 % | holds |
| Spanish | 13 of 14 | 13 of 14 | **14 of 14** | holds; exception explained |
| Latvian, Lithuanian | 0, 0 of 14 | 0, 0 | 0, 0 | holds |
| Finnish | 2 of 14 | 2 (Llama3.1, Gemma3) | 2 (the same) | holds |

On the first look's own 132 cells my means (A) are 16.6 -> 54.2 %; the mean gap per cell after forgetting is 1.2 points, the largest 5.6. The 69 % of the first look (other language only, before) is for states without centring; with centring, as in all other rows, the first look also has 68 %.

Resampling the words within groups (direction not refitted): A 100-107 cells replicate, share 75-80 %; before 15-18 %, after 52-56 %. Single divisions: 96-106 cells.

## Attempts to break it
- **Bars moved** (A): gain 10 / 15 / 20 / 25 points gives 106 / 103 / 102 / 97 cells. Map bar 20 / 25 / 30 % gives 141 / 131 / 130 testable cells, the same 103 replicate.
- **Near a bar** (A): 16 of 154 cells lie within 5 points of the bar that decides them; 7 of them replicate: Falcon3-Mamba Arabic, Zamba2 Polish, Granite4-micro Chinese, Qwen2.5 3B Japanese, Gemma3 Russian, Chinese, Japanese. If all seven fell: 96 of 131, still above two thirds.
- **The two cells more than the first look** are Granite4-micro Chinese (25.2 %, bar 25) and Gemma3 Japanese (0.2 points over the random bar): chance, not news.
- **Eight new sentence starts**: 107 of 133 (A), 109 of 134 (B). **Other depths** 0.3, 0.4, 0.5, 0.6: A 97-109, B 102-113 cells.
- **Look-alikes** (edit similarity at least 0.5, accents off: 37 German, 21 French, 16 Spanish pairs) left out of fitting and scoring: no headline changes. Identical in both languages: 6 German, 5 French, 1 Spanish word.
- **Granite4-micro.** With the start token one direction holds 86 % of the squared length and Spanish goes 12 -> 16 %. Without it: 11 %, and Spanish 29 -> 70 %, Chinese 40 -> 83 %; it then replicates in 8 languages. With the start token and my new sentences Spanish is 15 -> 45 %. So the failure belongs to one way of feeding the model.
- **u is not special to translation.** It is nearly the biggest direction of the pooled words (mean cosine 0.99); removing that one gives 53 %. "The main thing that differs is the language" is the honest reading.

## Sentences that may be said on stage
1. "Fourteen models, eleven languages, each paired with English: where the test makes sense, removing one direction works in about three cells out of four, 101 of 132; a second program with new divisions gives 103 of 131."
2. "On average the translation is the nearest word 17 % of the time before and 54 % after; a random direction changes nothing."
3. "If we search only among the words of the other language, it goes from 68 to 78 %: the match was mostly there already, the language stood in front of it."
4. "Spanish works in 13 of 14 models. The exception, Granite4-micro, works too if the text is fed without an extra start token."
5. "Lithuanian and Latvian pass in none of the 14, Finnish in two."

Not to be said: that Granite4-micro has no shared map; that models do not know Lithuanian (among Lithuanian words only, up to 49 % are found; the words are cut into about 3 pieces and only the last is read); that the direction creates the meaning match; that 132 cells are 132 independent experiments.

## Limits
- Same word lists and same machine as the first look. I read the lists and saw no plainly wrong word, but no speaker has checked them; doubtful ones are listed in `langs_words.py`.
- 120 common nouns and numbers, one token read, pairs with English only. Four of the 14 models are Qwen.
- Read literally, "not needed" in PLAN.md would also cover cells that are low before and after (Latvian 0 -> 5 %). Like the first look I count these as fails. The number that replicate does not depend on it.
- Gemma3 passes by the rule, but its first direction is mostly a common giant axis (Russian, Chinese, Japanese: cosine 0.3-0.5 with the difference of the means). Not an example to show.

Files: `summary_start.json` (A), `summary.json` (B), `comparison.json`, `compare_states.json`, `extra_controls.json`, `runs/`, `runs_start/`, `scripts/`. States: `states`, `states_start` on the GPU machine.
