# Why does Lithuanian fail? (27 Dec 2026; one program, not second-checked)
5 models, 120 words, 60 divisions. Hit = after removing the language direction the nearest of all left-out words of both languages is the translation. Depth 0.45, last piece of the word.

| | LT>EN right | EN>LT right | hit, English start | names Lithuanian | names Hungarian | German start | Lithuanian start |
|---|---|---|---|---|---|---|---|
| Qwen2.5 0.5B | 1 | 0 | 1 | - | - | - | 1 |
| Qwen2.5 1.5B | 17 | 7 | 1 | 2 | 2 | see log | 3 |
| Qwen2.5 7B | 50 | 29 | 11 | 24 | 9 | 11 | 31 |
| Llama3.1 8B | 80 | 66 | 12 | 37 | 10 | 12 | 49 |
| Gemma3 4B | 86 | 62 | 23 | 48 | 21 | 22 | 75 |

Reading: knowledge is needed (Qwen 0.5B, 1.5B: no start helps). Where it is there, a Lithuanian start or naming the language helps; another language's name or sentence does not. Spanish words cut in 3 pieces also fall (Gemma 65->41, Llama 71->32), so pieces are a part.
Guess was partly wrong: pieces were not the main cause; the company of the word mattered more.
Limits: strict scoring (one accepted word); word lists not checked by a speaker; own-language starts help Spanish too (Gemma 65->96); still below Spanish; the direction is refitted for each kind of start; 5 models of the 14.
