# Independent recheck (recheck.py, written before reading run.py / compare.py)

50 random splits unless noted; claim 2 used 5 splits, claim 4 over models 20.

| Claim | Result |
|---|---|
| 1. Mamba to Qwen 7B, 98 % | 98.8 % (95-100); mismatched 2.1 % |
| 2. Without gemma 88-100 %, with gemma 28-53 % | 87-100 %; 30-52 % |
| 3. Mamba English to Qwen Spanish, 65 % | 64.6 % (52-75); 61 % without the Spanish mean; Qwen English to its own Spanish 80 % |
| 4. PPMI, Mamba 50 %, models 26-54 % | 51.3 % (40-62); 27.5-54.5 % |
| 5. dog/cat 137, 27 times chance | 137; 29 times (their 27 comes from adding 0.5 to both counts) |

## Notes
- The numbers need a second unit-length step after projecting on the span of the 60 fit words, as run.py and compare.py do. My first pass, without it, gave 88 %, 54 % and 41 % for claims 1, 3 and 4. It uses no test labels, so it is not leakage, but it should be stated.
- Gemma fails because of one coordinate (443, values about 650-1000, 82 % of the variance). With only that coordinate removed, gemma to Qwen 7B is 98.6 %, and gemma to the 13 others is 88-100 %.
- Right group but shuffled inside the group: 33 % (claim 1), 20 % (claim 4). Choosing only among held-out words of the same group: 99 % and 61 %.
- Frequency and length alone: 6 %. Letters alone: 27 %. Group labels, frequency and length: 35 %. With letters added: 73 %. The test is therefore easier than 1 in 60 suggests.
- Removing group means, frequency and length still leaves 97.6 % for claim 1.
- Hubness is small for claim 1 (most chosen word: 1.6 times on average), larger for claim 4 (5) and gemma (16).
