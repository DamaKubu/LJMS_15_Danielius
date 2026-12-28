# Abstrakcijų geometrija: ką neuroninis tinklas „žino“, ką „sako“ ir kuo remiasi

Danielius Kundrotas, LJMS'15, 2026 m. gruodžio 28 d.

DOI: [10.5281/zenodo.25716675](https://doi.org/10.5281/zenodo.25716675)

**Pagrindiniai rezultatai, kuriuos galite pakartoti patys:**

[![Atidaryti Colab / Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DamaKubu/LJMS_15_Danielius/blob/main/findings.ipynb)

**Mind Lab, įrankis iš paskaitos:**

[![Mind Lab in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DamaKubu/LJMS_15_Danielius/blob/main/mind_lab_3.ipynb)

Užtenka Google paskyros: **Runtime → Run all**. Užrašinės 1 ir 2 dalys greitos, 3 dalis atsisiunčia apie 15 GB.

## Viena mintis

Sakome: modelis „žino“. Šis kasdienis žodis slepia tris klausimus. **Ką sako?** – perskaitome atsakymą. **Kuo remiasi?** – ką nors pakeičiame ir žiūrime, ar pasikeičia atsakymas. **Kas viduje?** – žiūrime į vektorius. Geometrija prasideda nuo trečio klausimo: viduje žodžiai yra taškai, skirtumai – kryptys, o pamiršti kryptį reiškia padaryti projekciją.

1. **26 + 45 ir klystantis skaičiuotuvas: visi trys klausimai** (užrašinės 3 dalis). Modelis nurašo skaičiuotuvo klaidą 61. Paslėpus skaičiuotuvo skaičių keturiuose vėlyvuose sluoksniuose, jis parašo teisingą sumą 149 kartus iš 150 atrinktų (Qwen2.5 7B). Viduje randame tik teisingo pirmo skaitmens pėdsaką.
2. ***dog* ir *perro*: kas viduje?** (užrašinės 1 dalis). Vertimas viduje yra, bet priekyje stovi kalba: artimiausias žodis yra vertimas 31 % atvejų, o pamiršus vieną kryptį – 79 % (Qwen2.5 1.5B, 120 žodžių). Tai mūsų artimiausio žodžio testas, ne modelio atsakymas.

**Papildomai: ar kitame modelyje viduje panašiai?** (užrašinės 2 dalis). Po vieno posūkio 98 % žodžių atsiduria prie savęs kitame modelyje (Falcon3-Mamba 7B ir Qwen2.5 7B). Tai nerodo, kuo modelis remiasi.

Abstrakcija – tai pasirinkimas, ką pamiršti.

[Straipsnis (PDF, anglų kalba)](paper.pdf) · [Skaidrės (PDF)](slides.pdf) · [Svetainė](https://damakubu.github.io/LJMS_15_Danielius/) · [Gyvos skaidrės](https://damakubu.github.io/LJMS_15_Danielius/slides.html)

**Kas atliko darbą.** Daugumą bandymų paleido ir didžiąją dalį kodo bei teksto parašė DI agentai. Klausimus ir kryptį pasirinko autorius. Kitas žmogus rezultatų netikrino. Tai nerecenzuotas juodraštis.

---

## In English

*The geometry of abstractions: what a neural network "knows", what it "says" and what it relies on.* Talk by Danielius Kundrotas at LJMS'15, 28 December 2026. The two buttons above open the main findings and Mind Lab, the tool from the talk, in Google Colab.

1. **Inside, but not coming out.** A word's nearest neighbour is its translation in 31 % of cases, and in 79 % after one direction is forgotten (Qwen2.5 1.5B, 120 words).
2. **Two models, one rotation.** After one rotation 98 % of the words land next to themselves in the other model (Falcon3-Mamba 7B and Qwen2.5 7B).
3. **Says, relies on, inside.** The model copies a calculator's mistake; with the mistake hidden it writes the true sum in 149 of 150 selected cases (Qwen2.5 7B). Inside there is only a trace of the right first digit.

[Paper](paper.pdf) · [Slides, in Lithuanian](slides.pdf) · [Website](https://damakubu.github.io/LJMS_15_Danielius/en.html)

**Who did the work.** AI agents ran most of the experiments and wrote most of the code and text. The author chose the questions and the direction. No other person has checked the results. This is a draft, not peer reviewed.

<details>
<summary>Files and data</summary>

`findings.ipynb` the main findings, `mind_lab_3.ipynb` Mind Lab, `index.html` the website in Lithuanian and `en.html` in English, `assets/` the figures of the paper, `data/` small result files and programs.

The layout follows the folders in which the experiments were run, so that the programs find the result files by relative paths.

| Folder | Experiment | Section of the paper |
|---|---|---|
| `paper_talk/` | `claim_numbers.md`: every number of the paper and its source file. `claim_check.py` recomputes them, `claim_figures.py`, `figure_calculator.py` and `figure_model.py` draw the figures | all |
| `second_reader/` | translation in Qwen2.5 1.5B, by layer (`lang_q1.5B.json`) | 4 |
| `shapes/runs/langs/` | translation in 14 models and 11 languages, one file per model | 4 |
| `langs_check/` | the same, repeated by a second program | 4 |
| `why_lt/` | Lithuanian: translation on request and in the states | Appendix |
| `notation/` | a number as a word and as digits | Appendix |
| `one_map/` | two models and one rotation (`run.py`, `result.json`, `stimuli.json`, `RESULTS.md`, `recheck.md`), agreement of 14 networks (`judge.json`) and during training (`judge_pythia.json`) | 5 |
| `rotation_figure/` | the figure with the slider: `make_onemap.py` reads `points_two_models.npz` and writes `onemap.json` | 5 |
| `drill/which_layers/` | the calculator: in which layers the answer relies on its number | 3 |
| `mech/` | the calculator: the score of the right first digit | 3 |

To make the points of the figure with the slider again (needs numpy and scipy):

    python3 data/rotation_figure/make_onemap.py

**What is not here**

- The states of the models (about 20 MB and more per file), the weights of the models and the logs of the runs. For this reason `claim_check.py`, `claim_figures.py` and `figure_calculator.py` run only in part: they also read `one_map/points.npz`, `one_map/conv_*.npz`, `mech/runs/*/test_main.npz` and the logs in `drill/which_layers/logs/`.
- The study with the password (Section 2 of the paper). It is an earlier study with its own files.
- The programs that read the states from the models expect the models and some helper modules in folders next to `data/`; they are here to be read, not to be run as they are.

</details>

<details>
<summary>Citation and licence</summary>

No licence has been chosen yet. Until one is added, all rights are reserved by the author.

    @unpublished{kundrotas2026says,
      author = {Kundrotas, Danielius},
      title  = {What a language model says, relies on and ``knows'': four small experiments},
      year   = {2026},
      month  = dec,
      note   = {Unpublished draft, not peer reviewed. Talk at LJMS'15, 28 December 2026}
    }

</details>
