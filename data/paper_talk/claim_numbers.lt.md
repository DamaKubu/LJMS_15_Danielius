# Skaičiai faile claim.tex ir iš kur jie paimti

> 2026 m. gruodžio 28 d. versija, „Three small experiments“ (claim.tex), perrašyta pagal pranešimo giją: 2 skyrius – klausimas (žaidimas su slaptažodžiu), 3 skyrius – klystantis skaičiuotuvas, 4 skyrius – dog ir perro, 5 skyrius – ko nežinome, A priedas – posūkis tarp dviejų modelių, B priedas su 1 lentele „Details of the experiments“. 1 ir 3 paveikslai – eskizai, 2 paveikslas – rėmimasis skaičiuotuvu, 4 paveikslas – vertimas pagal sluoksnį. Straipsnyje dabar minimi tik keli skaičiai; kitos eilutės žemiau (skaitvardžiai, 14 tinklų sutapimas, dėmesio galvos, Gemma, Pythia, atskiri sluoksniai) yra matavimai, kurių tekste nebėra, o žodžiai „patikra (a)“, „patikra (b)“, „paslėpta“, „trūksta“, „2 lentelė“ ir skyrių numeriai lentelėse yra iš ankstesnių juodraščių. Šioje versijoje nepasikeitė nė vienas skaičius.

Perskaičiuota 2026 m. gruodžio 28 d. komanda `python3 claim_check.py` (tik skaito; keliai žemiau nurodyti nuo `results/deep/`). Stulpelyje „Perskaičiuota“ pateikta reikšmė iš json arba npz failo prieš apvalinimą. Paveikslai: `python3 claim_figures.py`.

## Vertimas (4 skyrius; 1 lentelės eilutės „Translation“; 4 paveikslas)

| Tekste | Perskaičiuota | Šaltinis |
|---|---|---|
| 31 % paprastas testas, Qwen2.5 1.5B, ispanų kalba | 30,9 | second_reader/lang_q1.5B.json, main, none.all (500 padalijimų) |
| 79 % pašalinus kalbos kryptį | 78,6 | ten pat, pc1.all |
| 87 % tarp ispaniškų kandidatų, nieko nepašalinus | 86,8 | ten pat, none.other |
| „dalis pasikeičia vienu punktu“ | 86,8 -> 88,3 | ten pat, pc1.other |
| atsitiktinė kryptis 31 % („nieko nekeičia“) | 30,9 / 31,1 | ten pat, rand_whole.all / rand_span.all |
| 119 kitų žodžių, 120 žodžių, 60 + 60 porų, dešimt grupių, aštuoni sakiniai, gylis 0,45 | – | shapes/RESULTS_languages.md, metodas |
| 13 sluoksnis iš 28; 500 padalijimų | – | second_reader/RESULTS.md |
| kryptis = kalbų vidurkių skirtumas, kosinusas didesnis nei 0,99 | 0,996 | second_reader/lang_q1.5B.json, cos_pc1_mean |
| (a) dalis viduriniuose sluoksniuose viršija 80 % | 4–21 sluoksniai | tas pats failas, raktas layers |
| paprastas testas 67 % po 6 sluoksnio | 66,5 | ten pat |
| „pirmuose sluoksniuose (a) dalis negalioja“ | 30, 35, 43 % 0, 1, 2 sluoksniuose | ten pat |
| 14 modelių, 11 kalbų, 154 langeliai, 132 su bendru žemėlapiu | 154, 132 | shapes/runs/langs/*.json (Qwen2.5 0.5B neįtrauktas, kaip ir shapes/RESULTS_languages.md) |
| 132 langeliai: paprastas 17, (a) 68, (b) 54, atsitiktinis 17 | 16,9; 67,5; 54,5 (54,497); 16,9 | ten pat; shapes/RESULTS_languages.md pateikia 17, 68, 54, 17 |
| pašalinus (a) dalis pakyla nuo 68 iki 78 % (ribos) | 67,5 -> 77,8 | ten pat |
| ranginė koreliacija 0,93 per 154 langelius | 0,926 | ten pat; **apskaičiuota šiam juodraščiui, viena programa, antrą kartą netikrinta** |
| didžiausias rėžio viršijimas be Gemma 3 4B: 4 punktai | 4,2 | ten pat; nauja |
| 8 iš 11 Gemma 3 4B langelių viršija rėžį | 8 | ten pat; nauja |
| Gemma 3 4B, ispanų kalba: (a) dalis 34 % prieš, 86 % po (ribos) | 34,0; 85,8 | shapes/runs/langs/gemma3-4b.json |
| devyni transformeriai, du būsenų erdvės, trys mišrūs | – | shapes/RESULTS_languages.md (87, 18 ir 27 langeliai iš 11) |
| skaitvardis ir skaitmenys: 3, 100, 100, atsitiktinis 17 | 2,7; 100,0; 100,0; 17,1 | notation/result.json, Qwen1.5B, 72 poros |
| keturi iš 14 modelių yra viena šeima | – | shapes/RESULTS_languages.md |

## Posūkis ir modelių sutapimas (A priedas; 1 lentelės eilutė „Rotation“)

| Tekste | Perskaičiuota | Šaltinis |
|---|---|---|
| septyni kiti mokyti modeliai: sutapimas 0,76–0,85 | 0,761–0,850 | perskaičiuota iš one_map/conv_*.npz ir points.npz, kai gylis 0,45; sutampa su one_map/judge.json, plain |
| Gemma 3 4B ir 12B: 0,24 ir 0,30 | 0,245; 0,296 | ten pat |
| pašalinus penkias didžiausias koordinates: 0,80 ir 0,83 | 0,795; 0,829 | ten pat; judge.json, drop |
| kiti mokyti modeliai pasikeičia mažiau nei 0,03 | daugiausia 0,027 | ten pat |
| penki nemokyti tinklai: ne toliau kaip 0,02 nuo nulio, abiem būdais; vidurkis 0,00 | nuo −0,016 iki 0,007 | ten pat |
| viena koordinatė turi 82 % Gemma 3 4B dispersijos | 0,818 (443 koordinatė) | one_map/points.npz; one_map/recheck.md |
| posūkio testas su Gemma 28–53 % | 28,3–53,2 (mano 10 padalijimų) | one_map/RESULTS.md, recheck.md (30–52 su 50 padalijimų) |
| pašalinus didžiausią koordinatę – bent 88 % | 89,7–98,8 (mano 10 padalijimų) | one_map/recheck.md: 88–100 |
| tarp 13 kitų modelių tas pats | 87,8–100 | one_map/RESULTS.md: 88–100 |
| 13 kitų modelių, devyni išoriniai modeliai, 120 žodžių | – | one_map/judge.py, RESULTS.md |
| Pythia arti nulio 0 ir 64 žingsniuose, abiem būdais | nuo −0,002 iki 0,024 | one_map/judge_pythia.json (vienas mokymo paleidimas kiekvienam dydžiui) |
| 3b paveikslo galutinės reikšmės | 0,70; 0,78; 0,79 | ten pat |

Iš anksto neplanuota: one_map/RESULTS.md posūkio analizę vadina žvalgomąja. Sutapimo prognozėse (P4) dar prieš paleidimą „kelios milžiniškos koordinatės“ buvo įvardytos kaip viena iš dviejų galimybių.

## Suma (3 skyrius; 1 lentelės eilutės „Reliance“ ir „Trace“; 2 paveikslas)

| Tekste | Perskaičiuota | Šaltinis |
|---|---|---|
| 61 atsakant į 26 + 45; 71 | – | drill/which_layers/RESULTS.md (pokalbis) |
| teisingas pirmas skaitmuo yra geriausias po įrankio skaitmens: 96 % iš 94 uždavinių | 95,7; n 94 | mech/runs/q7/test_main.npz (ST rest); mech/RESULTS.md |
| pakeitus septynias dėmesio galvas teisingas pirmas skaitmuo parašomas 64 % atvejų | 63,8 | ten pat (ST_both top) |
| atsitiktiniai septynių galvų rinkiniai: 1 % („beveik niekada“) | 1,38 | mech/runs/q7/test_sets.npz |
| Granite 4.0 Micro: 35 % iš 86; galvos 55 %; atsitiktiniai 0 | 34,9; n 86; 54,7; 0,23 | mech/runs/granite/*.npz (ten 20 galvų, žr. mech/RESULTS.md) |
| atsitiktinio spėjimo lygis apie 13 % | – | mech/RESULTS.md |
| paprastas testas 0 (atrinkti uždaviniai) | įrankio skaitmuo pirmoje vietoje 100 % atvejų | tie patys failai |
| 149 iš 150, kai užblokuoti 22–25 sluoksniai | 149, pradinis sluoksnis 22 | drill/which_layers/runs/q7_tool.json |
| „keturi ankstyvi sluoksniai – beveik niekada“ | daugiausia 2 iš 150 iki 16 sluoksnio | ten pat |
| 150 uždavinių; sluoksniai skaičiuojami nuo 0; 28 sluoksniai | – | drill/which_layers/RESULTS.md |
| tuščias įrankio atsakymas veikė taip pat (ribos) | – | ankstesnio tyrimo žurnalas, kurio šioje saugykloje nėra, kaip ir paper.tex |
| tiesinis skaitytuvas tinka ir uždaviniams, kurių modelis neišsprendžia | – | know_say_act/stats/exp1b.txt, README.md, kaip ir paper.tex |

## Nerasta (5 skyrius; 1 lentelės eilutė „Lithuanian“)

| Tekste | Perskaičiuota | Šaltinis |
|---|---|---|
| Qwen2.5 0.5B, lietuvių kalba: paprastas 1, (a) 5, (b) 0, atsitiktinis 1 | 0,6; 4,7; 0,4; 0,6 | shapes/runs/langs/qwen2.5-0.5b.json |
| paprašytas išverčia 1 % | 0,8 | why_lt/qwen2.5-0.5B.json |
| tas pats modelis, ispanų kalba: 25 % prieš, 65 % po | 24,6; 65,0 | shapes/runs/langs/qwen2.5-0.5b.json; second_reader/RESULTS.md 25, 65 |
| Llama 3.1 8B, lietuvių kalba: paprastas 0, (a) 34, (b) 12, atsitiktinis 0 | 0,3; 33,9; 11,7; 0,3 | shapes/runs/langs/llama3.1-8b.json |
| paprašytas išverčia 80 % | 80,0 | why_lt/llama3.1-8b.json |
| penki modeliai išverčia nuo 1 iki 86 % | 0,8; 16,7; 50,0; 80,0; 85,8 | why_lt/*.json (viena programa) |
| dalis tarp lietuviškų kandidatų po pašalinimo auga kartu su ja | 5,0; 12,5; 34,6; 44,9; 49,0 | ten pat |
| lietuviškas sakinys: 49 % po pašalinimo | 49,3 | why_lt/llama3.1-8b.context.json |

Vienas dalykas, kuris nedera ir yra straipsnyje: prieš pašalinimą (a) dalis lietuvių kalbai modelyje Gemma 3 4B yra 13 % – mažiau nei 34 % modelyje Llama, nors Gemma išverčia daugiau. Tai vėl ta pati didelė koordinatė (ribos, „abi dalys gali nesutapti“).

## Papildymai versijai su išspręstais pavyzdžiais ir priedu

Pagrindiniame tekste dabar pateikiama nedaug išmatuotų skaičių (2 lentelė, 0,93, 82 %, 96 % ir 0,16, pacituotas iš Huh ir kitų); visa kita yra A priede ir jau įtraukta į lenteles aukščiau. Kiti dalykai:

| Tekste | Perskaičiuota | Šaltinis |
|---|---|---|
| „apie trečdalį ... apie keturis penktadalius“ (3 skyrius) | 30,9; 78,6 | second_reader/lang_q1.5B.json |
| „(a) dalis galioja trečdaliui jų, o paprastas testas po pašalinimo – aštuntadaliui“ (6 skyrius) | 33,9; 11,7 | shapes/runs/langs/llama3.1-8b.json |
| „per visus modelius (a) dalis pakyla maždaug dešimčia punktų“ (ribos) | 67,5 -> 77,8 | shapes/runs/langs/*.json |
| Priedas: paprastas testas 21 % po 19 sluoksnio; po pašalinimo 72–79 % 5–22 sluoksniuose; (a) dalis 30–43 % 0–2 sluoksniuose | 21,0; 71,7–79,1; 30,3; 34,5; 42,7 | second_reader/lang_q1.5B.json, layers |
| Priedas: neteisingos poros „beveik tas pats“ | 78 prieš 79 | second_reader/RESULTS.md |
| Priedas: antra programa 17 ir 55 % | – | langs_check/RESULTS.md |
| Priedas: žemėlapis, parinktas pagal sumaišytus žodžius, 2 % | – | one_map/RESULTS.md |
| Priedas: užblokuoti kiti žodžiai: nė vieno; 255 iš 260; nuokrypis 7–14 % | 0; 255, 260 | drill/which_layers/summary.json, runs/q7_items.json, RESULTS.md |
| Priedas: pakeitus galvas įrankio skaitmuo vis dar parašomas 35 % atvejų | 35,1 | mech/runs/q7/test_main.npz |
| Priedas: Granite atsitiktiniai rinkiniai mažiau nei 1 %, 20 galvų | 0,23 | mech/runs/granite/test_sets.npz, mech/RESULTS.md |
| Priedas: Llama, lietuvių kalba, 12 % ir 49 % pagal sakinį | 11,6; 49,3 | why_lt/llama3.1-8b.context.json |

## Sugalvoti skaičiai (iliustracijos, tekste taip ir pažymėtos)

| Kur | Skaičiai | Patikra |
|---|---|---|
| 1 lentelė | dog (0; +1), cat (1,5; +1), perro (0,5; −1), gato (2; −1), šuo (3; −1); atstumai 1,5; 2,1; 2,8; 3,6 ir 1,5; 0,5; 2; 3 | Euklido atstumai, apskaičiuota: 1,5; 2,06; 2,83; 3,61 |
| 4 skyrius | dog (3; 1; 0), cat (−3; 0,9; 0,1), car (3; 0; 1); kosinusai −0,82; 0,90; be pirmos koordinatės 0,99; 0 | apskaičiuota: −0,817; 0,900; 0,994; 0 |
| 5 skyrius | įverčiai 9, 4, mažiau nei 1 | nereikia |
