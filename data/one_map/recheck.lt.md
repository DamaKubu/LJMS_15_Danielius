# Nepriklausomas pakartotinis patikrinimas (recheck.py, parašytas prieš skaitant run.py / compare.py)

50 atsitiktinių padalijimų, jei nenurodyta kitaip; 2 teiginiui naudoti 5 padalijimai, 4 teiginiui per modelius – 20.

| Teiginys | Rezultatas |
|---|---|
| 1. Iš Mamba į Qwen 7B, 98 % | 98,8 % (95–100); sukeitus poras 2,1 % |
| 2. Be gemma 88–100 %, su gemma 28–53 % | 87–100 %; 30–52 % |
| 3. Iš Mamba angliškų į Qwen ispaniškus, 65 % | 64,6 % (52–75); 61 % be ispaniškų žodžių vidurkio; iš Qwen angliškų į jo paties ispaniškus 80 % |
| 4. PPMI, Mamba 50 %, modeliai 26–54 % | 51,3 % (40–62); 27,5–54,5 % |
| 5. dog/cat 137, 27 kartus dažniau nei atsitiktinai | 137; 29 kartus (jų 27 gaunasi prie abiejų skaičių pridėjus po 0,5) |

## Pastabos
- Šiems skaičiams reikia antro sunormavimo iki vienetinio ilgio po projekcijos į 60 žodžių, pagal kuriuos ieškota posūkio, tiesinį apvalką – taip daro run.py ir compare.py. Mano pirmas bandymas be šio žingsnio davė 88 %, 54 % ir 41 % 1, 3 ir 4 teiginiams. Žingsnis nenaudoja tikrinamų žodžių etikečių, taigi tai nėra informacijos nutekėjimas, bet jį reikia nurodyti.
- Gemma nepavyksta dėl vienos koordinatės (443, reikšmės maždaug 650–1000, 82 % dispersijos). Pašalinus vien tą koordinatę, iš gemma į Qwen 7B gaunama 98,6 %, o iš gemma į kitus 13 modelių – 88–100 %.
- Teisinga grupė, bet grupės viduje sumaišyta: 33 % (1 teiginys), 20 % (4 teiginys). Renkantis tik iš tos pačios grupės atidėtų žodžių: 99 % ir 61 %.
- Vien dažnis ir ilgis: 6 %. Vien raidės: 27 %. Grupių etiketės, dažnis ir ilgis: 35 %. Pridėjus raides: 73 %. Taigi patikra yra lengvesnė, nei atrodo iš „1 iš 60“.
- Pašalinus grupių vidurkius, dažnį ir ilgį, 1 teiginiui vis tiek lieka 97,6 %.
- Stebulių efektas (hubness) 1 teiginiui mažas (dažniausiai parinktas žodis: vidutiniškai 1,6 karto), didesnis 4 teiginiui (5) ir gemma (16).
