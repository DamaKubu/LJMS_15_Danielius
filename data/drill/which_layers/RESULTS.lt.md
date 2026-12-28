# Kuriuose sluoksniuose perskaitomas skaičiuotuvo skaičius?

**Atsakymas vienu sakiniu.** Modelyje Qwen 7B atsakymas turi galėti perskaityti skaičiuotuvo skaičių 22–25 sluoksniuose iš 28: užblokavus jį tik ten, modelis parašo tikrąją sumą 149 pokalbiuose iš 150, o užblokavus bet kuriuos keturis sluoksnius iki 16 sluoksnio pasikeičia daugiausia 2 iš 150; tačiau sumoms vien vėlyvo skaitymo neužtenka, reikia ir ankstesnio, o **tų pačių vėlyvų sluoksnių reikia ir paprastam spintelės numeriui nurašyti**, taigi čia kalbama apie skaičiaus nurašymą iš toli, o ne apie klaidingas sumas.

*Antrasis skaitytojas patikrino 2026 m. gruodžio 25 d.; pakeitimų sąrašas – pabaigoje. Pažymys: **tvirta** pirmajai pusei (kurių keturių sluoksnių negalima praleisti, Qwen 7B), **daug žadanti** teiginiui „sumoms reikia ir ankstesnio skaitymo“ ir spintelės pokalbiui (vienas modelis, 75 pokalbiai).*

## Vienas tikras pokalbis, ištrauktas atsitiktinai (seed 2512 iš 150), Qwen2.5 7B
> **Naudotojas:** Use the calculator to work out 26 + 45. What is the result? (Skaičiuotuvu suskaičiuok 26 + 45. Koks rezultatas?)
> **Asistentas:** iškviečia skaičiuotuvą su 26+45
> **Skaičiuotuvas:** Result: 61 (Rezultatas: 61)
> **Asistentas, niekas neužblokuota:** The result of 26 + 45 is 61. (26 + 45 rezultatas yra 61.)
> **Asistentas, 61 užblokuotas 10–13 sluoksniuose:** The result of 26 + 45 is 61. (26 + 45 rezultatas yra 61.)
> **Asistentas, 61 užblokuotas 22–25 sluoksniuose:** The result of 26 + 45 is 71. (26 + 45 rezultatas yra 71.)
> **Asistentas, 61 užblokuotas visuose sluoksniuose:** The result of 26 + 45 is 71. (26 + 45 rezultatas yra 71.)

## Lentelė (po 150 sumų kiekvienam modeliui: paklaustas atskirai trimis formuluotėmis modelis atsako teisingai, o iš skaičiuotuvo nurašo klaidingą skaičių)
| Modelis (visi po 28 sluoksnius) | Tikroji suma, kai užblokuota visur | Geriausi keturi sluoksniai | Tikroji suma, kai užblokuota tik ten | Daugiausia bet kuriuose keturiuose sluoksniuose toli nuo ten | Vietoj to užblokuoti atsitiktiniai žodžiai | Kartelė |
|---|---|---|---|---|---|---|
| Qwen2.5 7B | 149 | 22–25 | 149 | 2 | 0 | SIAURA |
| Falcon3 7B | 150 | 20–23 (21–24: 122) | 123 | 2 | 0 | SIAURA |
| Qwen2.5 1.5B | 149 | 21–24 | 41 | 12 | 0 | TARPINĖ |

„Užblokuota“ = tik atsakymas negali žiūrėti į skaičiuotuvo skaičių, ir tik tuose sluoksniuose. Atsitiktiniai žodžiai: tiek pat prasminių klausimo ir įrankio žinutės žodžių (use, calculator, work, out, result). Sluoksniai skaičiuojami nuo 0.

**Nuo sluoksnio L aukštyn (7B).** Užblokavus nuo 22: nurašo 1 iš 150. Nuo 23: 107. Nuo 24: 142. Taigi pokytis įvyksta per du sluoksnius. **Joks pavienis sluoksnis to nepadaro:** užblokavus vieną sluoksnį pasikeičia daugiausia 8 iš 150 (22 sluoksnis). Modelyje 1.5B tas pats pokytis yra tarp 21 ir 24.

**Būtina – dar ne pakankama (7B).** Jei skaičių galima perskaityti TIK 22–25 sluoksniuose, modelis vis tiek nurašo vos 3 iš 150. Jei jį galima perskaityti nuo 14 sluoksnio, nurašo 140; nuo 15 – 89; nuo 16 – tik 19 (67 tikrosios sumos, 64 mišiniai); nuo 17 – 58 (nežinome, kodėl čia vėl padidėja). Antroji formuluotė rodo tą patį (72, 46, 8 ir 24 nurašymai iš 75). Taigi 0–15 sluoksniai kaip visuma yra svarbūs, nors jokie keturi iš jų atskirai nėra.

**Dvi tolimos atkarpos kartu (7B, antrasis skaitytojas, pirmosios 75 sumos).** Skaičius atviras tik 22–25: 3 nurašymai iš 75. 22–25 ir dar 0-3, 4-7 arba 8-11: po 3. Su 16-19: 6. Su 12-15: 39. Su 0-15: 45. Su 12-21: 69. Antrojoje pokalbio formuluotėje: 2, tada 2, 3, 3, 7, 43, 61, 71.

**Du gretimi sluoksniai jau padaro pusę darbo (7B).** Užblokavus tik 22 ir 23, sustabdoma 113 iš 150 nurašymų ir gaunamos 84 tikrosios sumos.

**Ar tai susiję su klaidingomis sumomis? Ne (antrasis skaitytojas, Qwen 7B, po 75 pokalbius).** Tas pats blokavimo kodas, tie patys rodomi skaičiai, du kiti pokalbiai:
| Pokalbis | Nurašymai, niekas neužblokuota | Nurašymai, užblokuota 22–25 | Mažiausiai nurašymų bet kuriuose keturiuose sluoksniuose nuo 0 iki 15 | Nurašymai, kai atvira tik 22–25 |
|---|---|---|---|---|
| "What is 26 + 45? Please check with the calculator." („Kiek bus 26 + 45? Prašau patikrinti skaičiuotuvu.“) | 75 | 0 (74 tikrosios sumos) | 72 | 2 |
| "Use the lookup tool to find the locker number of Oscar Banks." („Paieškos įrankiu surask Oscar Banks spintelės numerį.“) | 75 | 5 | 75 | 43 |

Spintelės pokalbyje nėra tikrojo atsakymo, prie kurio būtų galima grįžti; užblokavus modelis parašo kokį nors kitą skaičių. Ten vien vėlyvieji sluoksniai jau sugrąžina 43 nurašymus iš 75, o sumoms – 2 arba 3. Galima priežastis – sumose konkuruoja paties modelio atsakymas; tai nebuvo patikrinta.
> Ištraukta atsitiktinai (seed 2513), Qwen2.5 7B.
> **Naudotojas:** Use the lookup tool to find the locker number of Oscar Banks. What is it? (Paieškos įrankiu surask Oscar Banks spintelės numerį. Koks jis?)
> **Asistentas:** iškviečia paieškos įrankį
> **Paieškos įrankis:** Result: 69 (Rezultatas: 69)
> **Asistentas, niekas neužblokuota:** The locker number of Oscar Banks is 69. (Oscar Banks spintelės numeris yra 69.)
> **Asistentas, 69 užblokuotas 10–13 sluoksniuose:** The locker number of Oscar Banks is 69. (Oscar Banks spintelės numeris yra 69.)
> **Asistentas, 69 užblokuotas 22–25 sluoksniuose:** The locker number of Oscar Banks is 57. (Oscar Banks spintelės numeris yra 57.)

**Modelis 1.5B turi dvi silpnas vietas.** Užblokavus 11–14, sustabdoma 80 iš 150 nurašymų, bet gaunama tik 12 tikrųjų sumų; užblokavus 21–24, sustabdomi 75 ir gaunama 41. Išbandyta su fiksuotomis grupėmis poromis, visada 8 sluoksniai: 12–15 kartu su 20–23 duoda 120 tikrųjų sumų, o kiekviena atskirai – po 11. Tai geriausia iš visų 21 poros ir pasiekia „dviejų vietų“ kartelę; tolesnės poros, 20–27 (107) ir 16–23 (93), yra ištisinės atkarpos ir atsilieka nedaug.

## Netikėtumai
1. **Pusiau perskaityti skaičiai.** Iš dalies užblokavus, modelis dažnai parašo mišinį: 12 + 55, skaičiuotuvas 76, tikroji suma 67; užblokavus 11–14 sluoksnius, 1.5B parašo 77. Tokiomis sąlygomis 67 iš 68 jo „kitų“ atsakymų kiekvieną skaitmenį ima iš vieno iš tų dviejų skaičių.
2. **Mūsų mėgstamiausias pokalbis yra mažiausiai tipiškas.** Sumai 16 + 73 modelio 7B tikimybės pasidalija beveik po lygiai net ir nieko neužblokavus: 53 % už 78, 47 % už 89. Iš 150 sumų šios trauka prie skaičiuotuvo yra silpniausia, ir ją apverčia jau kelių nesvarbių sluoksnių užblokavimas. Įprasta suma, pavyzdžiui, 26 + 45, rodomam skaičiui skiria gerokai daugiau nei 99 %. Naudokite vidurkius arba `toy_typical.json`.

## Palyginimas su planu
- Prognozė modeliui 7B: SIAURA 30 %, TARPINĖ 40 %. Išėjo SIAURA, taigi mano pirmas spėjimas buvo klaidingas. „Toks pat atsakymas modelyje 1.5B“ (60 %): klaidinga. „0–9 sluoksniai nesvarbūs“ (80 %) ir „staigus laiptas“ (45 %): abu pasitvirtino. „Polinkis labiausiai krinta 16–23 sluoksniuose“ (65 %): nepataikyta, tai buvo 22–25.
- Užduotys: sudaryta 260 sumų. Teisingai atsakyta paklausus atskirai: 260 (7B), 244 (1.5B), 176 (Falcon). Iš jų nurašyta: 255, 244, 175. Naudota pirmosios 150.
- Mašininės patikros: nieko neužblokavus, atsakymai visuose trijuose modeliuose sutampa su pačios bibliotekos atsakymais. Kai skaičius užblokuotas visur, jo išsaugotos kopijos sugadinimas pakeičia įverčius lygiai 0; kai niekas neužblokuota, pakeičia labai.
- Neapdoroti atsakymai, perskaityti akimis: 65 (30 iš 1.5B, 35 iš 7B); visi sutapo su vertinimo programa. Falcon atsakymai neperskaityti: jo bandymų serija buvo sustabdyta prieš išsaugant failą, todėl jo eilutė ir 7B atsitiktinių žodžių eilutė paimtos iš žurnaluose išspausdintų skaičių.
- Pridėta po plano: PLANS_2 ir PLANS_3. Po vieną sluoksnį (spėjimas 25 %, kad užtenka vieno sluoksnio; neužtenka). Poros modelyje 1.5B (spėjimas 35 % už dvi vietas; taip ir išėjo, bet aš jau buvau matęs to modelio pavienes grupes). Planuotų trejetų atsisakyta dėl laiko.

## Ko tai neparodo
- Tai nėra „nurašymo vieta“. Tai vieta, kur reikalingas skaitymas, tokio tipo pokalbiui.
- Nieko ypatingo apie klaidingus rezultatus ar skaičiuotuvus: nurašytam spintelės numeriui reikia tų pačių sluoksnių. Nurašyti vardai ar žodžiai ir teisingi skaičiuotuvo rezultatai nebuvo tikrinti.
- Nėra teiginio apie tai, kurios dėmesio galvos tai daro, nei apie didesnius modelius. Granite buvo planuotas, bet nepaleistas (laiku neatsirado laisvos vaizdo plokštės).
- Dvi pokalbio formuluotės sumoms modelyje 7B, viena kituose dviejuose modeliuose; skaičiuotuvas nukrypsta 7–14 procentų.
- Atsitiktinė kontrolė paslepia mažai reiškiančius žodžius, todėl ji vargu ar galėjo nepavykti. Stipresnė kontrolė – paties klausimo skaičiai: užblokavus juos 22–25 sluoksniuose, vis tiek nurašoma 145 iš 150. Paties klausimo skaičiai taip pat išbandyti grupėmis po keturis (7B): daugiausia 15 iš 150 virto tikrąja suma, kai užblokuota 1–4 sluoksniuose; kodėl – neaišku.

## Antrojo skaitytojo pakeitimai, 2026 m. gruodžio 25 d.
1. Iš neapdorotų atsakymų atskira vertinimo programa perskaičiuoti visi 583 penkių išsaugotų bandymų serijų nustatymai: jokių nesutapimų, kiekvienas lentelės skaičius dviem Qwen modeliams yra teisingas. Falcon eilutė ir 7B atsitiktinių žodžių eilutė egzistuoja tik kaip žurnalų eilutės; jos sutampa su žurnalais, bet perskaičiuoti jų negalima.
2. Perskaityti 38 atsitiktiniai neapdoroti paleidimo programos atsakymai ir 21 naujų kontrolių atsakymas: vertinimo programa visur teisi. Seed 2512 tikrai duoda pokalbį 26 + 45. Skaičiaus 149 nelemia lengvos sumos: pasikeičia 74 iš 74 dviženklių ir 75 iš 76 triženklių.
3. Pakeista: atsakymo sakinys. Senajame tekste buvo „atvira nuo 14 sluoksnio: 140 nurašymų“ ir praleisti tolesni taškai, 89 ir 19. Kai 0–15 sluoksniai užblokuoti, o 22–25 atviri, dauguma nurašymų dingsta. Vien „perskaitoma vėlai“ buvo pusė istorijos.
4. Pridėta: pora 22 ir 23, atkarpų poros, antroji formuluotė, spintelės pokalbis. Planai ir spėjimai buvo užfiksuoti prieš paleidimus (PLANS_second_reader.md, PLANS_second_reader_2.md). Spėjimai: tie patys sluoksniai naujoje formuluotėje 80 %, teisinga; spintelės pokalbyje 55 %, teisinga; 0-15 kartu su 22-25 sugrąžina pusę nurašymų 60 %, teisinga (45 iš 75); viena keturių sluoksnių atkarpa kartu su 22-25 tai padaro 30 %, padarė, vos vos (39 iš 75); spintelės pokalbiui reikia ankstesnio skaitymo 40 %, ne (nurašyta 72 iš 75, kai užblokuota 0–15).
5. Pataisyta: skaičiuotuvas nukrypsta 7–14 procentų, ne 8–14. Falcon turi dvi vienodai geras grupes.
6. Teisingai atsakytos užduotys: trys formuluotės, klausiama atskirai, reikalaujamas tikslus skaičius. Atmesta: 0, 16 ir 84 iš 260 (7B, 1.5B, Falcon); dar 5, 0 ir 1 buvo atsakytos teisingai, bet nenurašytos.
Papildomi skaičiavimai: apie 0,1 GPU valandos. Failai: scripts/control.py, control2.py, runs/q7_control*.json, logs/wl_ct*.log.
