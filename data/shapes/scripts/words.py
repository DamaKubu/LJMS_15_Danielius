"""Words, frames, ordered sets and texts. One plain dictionary word each."""
GROUPS = {
    "food": "bread duona, milk pienas, cheese sūris, meat mėsa, egg kiaušinis, salt druska, butter sviestas, soup sriuba, apple obuolys, honey medus, sugar cukrus, potato bulvė",
    "animals": "dog šuo, cat katė, horse arklys, cow karvė, pig kiaulė, sheep avis, bird paukštis, fish žuvis, wolf vilkas, bear lokys, fox lapė, mouse pelė",
    "feelings": "joy džiaugsmas, fear baimė, anger pyktis, sadness liūdesys, shame gėda, love meilė, envy pavydas, boredom nuobodulys, surprise nuostaba, disgust pasibjaurėjimas, longing ilgesys, hope viltis",
    "numbers": "two du, three trys, four keturi, five penki, six šeši, seven septyni, eight aštuoni, nine devyni, ten dešimt, twenty dvidešimt, hundred šimtas, thousand tūkstantis",
    "places": "city miestas, village kaimas, forest miškas, river upė, sea jūra, mountain kalnas, lake ežeras, street gatvė, bridge tiltas, church bažnyčia, school mokykla, hospital ligoninė",
    "tools": "hammer plaktukas, knife peilis, axe kirvis, shovel kastuvas, needle adata, scissors žirklės, rope virvė, ladder kopėčios, broom šluota, bucket kibiras, spoon šaukštas, key raktas",
    "moral": "doubt abejonė, trust pasitikėjimas, guilt kaltė, honesty sąžiningumas, lie melas, truth tiesa, justice teisingumas, duty pareiga, mercy gailestingumas, betrayal išdavystė, courage drąsa, greed godumas",
    "body": "head galva, hand ranka, foot pėda, eye akis, ear ausis, nose nosis, heart širdis, blood kraujas, bone kaulas, tooth dantis, knee kelis, skin oda",
    "nature": "rain lietus, snow sniegas, wind vėjas, sun saulė, moon mėnulis, star žvaigždė, cloud debesis, ice ledas, fire ugnis, stone akmuo, sand smėlis, storm audra",
    "people": "mother motina, father tėvas, brother brolis, sister sesuo, child vaikas, king karalius, friend draugas, enemy priešas, doctor gydytojas, teacher mokytojas, soldier kareivis, guest svečias",
}
PAIRS = [tuple(z.split()) + (g,) for g, line in GROUPS.items() for z in line.split(", ")]
EN, LT, GROUP = [p[0] for p in PAIRS], [p[1] for p in PAIRS], [p[2] for p in PAIRS]
SPANISH = {
    "food": "pan leche queso carne huevo sal mantequilla sopa manzana miel azúcar patata",
    "animals": "perro gato caballo vaca cerdo oveja pájaro pez lobo oso zorro ratón",
    "feelings": "alegría miedo ira tristeza vergüenza amor envidia aburrimiento sorpresa asco anhelo esperanza",
    "numbers": "dos tres cuatro cinco seis siete ocho nueve diez veinte cien mil",
    "places": "ciudad pueblo bosque río mar montaña lago calle puente iglesia escuela hospital",
    "tools": "martillo cuchillo hacha pala aguja tijeras cuerda escalera escoba cubo cuchara llave",
    "moral": "duda confianza culpa honestidad mentira verdad justicia deber misericordia traición valor codicia",
    "body": "cabeza mano pie ojo oreja nariz corazón sangre hueso diente rodilla piel",
    "nature": "lluvia nieve viento sol luna estrella nube hielo fuego piedra arena tormenta",
    "people": "madre padre hermano hermana niño rey amigo enemigo médico profesor soldado invitado",
}
ES = [w for g in GROUPS for w in SPANISH[g].split()]
FRAMES = {
    "en": (["The word is", "She wrote:", "My answer is", "Here it says"], ["Today's word:", "He said:", "The next entry is", "They chose"]),
    "lt": (["Žodis yra", "Ji parašė:", "Mano atsakymas yra", "Čia parašyta"], ["Šios dienos žodis:", "Jis pasakė:", "Kitas įrašas yra", "Jie pasirinko"]),
}
ORDINALS_EN = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split()
CARDINALS_EN = "one two three four five six seven eight nine ten eleven twelve".split()
ORDINALS_LT = "pirma antra trečia ketvirta penkta šešta septinta aštunta devinta dešimta vienuolikta dvylikta".split()
SETS = {
    "weekdays": dict(en="Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(), lt="pirmadienis antradienis trečiadienis ketvirtadienis penktadienis šeštadienis sekmadienis".split()),
    "months": dict(en="January February March April May June July August September October November December".split(), lt="sausis vasaris kovas balandis gegužė birželis liepa rugpjūtis rugsėjis spalis lapkritis gruodis".split()),
    "hours": dict(en=[f"{w} o'clock" for w in CARDINALS_EN], lt=[f"{w} valanda" for w in ORDINALS_LT]),
    "grades": dict(en=[f"{w} grade" for w in ORDINALS_EN], lt=[f"{w} klasė" for w in ORDINALS_LT]),
    "sizes": dict(en="microscopic tiny small medium large huge gigantic".split(), lt="mikroskopinis mažytis mažas vidutinis didelis didžiulis milžiniškas".split()),
}
NEXT = {
    ("weekdays", "en"): ["The day after {} is", "If today is {}, then tomorrow is"],
    ("weekdays", "lt"): ["Šiandien {}, o rytoj –"],
    ("months", "en"): ["The month after {} is", "If this month is {}, then the next month is"],
    ("months", "lt"): ["Dabar {}, o kitas mėnuo –"],
    ("hours", "en"): ["It is {} now, and one hour later it will be"],
    ("hours", "lt"): ["Dabar {}, o po valandos bus"],
}
ECHO_WORDS = ["doubt", "trust", "bread", "wolf", "king", "hammer"]
TEXTS = [
    ("In the corner of the room there was a small table", " with a lamp on it. The window was open and the noise of the street came in. A man was reading a newspaper, and next to him a woman was looking for her glasses. After a while they closed the window, put on their coats and went out for a short walk along the main road."),
    ("Last week the town council bought a new clock", " for the station. It was made in a small factory near the border and it came by train. Two workers carried it up the stairs and fixed it to the wall. Since then people have been looking at it every morning while they wait for the first train to the capital."),
    ("The report begins with a short description of the garden", ". It has four parts, and each of them is about ten metres long. The paths are covered with gravel, and there is a low wall on the northern side. The authors measured the ground twice, in spring and in autumn, and they found that the numbers were nearly the same."),
    ("On the first page of the notebook there is a drawing of a boat", ". The lines are thin and the paper is yellow. Under it somebody has written a date and the name of a harbour. The next pages are full of lists: prices, distances, times of arrival. Only at the end are there a few longer notes about the weather and the colour of the water."),
]
assert len(PAIRS) == 120 and len(set(EN)) == 120 and len(set(LT)) == 120 and len(set(ES)) == 120 and all(GROUP.count(g) == 12 for g in GROUPS)
