"""Second look at the lab's finding (own code, own lists): does removing the mean 'way of writing' direction make two notations of one thing neighbours?
Hit: nearest of ALL left-out items of both notations is the partner. 200 random halves; direction from the other half only. Read after layer round(.45 n), last token, 8 sentence starts."""
import sys, json, os
os.environ.update(HF_HUB_OFFLINE="1")
import numpy as np, torch, glob
import langs_words as LW
from transformers import AutoModelForCausalLM, AutoTokenizer
ONES = "one two three four five six seven eight nine".split(); TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
num = [(f"{t}-{o}", f"{10*(i+2)+j+1}") for i, t in enumerate(TENS) for j, o in enumerate(ONES)]
chem = [tuple(x.split(":")) for x in "water:H2O,carbon dioxide:CO2,table salt:NaCl,methane:CH4,ammonia:NH3,ozone:O3,hydrochloric acid:HCl,sulfuric acid:H2SO4,nitric acid:HNO3,carbon monoxide:CO,hydrogen peroxide:H2O2,sodium hydroxide:NaOH,calcium carbonate:CaCO3,glucose:C6H12O6,ethanol:C2H5OH,iron oxide:Fe2O3,nitrous oxide:N2O,sulfur dioxide:SO2,potassium chloride:KCl,silver nitrate:AgNO3,copper sulfate:CuSO4,sodium bicarbonate:NaHCO3,potassium permanganate:KMnO4,magnesium oxide:MgO,silicon dioxide:SiO2,propane:C3H8,benzene:C6H6,acetylene:C2H2,hydrogen sulfide:H2S,phosphoric acid:H3PO4,calcium oxide:CaO,titanium dioxide:TiO2,aluminium oxide:Al2O3,zinc oxide:ZnO,lithium fluoride:LiF,butane:C4H10".split(",")]
roman = [(str(n), r) for n, r in zip(range(2, 41), "II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX XXI XXII XXIII XXIV XXV XXVI XXVII XXVIII XXIX XXX XXXI XXXII XXXIII XXXIV XXXV XXXVI XXXVII XXXVIII XXXIX XL".split())]
abbr = [tuple(x.split(":")) for x in "January:Jan,February:Feb,March:Mar,April:Apr,August:Aug,September:Sept,October:Oct,November:Nov,December:Dec,Monday:Mon,Tuesday:Tue,Wednesday:Wed,Thursday:Thu,Friday:Fri,Saturday:Sat,Sunday:Sun,kilogram:kg,kilometre:km,centimetre:cm,millimetre:mm,minute:min,second:sec,hour:hr,doctor:Dr,professor:Prof,street:St,company:Co,percent:%,dollar:$,euro:€,degree:°,plus:+,equals:=,and:&".split(",")]
LISTS = {"number word / digits": num, "chemical name / formula": chem, "digits / Roman": roman, "word / short sign": abbr}
out = {}
def split_test(A, B, n_split=200):
    n = len(A); rng = np.random.default_rng(3); R = {k: [] for k in ("before", "after", "random", "shuffled pairs", "other only before", "other only after")}
    def hits(z, m, other=False):
        z = z / np.linalg.norm(z, axis=1, keepdims=True); c = z @ z.T; np.fill_diagonal(c, -9)
        if other: c[:m, :m] = -9; c[m:, m:] = -9
        return (c.argmax(1) == np.r_[np.arange(m) + m, np.arange(m)]).mean()
    for _ in range(n_split):
        p = rng.permutation(n); f, t = p[:n // 2], p[n // 2:]; c = np.r_[A[f], B[f]].mean(0); z = np.r_[A[t], B[t]] - c; m = len(t)
        drop = lambda u: z - np.outer(z @ (u / np.linalg.norm(u)), u / np.linalg.norm(u))
        u = A[f].mean(0) - B[f].mean(0); r = rng.standard_normal(2 * len(f)) @ (np.r_[A[f], B[f]] - c)
        s = np.where(rng.random(len(f)) < .5, 1, -1) @ (A[f] - B[f] - u)
        for k, v in (("before", hits(z, m)), ("after", hits(drop(u), m)), ("random", hits(drop(r), m)), ("shuffled pairs", hits(drop(s), m)), ("other only before", hits(z, m, True)), ("other only after", hits(drop(u), m, True))): R[k].append(v)
    return {k: round(100 * float(np.mean(v)), 1) for k, v in R.items()}
for name, path, dev in [a.split("|") for a in sys.argv[1:]]:
    tok = AutoTokenizer.from_pretrained(path); net = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
    n = net.config.num_hidden_layers; k = int(.45 * n + .5); core = net.model; core.layers = core.layers[:k]; core.norm = torch.nn.Identity(); del net.lm_head; core.to(dev)
    def state(w):
        v = 0
        for f in LW.FRAMES_EN:
            with torch.no_grad(): v = v + core(torch.tensor([tok(f + w)["input_ids"]], device=dev), use_cache=False).last_hidden_state[0, -1].float().cpu().numpy() / 8
        return v
    for l, pairs in LISTS.items():
        A, B = (np.stack([state(p[i]) for p in pairs]) for i in (0, 1))
        out[f"{name}|{l}"] = r = split_test(A, B) | {"pairs": len(pairs), "chance": round(100 / (len(pairs) - 1), 1)}
        print(name, l, r, flush=True)
    del net, core; torch.cuda.empty_cache()
json.dump(out, open("result.json", "w"), indent=1)
