"""run.py NAME PATH [device] [dtype] [threads]"""
import json, os, sys, time
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import numpy as np, torch
import langs_words as LW, measure as M
name, path = sys.argv[1:3]
dev = sys.argv[3] if len(sys.argv) > 3 else "cpu"
dtype = getattr(torch, sys.argv[4] if len(sys.argv) > 4 else "float32")
torch.set_num_threads(int(sys.argv[5]) if len(sys.argv) > 5 else 8)
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(path)
net = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(dev).eval()
n = net.config.get_text_config().num_hidden_layers
layers = [m for q, m in net.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n and "vision" not in q][0]
DEPTHS = (0.3, 0.45, 0.6, 0.75)
after = [int(f * n + 0.5) for f in DEPTHS]
SHOTS = dict(English="house book table window tree", Spanish="casa libro mesa ventana árbol", French="maison livre table fenêtre arbre",
    German="Haus Buch Tisch Fenster Baum", Polish="dom książka stół okno drzewo", Russian="дом книга стол окно дерево",
    Latvian="māja grāmata galds logs koks", Lithuanian="namas knyga stalas langas medis", Finnish="talo kirja pöytä ikkuna puu")
LANGS = list(SHOTS)
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
start = tok("a")["input_ids"][:-1]
def pieces(w, cut):
    if not cut:
        return enc(" " + w)
    k = min(3, len(w))
    parts = ["".join(p) for p in np.array_split(list(w), k)]
    parts[0] = " " + parts[0]
    return sum((enc(p) for p in parts), [])
class Enough(Exception): pass
got = {}
def hook(k):
    def f(m, a, out):
        got[k] = (out[0] if isinstance(out, tuple) else out)[:, -2:].float().cpu().numpy()
        if k == after[-1]: raise Enough
    return f
def states(lang, cut, frames):
    jobs = {}
    for w, word in enumerate(LW.WORDS[lang]):
        for f in frames:
            jobs.setdefault(len(ids := start + enc(f.strip()) + pieces(word, cut) + enc(".")), []).append((ids, w))
    x = None
    for rows in jobs.values():
        for b in range(0, len(rows), 64):
            part = rows[b:b + 64]
            with torch.no_grad():
                try: net(input_ids=torch.tensor([r[0] for r in part], device=dev), use_cache=False)
                except Enough: pass
            z = np.stack([got[k] for k in after])
            if x is None: x = np.zeros((2, len(after), 120, z.shape[-1]), np.float32)
            for i, (_, w) in enumerate(part): x[:, :, w] += z[:, i].transpose(1, 0, 2) / 8
    return x
def translate(a, b, cut=False):
    """a word of language a -> language b"""
    head = "".join(f"{a}: {x} = {b}: {y}\n" for x, y in zip(SHOTS[a].split(), SHOTS[b].split()))
    rows = [start + enc(head + f"{a}:") + pieces(w, cut) + enc(f" = {b}:") for w in LW.WORDS[a]]
    out = [""] * 120
    order = sorted(range(120), key=lambda i: len(rows[i]))
    for s in range(0, 120, 30):
        part = order[s:s + 30]; L = max(len(rows[i]) for i in part)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = torch.tensor([[pad] * (L - len(rows[i])) + rows[i] for i in part], device=dev)
        mask = torch.tensor([[0] * (L - len(rows[i])) + [1] * len(rows[i]) for i in part], device=dev)
        with torch.no_grad(): g = net.generate(input_ids=ids, attention_mask=mask, max_new_tokens=12, do_sample=False, pad_token_id=pad)
        for i, r in zip(part, g[:, L:]): out[i] = tok.decode(r, skip_special_tokens=True).split("\n")[0].strip()
    right = [M.plain(o) == M.plain(t) for o, t in zip(out, LW.WORDS[b])]
    return dict(right=float(np.mean(right)), words=[int(r) for r in right], out=out)
res = dict(model=name, layers=n, after=after, pieces={}, translate={}, map={})
def save(): json.dump(res, open(f"{name}.json", "w"), ensure_ascii=False)
t = time.time()
for l in LANGS:
    res["pieces"][l] = float(np.mean([len(pieces(w, False)) for w in LW.WORDS[l]]))
CUT = ["Spanish", "French", "German", "Polish"]
for l in LANGS[1:]:
    res["translate"][l + ">English"] = translate(l, "English")
    res["translate"]["English>" + l] = translate("English", l)
    if l in CUT: res["translate"][l + " cut>English"] = translate(l, "English", True)
    print(l, f"pieces {res['pieces'][l]:.1f}", {k: round(100 * v["right"]) for k, v in res["translate"].items() if l in k}, f"{time.time()-t:.0f}s", flush=True); save()
for k in after: layers[k - 1].register_forward_hook(hook(k))
E_ = states("English", False, LW.FRAMES_EN)
splits = M.divisions()[:60]
none = np.zeros(120, bool)
for l, cut, own in [(l, False, False) for l in LANGS[1:]] + [(l, True, False) for l in CUT] + [(l, False, True) for l in LANGS[1:]]:
    x = states(l, cut, LW.OWN[l] if own else LW.FRAMES_EN)
    key = l + (" cut" if cut else "") + (" own" if own else "")
    for r, rn in enumerate(("last", "stop")):
        for d, f in enumerate(DEPTHS):
            h, _ = M.cell(E_[r, d], x[r, d], splits, none, False)
            res["map"][f"{key}|{rn}|{f}"] = {q: float(h[q].mean()) for q in ("raw", "svd", "random", "svd:other")} | {"words": h["svd"][120:].round(2).tolist(), "words_other": h["svd:other"][120:].round(2).tolist()}
    g = lambda rn, q: " ".join(f"{100*res['map'][f'{key}|{rn}|{f}'][q]:3.0f}" for f in DEPTHS)
    print(f"{key:16s} last raw {g('last','raw')} | forgot {g('last','svd')} | other only {g('last','svd:other')} || stop forgot {g('stop','svd')} | other {g('stop','svd:other')}  {time.time()-t:.0f}s", flush=True); save()
