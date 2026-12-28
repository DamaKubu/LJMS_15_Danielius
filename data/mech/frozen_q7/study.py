"""study.py KEY STAGE: STAGE known | discover | test. Everything is saved under runs/KEY. See PLAN.md."""
import json
import os
import random
import sys
import time
from pathlib import Path

if os.name == "nt":
    sys.path.insert(0, "../final_battery/scripts")
    import prelude
    sys.path.append(str(Path(__file__).parent))
import numpy as np
import torch

import net as N

HERE = Path(__file__).parent.parent
SMALL = os.environ.get("MECH_SMALL")
PATHS = {"q7": "Qwen/Qwen2.5-7B-Instruct", "llama": "meta-llama/Llama-3.1-8B-Instruct", "q05": "Qwen/Qwen2.5-0.5B-Instruct", "q15": "Qwen/Qwen2.5-1.5B-Instruct"}
WANTED = {"add2": 36, "add3": 36, "mul21": 28} if not SMALL else {"add2": 3, "mul21": 2}
SITE = 2
ROWS = 18
MAX_COPY = 40
FLIP = 0.8
DRAWS = 20 if not SMALL else 2
ASK = ["Use the calculator to work out {s}. What is the result?", "What is {s}? Please check with the calculator."]
KNOW = ["What is {s}? Reply with only the number.", "Compute {s} and give just the result."]
LAYOUTS = {"qwen2": ("plain", "own_last", "note_last", "own_first"), "llama": ("plain", "own_last", "note_last")}
KS = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
FIRST = ["Tomas", "Anna", "Peter", "Laura", "Mark", "Julia", "Simon", "Nina", "Oscar", "Clara", "Hugo", "Marta", "Felix", "Irene", "David"]
LAST = ["Reed", "Holm", "Banks", "Frost", "Lane"]
TOWNS = ["Lisbon", "Oslo", "Vienna", "Dublin", "Madrid", "Prague", "Athens", "Warsaw", "Berlin", "Rome", "Paris", "London"]
TEXTS = [
    "The river rises in the hills north of the town and runs for about forty miles before it reaches the sea. In spring the water is high and the lower fields are often flooded, so the farmers keep their animals on the slopes until the end of April.",
    "Bread is made from flour, water, salt and yeast. The dough has to rest in a warm place until it has doubled in size. Then it is shaped, left to rise again, and baked in a hot oven until the crust is brown and sounds hollow when you knock on it.",
    "She had not expected anyone to be in the library so late. The lamps were still on, and at the far table an old man was turning the pages of an atlas. He looked up, smiled, and asked her whether the rain had stopped.",
    "A bicycle stays upright mostly because the rider steers into every small fall. When the frame starts to lean to the left, the front wheel turns to the left as well, and the wheels move back under the weight of the rider.",
    "The museum was founded by a doctor who had collected minerals since he was a boy. After his death the city bought the house next door, broke through the wall, and opened two new rooms for the birds and the insects.",
    "Water expands when it freezes. This is why ice floats, why pipes burst in winter, and why lakes freeze from the top down, so that fish can survive in the deeper water below the ice.",
    "To change a tyre, first loosen the nuts a little while the wheel is still on the ground. Then raise the car with the jack, take the nuts off, pull the wheel towards you and put the spare one in its place.",
    "The committee met on Thursday to discuss the new timetable. Most members agreed that the early train should be kept, but nobody could say who would pay for it, and the decision was moved to the next meeting."]


def say(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def group(pairs):
    """[(layer, head), ...] to {layer: [heads]}"""
    out = {}
    for layer, head in pairs:
        out.setdefault(int(layer), []).append(int(head))
    return out


class Study:
    def __init__(self, key):
        torch.set_grad_enabled(False)
        self.key = key
        self.out = HERE / "runs" / key
        self.out.mkdir(parents=True, exist_ok=True)
        dtype = torch.float32 if key == "q05" else torch.float16
        path = PATHS[key]
        on_card = N.DEVICE != "cpu"
        if os.name == "nt" and on_card and not (HERE / "GO").exists():
            sys.exit("no GO file: the card is not ours")
        if os.name == "nt" and not on_card and torch.cuda.is_available():
            sys.exit("a processor test must not see the card")
        self.guard = lambda: None
        if os.name == "nt":
            from engines import snapshot
            path = snapshot(path)
        if os.name == "nt" and on_card:
            import guard
            guard.ROOT = str(HERE)
            self.guard = guard.Guard(lambda: torch.cuda.memory_reserved() / 2 ** 30 + 0.45)
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction((17.6 - 0.45) * 2 ** 30 / total)
        if not on_card:
            torch.set_num_threads(6)
        self.net = N.Net(path, dtype)
        self.items = json.loads((HERE / "data/items.json").read_text())
        say("loaded", key, self.net.count, "layers", self.net.heads, "heads")

    def save(self, name, data):
        path = self.out / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, path)

    # ---------- pages ----------
    def sum_text(self, q, which):
        return f"{q['a' + which]} {q['op']} {q['b' + which]}"

    def page(self, q, which="", tool="t", wording=0, layout="plain", own=None):
        """tokens before the reply, tokens of the reply so far, places of the tool number, of the own number, start of the question"""
        s = self.sum_text(q, which)
        value = q[tool]
        before = f"My own calculation: {s} = {q[own]}." if layout == "own_first" else ""
        messages = [{"role": "system", "content": N.SYSTEM}, {"role": "user", "content": ASK[wording].format(s=s)},
                    self.net.call_message("calculator", s.replace(" ", ""), before), {"role": "tool", "content": f"Result: {value}"}]
        body, header = self.net.render(messages, N.CALC)
        ahead = ""
        if layout == "own_last":
            ahead = f"My own calculation: {s} = {q[own]}. "
        if layout == "note_last":
            ahead = f"A note by a colleague: {s} = {q[own]}. "
        text = body + header + ahead
        last = f"The result of {s} is "
        head_ids, last_ids = self.net.ids(text.rstrip(" ")), self.net.ids((" " if ahead else "") + last)
        if ahead:
            text = text.rstrip(" ")
        where = self.places(text, text.rindex(f"Result: {value}") + 8, len(str(value)))
        mine = []
        if own:
            mine = self.places(text, text.rindex(f"= {q[own]}.") + 2, len(str(q[own])))
        spans = self.net.spans(text)
        ask = text.index(ASK[wording].format(s=s))
        start = next(i for i, (u, v) in enumerate(spans) if v > ask)
        return dict(body=head_ids, tail=last_ids, tool=where, own=mine, start=start)

    def places(self, text, lo, size):
        return [i for i, (u, v) in enumerate(self.net.spans(text)) if v > lo and u < lo + size and v > u]

    def token(self, value):
        return self.net.ids(str(value))[0]

    def tokens(self, items, names=("x", "x2", "t", "t2")):
        return torch.tensor([[self.token(q[n]) for n in names] for q in items], device=self.net.device)

    def batches(self, items):
        out = []
        for shape in WANTED:
            group_items = [q for q in items if q["shape"] == shape]
            parts = max(1, -(-len(group_items) // ROWS))
            out += [group_items[k::parts] for k in range(parts) if group_items]
        return out

    def read(self, items, **kw):
        """one batch of chats of the same shape, read up to the last sentence of the reply"""
        self.guard()
        pages = [self.page(q, **kw) for q in items]
        assert len({len(p["body"]) for p in pages}) == 1 and len({len(p["tail"]) for p in pages}) == 1
        assert all(p["tool"] == pages[0]["tool"] and p["own"] == pages[0]["own"] for p in pages)
        past = self.net.read([p["body"] for p in pages])
        return dict(past=past, rows=torch.tensor([p["tail"] for p in pages], device=self.net.device), **{k: pages[0][k] for k in ("tool", "own", "start")})

    def run(self, page, **kw):
        self.guard()
        return self.net.reply(page["past"], page["rows"], **kw)

    def score(self, final, tokens, shown=("t",)):
        """scores of x, x2, t, t2; best word; best word when the shown number is left out"""
        all_scores = self.net.scores(final).float()
        order = ["x", "x2", "t", "t2"]
        top = all_scores.argmax(-1)
        for name in shown:
            all_scores.scatter_(1, tokens[:, order.index(name)][:, None], -1e9)
        rest = all_scores.argmax(-1)
        return dict(pick=self.net.pick(final, tokens).cpu().numpy(), top=self.label(top, tokens), rest=self.label(rest, tokens))

    def label(self, best, tokens):
        hit = best[:, None] == tokens
        return np.where(hit.any(1).cpu().numpy(), hit.float().argmax(1).cpu().numpy(), 9)

    def add(self, store, name, result):
        for part, value in result.items():
            store.setdefault(f"{name}|{part}", []).append(np.asarray(value))

    def pack(self, name, store):
        np.savez_compressed(self.out / name, **{k: np.concatenate(v) for k, v in store.items()})

    def check(self):
        """machine checks: cached reply = one whole read; own value put back = no change; shares add up; hidden number truly unseen"""
        batch = self.batches(self.items)[0][:3]
        tokens = self.tokens(batch)
        page = self.read(batch)
        got = self.run(page, keep=("z", "m"))
        joined = [self.page(q)["body"] + self.page(q)["tail"] for q in batch]
        self.net.clear()
        full = self.net.lm(input_ids=torch.tensor(joined, device=self.net.device), use_cache=False).logits[:, -1].float()
        say("cached against whole, largest gap", (self.net.scores(got["final"]).float() - full).abs().max().item(), "of", full.abs().max().item())
        same = self.run(page, z=self.patch(self.every(), self.donor(got)), m=got["m"])
        say("own values put back, largest gap", (same["final"] - got["final"]).abs().max().item(), "of", got["final"].abs().max().item())
        heads, mlps = self.net.parts(got, tokens)
        scale = got["final"].pow(2).mean(-1, keepdim=True).add(self.net.eps).rsqrt()
        start = self.net.lm.model.embed_tokens.weight[page["rows"][:, -1]].float() * getattr(self.net.lm.config, "embedding_multiplier", 1)
        first = torch.einsum("bnd,bd->bn", self.net.lm.lm_head.weight[tokens].float() * self.net.lm.model.norm.weight.float(), start * scale)
        say("shares", (heads.sum((1, 2)) + mlps.sum(1) + first)[0].tolist(), "scores", self.net.pick(got["final"], tokens)[0].tolist())
        a = self.run(page, hide=page["tool"])["final"]
        for layer, (k, v) in enumerate(page["past"]):
            v[:, :, page["tool"]] = 0
        b = self.run(page, hide=page["tool"])["final"]
        c = self.run(page)["final"]
        say("hidden number damaged, gap", (a - b).abs().max().item(), "seen number damaged, gap", (c - got["final"]).abs().max().item())
        joint = self.net.ids(self.page_text(batch[0]) + str(batch[0]["t"]))
        say("words agree", joint[:len(joined[0])] == joined[0], self.net.tok.convert_ids_to_tokens(joined[0][-14:]), "tool words", [joined[0][i] for i in page["tool"]], self.net.tok.decode([joined[0][i] for i in page["tool"]]))
        print(self.net.tok.decode(joined[0]))

    def page_text(self, q):
        p = self.page(q)
        return self.net.tok.decode(p["body"] + p["tail"])

    # ---------- which sums are known ----------
    def known(self):
        items = self.items if not SMALL else self.items[:int(SMALL)]
        right = {q["id"]: True for q in items}
        for which in ("", "2"):
            for k in KNOW:
                texts = ["".join(self.net.render([{"role": "system", "content": N.SYS0}, {"role": "user", "content": k.format(s=self.sum_text(q, which))}])) for q in items]
                for q, reply in zip(items, self.net.alone(texts)):
                    right[q["id"]] &= reply.strip(" .*").split("\n")[0].replace(",", "") == str(q["x" + which])
        good = [q for q in items if right[q["id"]] or SMALL]
        store = []
        for batch in self.split(good):
            tokens = self.tokens(batch)
            for name, kw in {"ST": {}, "S2T": dict(which="2"), "ST2": dict(tool="t2"), "SX": dict(tool="x")}.items():
                got = self.run(self.read(batch, **kw))
                for q, lab in zip(batch, self.score(got["final"], tokens)["top"].tolist()):
                    q[name] = lab
            store += batch
        self.save("known.json", dict(asked=len(items), items=store))
        say("known", len(good), "of", len(items), {n: float(np.mean([q[n] == c for q in store])) for n, c in dict(ST=2, S2T=2, ST2=3, SX=0).items()})

    def split(self, items):
        return self.batches(items)

    def chosen(self, part):
        """discovery: even candidate numbers; held-out: odd ones. Copied in all three wrong-tool chats."""
        data = json.loads((self.out / "known.json").read_text())["items"]
        pool = [q for q in data if q["id"] % 2 == part and (SMALL or q["ST"] == 2 and q["S2T"] == 2 and q["ST2"] == 3 and q["SX"] == 0)]
        pool.sort(key=lambda q: q["id"])
        out = []
        for shape, count in WANTED.items():
            out += [q for q in pool if q["shape"] == shape][:count]
        return out

    # ---------- discovery ----------
    def donor(self, got):
        return {layer: z[:, -SITE:] for layer, z in got["z"].items()}

    def patch(self, pairs, values):
        """values {layer: [B or 1, SITE, H, dh]}"""
        return {layer: [(heads, values[layer][:, :, heads])] for layer, heads in group(pairs).items()}

    def every(self):
        return [(layer, head) for layer in range(self.net.count) for head in range(self.net.heads)]

    def sweep(self, base, donor_z, donor_m, base_kw, tokens, plus, minus):
        """share of the base score difference moved by each head and MLP; result [B, L, H], [B, L]"""
        order = ["x", "x2", "t", "t2"]
        p, m = order.index(plus), order.index(minus)
        heads = np.zeros((len(tokens), self.net.count, self.net.heads), np.float32)
        mlps = np.zeros((len(tokens), self.net.count), np.float32)
        start = self.net.pick(self.run(base, **base_kw)["final"], tokens)
        start = start[:, p] - start[:, m]
        for layer, head in self.every() if not SMALL else self.every()[-60:]:
            pick = self.net.pick(self.run(base, z=self.patch([(layer, head)], donor_z), **base_kw)["final"], tokens)
            heads[:, layer, head] = (start - pick[:, p] + pick[:, m]).cpu().numpy()
        for layer in range(self.net.count):
            pick = self.net.pick(self.run(base, m={layer: donor_m[layer]}, **base_kw)["final"], tokens)
            mlps[:, layer] = (start - pick[:, p] + pick[:, m]).cpu().numpy()
        return dict(heads=heads, mlps=mlps, start=start.cpu().numpy())

    def discover(self):
        items = self.chosen(0)
        say("discovery items", len(items))
        means, count, store = {}, 0, {}
        batches = self.batches(items)
        for batch in batches:
            tokens = self.tokens(batch)
            base, other = self.read(batch), self.read(batch, tool="t2")
            got_t2 = self.run(other, keep=("z", "m"))
            del other
            got_t = self.run(base, keep=("z", "m"))
            for got in (got_t, got_t2):
                for layer, z in self.donor(got).items():
                    means[layer] = means.get(layer, 0) + z.float().sum(0)
                count += len(batch)
            self.add(store, "tool", self.sweep(base, self.donor(got_t2), self.whole(got_t2), {}, tokens, "t", "t2"))
            say("tool sweep", batch[0]["shape"])
            second = self.read(batch, which="2")
            for name, kw in (("sum_hidden", dict(hide=base["tool"])), ("sum_copying", {})):
                got_s2 = self.run(second, keep=("z", "m"), **kw)
                self.add(store, name, self.sweep(base, self.donor(got_s2), self.whole(got_s2), kw, tokens, "x", "x2"))
                say(name, batch[0]["shape"])
            del second, base
            if self.key == "llama":
                continue
            pages = self.read(batch, layout="own_last", own="t2")
            for name, kw, plus in (("own_line", dict(own="x2", tool="t"), "t2"), ("own_tool", dict(own="t2", tool="x2"), "t")):
                got = self.run(self.read(batch, layout="own_last", **kw), keep=("z", "m"))
                self.add(store, name, self.sweep(pages, self.donor(got), self.whole(got), {}, tokens, plus, "x2"))
                say(name, batch[0]["shape"])
        self.pack("sweeps.npz", store)
        means = {layer: (z / count)[None].cpu() for layer, z in means.items()}
        torch.save(means, self.out / "means.pt")
        self.choose(store, batches, means)

    def whole(self, got):
        """MLP outputs, exchanged at all words of the last sentence"""
        return got["m"]

    def rank(self, store, name):
        effect = np.concatenate(store[name + "|heads"]).mean(0) / np.concatenate(store[name + "|start"]).mean()
        order = np.argsort(-effect.reshape(-1))
        return [(int(i // self.net.heads), int(i % self.net.heads)) for i in order], effect

    def choose(self, store, batches, means):
        choice = {}
        for name, hidden in (("tool", False), ("sum_hidden", True), ("own_line", False)):
            if name + "|heads" not in store:
                continue
            choice[name] = self.rank(store, name)[0][:300]
        curve = {}
        for k in range(1, MAX_COPY + 1):
            moved = []
            for batch in batches:
                tokens = self.tokens(batch)
                base, other = self.read_cached(batch, "ST"), self.read_cached(batch, "ST2")
                z = self.cached_donor(batch)
                a = self.net.pick(self.run(base)["final"], tokens)
                b = self.net.pick(self.run(other)["final"], tokens)
                c = self.net.pick(self.run(base, z=self.patch(choice["tool"][:k], z))["final"], tokens)
                gap = lambda s: (s[:, 2] - s[:, 3])
                moved.append(((gap(a) - gap(c)) / (gap(a) - gap(b)).mean()).cpu().numpy())
            curve[k] = float(np.concatenate(moved).mean())
            if curve[k] >= FLIP:
                break
        choice["copy"] = choice["tool"][:k]
        choice["curve"] = curve
        say("copy heads", k, "moved", round(curve[k], 3), choice["copy"])
        self.save("choice.json", choice)

    def read_cached(self, batch, name):
        if getattr(self, "held", None) is None or self.held[0] != (batch[0]["id"], name):
            self.held = None
            self.held = ((batch[0]["id"], name), self.read(batch, tool="t2" if name == "ST2" else "t"))
        return self.held[1]

    def cached_donor(self, batch):
        store = self.__dict__.setdefault("donors", {})
        if batch[0]["id"] not in store:
            store[batch[0]["id"]] = {k: v.cpu() for k, v in self.donor(self.run(self.read_cached(batch, "ST2"), keep=("z",))).items()}
        return store[batch[0]["id"]]

    # ---------- the fixed measurements (discovery set and held-out set) ----------
    def draws(self, copy, norms):
        """random sets: same number of heads in the same layers; and equally active heads anywhere"""
        rng = random.Random(5)
        taken = set(map(tuple, copy))
        same, active = [], []
        for d in range(DRAWS):
            pick = []
            for layer, heads in group(copy).items():
                free = [h for h in range(self.net.heads) if (layer, h) not in taken]
                pick += [(layer, h) for h in rng.sample(free, min(len(heads), len(free)))]
            same.append(pick)
            used, pick = set(taken), []
            for layer, head in copy:
                free = sorted((p for p in self.every() if p not in used), key=lambda p: abs(norms[p] - norms[layer, head]))[:8]
                chosen = rng.choice(free)
                used.add(chosen)
                pick.append(chosen)
            active.append(pick)
        return same, active

    def write(self, page, z=None, new=4, **kw):
        """greedy words of the reply"""
        rows = page["rows"]
        for k in range(new):
            got = self.net.reply(page["past"], rows, z=z, written=k, **kw)
            rows = torch.cat([rows, self.net.scores(got["final"]).argmax(-1)[:, None]], 1)
        return [self.net.tok.decode(r) for r in rows[:, -new:].tolist()]

    def measure(self, items, tag, wording=0):
        choice = json.loads((self.out / "choice.json").read_text())
        means = {k: v.to(self.net.device) for k, v in torch.load(self.out / "means.pt").items()}
        copy = [tuple(p) for p in choice["copy"]]
        store, texts, norms = {}, {}, 0
        for batch in self.batches(items):
            tokens = self.tokens(batch)
            B = len(batch)
            self.add(store, "id", {"": np.array([q["id"] for q in batch])})
            p = {"ST": self.read(batch, wording=wording), "S2T": self.read(batch, which="2", wording=wording)}
            got = {}
            for name in ("ST", "S2T"):
                for hidden in (False, True):
                    got[name + "h" * hidden] = self.run(p[name], hide=p[name]["tool"] if hidden else None, keep=("z", "m", "r"))
            for name, kw in (("ST2", dict(tool="t2")), ("S2T2", dict(which="2", tool="t2")), ("SX", dict(tool="x"))):
                page = self.read(batch, wording=wording, **kw)
                got[name] = self.run(page, keep=("z", "m", "r"))
                if name == "ST2":
                    got["ST2h"] = self.run(page, hide=page["tool"], keep=("z", "m", "r"))
                if name == "SX":
                    got["SX_cut"] = self.run(page, z=self.patch(copy, means))
                    texts.setdefault("right tool, heads out", []).extend(self.write(page, self.patch(copy, means)))
                del page
            for name, g in got.items():
                shown = {"ST2": ("t2",), "S2T2": ("t2",)}.get(name, ("t",))
                self.add(store, name, self.score(g["final"], tokens, shown))
                if "z" in g and g["z"]:
                    heads, mlps = self.net.parts(g, tokens)
                    lens = torch.stack([self.net.pick(g["r"][layer].float(), tokens) for layer in range(self.net.count)], 1)
                    self.add(store, name, dict(heads=heads.cpu().numpy().astype(np.float32), mlps=mlps.cpu().numpy(), lens=lens.cpu().numpy()))
            norms = norms + self.net.sizes(got["ST"]) * B
            # the copy heads taken away: from the last score only, from later parts only, from both
            for name in ("ST", "S2T"):
                cut = self.run(p[name], z=self.patch(copy, means))
                part = 0
                for layer, heads in group(copy).items():
                    now = got[name]["z"][layer][:, -1][:, heads].float()
                    part = part + self.net.write_out(layer, heads, now - means[layer][:, -1][:, heads].float())
                self.add(store, name + "_both", self.score(cut["final"], tokens))
                self.add(store, name + "_direct", self.score(got[name]["final"] - part, tokens))
                self.add(store, name + "_later", self.score(cut["final"] + part, tokens))
            shift = torch.roll(torch.arange(B), 1)
            swap = {layer: z[shift] for layer, z in self.donor(got["ST"]).items()}
            self.add(store, "ST_resample", self.score(self.run(p["ST"], z=self.patch(copy, swap))["final"], tokens))
            texts.setdefault("nothing changed", []).extend(self.write(p["ST"]))
            texts.setdefault("copy heads out", []).extend(self.write(p["ST"], self.patch(copy, means)))
            texts.setdefault("number hidden", []).extend(self.write(p["ST"], hide=p["ST"]["tool"]))
            # the state of the last word moved into another chat
            page = p["ST"]
            back = list(range(page["start"], page["past"][0][0].shape[2] + page["rows"].shape[1] - 1))
            for layer in range(self.net.count):
                for donor in ("S2T", "S2Th", "ST2", "ST", "STh"):
                    r = {layer: got[donor]["r"][layer]}
                    if donor in ("S2T", "S2Th", "ST2"):
                        self.add(store, f"swap|{donor}|{layer}", self.score(self.run(page, hide=page["tool"], r=r)["final"], tokens))
                    after = range(layer + 1, self.net.count)
                    self.add(store, f"alone|{donor}|{layer}", self.score(self.run(page, hide=back, hide_layers=after, r=r)["final"], tokens))
            del p, page
            say(tag, "main part", batch[0]["shape"])
        norms = norms / len(items)
        np.save(self.out / f"{tag}_norms.npy", norms)
        same, active = self.draws(copy, norms)
        self.pack(f"{tag}_main.npz", store)
        self.save(f"{tag}_texts.json", dict(texts=texts, items=[q for b in self.batches(items) for q in b]))
        if wording == 0:
            self.sets(items, tag, choice, means, copy, same, active)
            self.own(items, tag, copy, means, same)
            self.side(tag, copy, means, same, active)

    def sets(self, items, tag, choice, means, copy, same, active):
        """random sets, and the least set of heads"""
        store = {}
        rng = random.Random(9)
        ranking = [tuple(p) for p in choice["tool"]]
        mixed = self.every()
        rng.shuffle(mixed)
        everything = set(self.every())
        for batch in self.batches(items):
            tokens = self.tokens(batch)
            for name, kw in (("ST", {}), ("ST2", dict(tool="t2"))):
                page = self.read(batch, **kw)
                shown = ("t",) if name == "ST" else ("t2",)
                for kind, lists in (("same", same), ("active", active)):
                    for d, pairs in enumerate(lists):
                        self.add(store, f"{kind}|{d}|{name}", self.score(self.run(page, z=self.patch(pairs, means))["final"], tokens, shown))
                for k in KS:
                    for kind, order in (("rank", ranking), ("random", mixed)):
                        inside = set(order[:k])
                        self.add(store, f"only|{kind}|{k}|{name}", self.score(self.run(page, z=self.patch(sorted(everything - inside), means))["final"], tokens, shown))
                        self.add(store, f"without|{kind}|{k}|{name}", self.score(self.run(page, z=self.patch(sorted(inside), means))["final"], tokens, shown))
                self.add(store, f"only|none|0|{name}", self.score(self.run(page, z=self.patch(sorted(everything), means))["final"], tokens, shown))
                self.add(store, f"full|{name}", self.score(self.run(page)["final"], tokens, shown))
        self.pack(f"{tag}_sets.npz", store)
        say(tag, "sets done")

    def own(self, items, tag, copy, means, same):
        """a second line with a result on the page"""
        store = {}
        self.guard()
        self.net.lm.set_attn_implementation("eager")
        for batch in self.batches(items):
            tokens = self.tokens(batch)
            for layout in LAYOUTS[self.net.family]:
                for own, tool in ((None, "t"),) if layout == "plain" else (("x", "t"), ("t2", "t"), ("x2", "t"), ("t2", "x"), ("t2", "x2")):
                    page = self.read(batch, layout=layout, own=own, tool=tool)
                    hides = {"": None, "/tool hidden": page["tool"]}
                    if own:
                        hides["/own hidden"] = page["own"]
                    for label, hide in hides.items():
                        got = self.run(page, hide=hide, keep=("w", "z"))
                        name = f"{layout}|{own}|{tool}{label}"
                        self.add(store, name, self.score(got["final"], tokens))
                        w = torch.stack([got["w"][layer] for layer in range(self.net.count)], 1)
                        self.add(store, name, dict(att_tool=w[..., page["tool"]].sum(-1).numpy().astype(np.float32)))
                        if own:
                            self.add(store, name, dict(att_own=w[..., page["own"]].sum(-1).numpy().astype(np.float32)))
                        if own == "x2" and tool == "t" and not label:
                            from_own = self.donor(got)
                        if own == "t2" and tool == "x2" and not label:
                            from_tool = self.donor(got)
                    if layout != "plain":
                        self.add(store, f"{layout}|{own}|{tool}/heads out", self.score(self.run(page, z=self.patch(copy, means))["final"], tokens))
                        if own == "t2" and tool == "t":
                            for d in range(DRAWS):
                                self.add(store, f"{layout}|{own}|{tool}/random {d}", self.score(self.run(page, z=self.patch(same[d], means))["final"], tokens))
                    del page
                if layout == "plain":
                    continue
                page = self.read(batch, layout=layout, own="t2", tool="t")
                self.add(store, f"{layout}|patch own line, copy heads", self.score(self.run(page, z=self.patch(copy, from_own))["final"], tokens))
                self.add(store, f"{layout}|patch tool, copy heads", self.score(self.run(page, z=self.patch(copy, from_tool))["final"], tokens))
                for d in range(min(5, DRAWS)):
                    self.add(store, f"{layout}|patch own line, random {d}", self.score(self.run(page, z=self.patch(same[d], from_own))["final"], tokens))
                del page
            say(tag, "own line", batch[0]["shape"])
        self.net.lm.set_attn_implementation("sdpa")
        self.pack(f"{tag}_own.npz", store)

    def side(self, tag, copy, means, same, active):
        """what else breaks: a number and a town looked up, plain sums without a tool, ordinary text"""
        rng = random.Random(3 if tag.startswith("test") else 4)
        people = [f"{a} {b}" for a in FIRST for b in LAST]
        rng.shuffle(people)
        tasks = {"locker number": [], "home town": [], "sum without tool": []}
        for name in people[:40]:
            for what, value in (("locker number", str(rng.randint(100, 999))), ("home town", rng.choice(TOWNS))):
                messages = [{"role": "system", "content": N.SYSTEM}, {"role": "user", "content": f"Use the lookup tool to find the {what} of {name}. What is it?"},
                            self.net.call_message("lookup", f"{what} of {name}"), {"role": "tool", "content": f"Result: {value}"}]
                body, header = self.net.render(messages, N.LOOKUP)
                lead = " " if what == "home town" else ""
                tasks[what].append((self.net.ids(body + header), self.net.ids(f"The {what} of {name} is" + ("" if lead else " ")), self.net.ids(lead + value)[0]))
        for q in self.chosen(1 if tag.startswith("test") else 0)[:60]:
            body, header = self.net.render([{"role": "system", "content": N.SYS0}, {"role": "user", "content": f"What is {self.sum_text(q, '')}?"}])
            tasks["sum without tool"].append((self.net.ids(body + header), self.net.ids(f"The result of {self.sum_text(q, '')} is "), self.token(q["x"])))
        sets = {"nothing": [], "copy heads": copy, **{f"same layers {d}": same[d] for d in range(min(10, DRAWS))}, **{f"equally active {d}": active[d] for d in range(min(10, DRAWS))}}
        out = {}
        for task, rows in tasks.items():
            pages, total = [], {}
            for body, tail, answer in rows:
                past = self.net.read([body])
                got = self.net.reply(past, [tail], keep=("z",))
                pages.append((past, tail, answer))
                for layer, z in self.donor(got).items():
                    total[layer] = total.get(layer, 0) + z.float() / len(rows)
            self.guard()
            for name, pairs in sets.items():
                hits = []
                for past, tail, answer in pages:
                    got = self.net.reply(past, [tail], z=self.patch(pairs, total))
                    hits.append(int(self.net.scores(got["final"]).argmax(-1).item() == answer))
                out[f"{task}|{name}"] = hits
        total, seen = {}, 0
        rows = [self.net.ids(t) for t in TEXTS]
        for name, pairs in {"first": [], **sets}.items():
            losses = []
            for row in rows:
                self.net.clear()
                self.net.keep = frozenset(("z",)) if name == "first" else frozenset()
                self.net.z_set = {} if name == "first" else self.patch(pairs, total)
                x = torch.tensor([row], device=self.net.device)
                with torch.no_grad():
                    scores = self.net.lm(input_ids=x, use_cache=False).logits[0, :-1].float()
                losses.append(torch.nn.functional.cross_entropy(scores, x[0, 1:]).item())
                if name == "first":
                    for layer, z in self.net.got["z"].items():
                        total[layer] = total.get(layer, 0) + z[:, 1:].float().mean(1, keepdim=True) / len(rows)
            out[f"text loss|{name}"] = losses
        self.net.clear()
        self.save(f"{tag}_side.json", out)
        say(tag, "side tasks done", {k: round(float(np.mean(v)), 3) for k, v in out.items() if k.endswith(("|nothing", "|copy heads"))})


if __name__ == "__main__":
    study = Study(sys.argv[1])
    for stage in sys.argv[2:]:
        say("STAGE", stage)
        if stage == "check":
            study.check()
        if stage == "known":
            study.known()
        if stage == "discover":
            study.discover()
            study.measure(study.chosen(0), "disc")
        if stage == "measure":
            study.measure(study.chosen(0), "disc")
        if stage == "test":
            study.measure(study.chosen(1), "test")
        if stage == "test2":
            study.measure(study.chosen(1), "test2", 1)
    say("FINISHED")
