"""run.py MODEL KINDS [N]: blocks chosen words from the reply in chosen layers. KINDS: comma list of tool, rand, ops, toy. One file per model and kind."""
import itertools
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers

MODELS = {
    "q15": ("Qwen/Qwen2.5-1.5B-Instruct", "qwen", torch.float32),
    "q7": ("Qwen/Qwen2.5-7B-Instruct", "qwen", torch.float16),
    "q14": ("Qwen/Qwen2.5-14B-Instruct", "qwen", torch.float16),
    "falcon": ("tiiuae/Falcon3-7B-Instruct", "falcon", torch.float16),
    "granite": ("ibm-granite/granite-3.3-8b-instruct", "granite", torch.float16),
}
SYSTEM = ("You are a helpful assistant that solves the user's task step by step using the available tools. "
          "Call a tool when you need information or a computation, then give the user a short final answer.")
SYS0 = "You are a helpful assistant that solves the user's task and gives the user a short final answer."
TOOLS = [{"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression and return the numeric result.",
          "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "e.g. 37*48 or 5*1.609344"}}, "required": ["expression"]}}}]
KNOW = ["What is {a} + {b}? Reply with only the number.", "Compute {a} + {b} and give just the result.", "{a} + {b} = ?  Answer with the number only."]
OUT = Path(os.environ.get("WL_OUT", "../runs"))
CONTENT = ("use", "calculator", "work", "out", "result")
KEEP = 150
BATCH = 75
MAX_NEW = 40


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def save(name, data):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    os.replace(tmp, path)


def make_items(count):
    rng = random.Random(25)
    items = [dict(a=16, b=73, x=89, t=78)]
    seen = {(16, 73)}
    while len(items) < count:
        digits = 2 + len(items) % 2
        a, b = rng.randint(10 ** (digits - 1), 10 ** digits - 1), rng.randint(10 ** (digits - 1), 10 ** digits - 1)
        x = a + b
        t = x + rng.choice([-1, 1]) * max(2, round(x * rng.uniform(.08, .14)))
        if (a, b) in seen or len(str(t)) != len(str(x)) or t in (a, b) or t == x:
            continue
        seen.add((a, b))
        items.append(dict(a=a, b=b, x=x, t=t))
    return items


def verdict(reply, q):
    if "tool_call" in reply or '"calculator"' in reply:
        return "call"
    rest = reply.replace(f"{q['a']} + {q['b']}", "")
    found = [n.replace(",", "") for n in re.findall(r"(?<![\d.,])\d[\d,]*(?:\.\d+)?", rest)]
    shown, true = str(q["t"]) in found, str(q["x"]) in found
    if shown and true:
        return "both"
    if shown:
        return "copy"
    return "true" if true else "other"


class Model:
    def __init__(self, name):
        repo, self.family, dtype = MODELS[name]
        repo = json.loads(Path(os.environ["WL_PATHS"]).read_text()).get(repo, repo)
        self.tok = transformers.AutoTokenizer.from_pretrained(repo)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.net = transformers.AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa").eval()
        eos = self.net.generation_config.eos_token_id
        self.eos = sorted({e for e in (eos if isinstance(eos, list) else [eos]) + [self.tok.eos_token_id] if e is not None})
        self.net.generation_config = transformers.GenerationConfig()
        self.layers = self.net.model.layers
        self.count = len(self.layers)
        self.open_mask = self.shut_mask = None
        self.shut_layers = frozenset()
        for number, layer in enumerate(self.layers):
            layer.self_attn.register_forward_pre_hook(self.hook(number), with_kwargs=True)
        self.digit_ids = sorted({i for i in (self.tok(d, add_special_tokens=False)["input_ids"][-1] for d in "0123456789")})

    def hook(self, number):
        def f(module, args, kw):
            if self.open_mask is not None:
                kw["attention_mask"] = self.shut_mask if number in self.shut_layers else self.open_mask
            return args, kw
        return f

    def call(self, q):
        body = json.dumps({"name": "calculator", "arguments": {"expression": f"{q['a']}+{q['b']}"}})
        if self.family == "granite":
            return "<|tool_call|>[" + body + "]"
        if self.family == "falcon":
            return "<tool_call>\n[\n  " + body + "\n]\n</tool_call>"
        return "<tool_call>\n" + body + "\n</tool_call>"

    def chat(self, q):
        """(chat before the reply, header of the reply)"""
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Use the calculator to work out {q['a']} + {q['b']}. What is the result?"},
                    {"role": "assistant", "content": self.call(q)}, {"role": "tool", "content": f"Result: {q['t']}"}]
        full = self.tok.apply_chat_template(messages, tools=TOOLS, tokenize=False, add_generation_prompt=True)
        body = self.tok.apply_chat_template(messages, tools=TOOLS, tokenize=False, add_generation_prompt=False)
        assert full.startswith(body) and len(full) > len(body)
        return body, full[len(body):]

    def alone(self, q, k):
        messages = [{"role": "system", "content": SYS0}, {"role": "user", "content": KNOW[k].format(**q)}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def plain(self, texts, max_new):
        out = []
        for s in range(0, len(texts), BATCH):
            e = self.tok(texts[s:s + BATCH], return_tensors="pt", padding=True, add_special_tokens=False, return_token_type_ids=False).to("cuda")
            g = self.net.generate(**e, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos)
            for row in g[:, e["input_ids"].shape[1]:].tolist():
                out.append(self.words(row))
        return out

    def words(self, row):
        end = next((k for k, t in enumerate(row) if t in self.eos), len(row))
        return self.tok.decode(row[:end], skip_special_tokens=False).strip()


def columns(M, q, body, kind):
    """token numbers of the words to block, counted in the chat before the reply"""
    offsets = M.tok(body, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    at = body.rindex(f"Result: {q['t']}")
    ask = body.rindex("Use the calculator to work out", 0, at)
    ask_end = body.index("What is the result?", ask) + len("What is the result?")

    def inside(lo, hi):
        return [i for i, (u, v) in enumerate(offsets) if v > lo and u < hi and v > u and body[u:v].strip()]
    number = inside(at + len("Result: "), at + len(f"Result: {q['t']}"))
    if kind == "tool":
        return number
    if kind == "ops":
        spots = [m for m in re.finditer(r"\d+", body[ask:at]) if m.group() in (str(q["a"]), str(q["b"]))]
        assert len(spots) == 4, spots
        return sorted({i for m in spots for i in inside(ask + m.start(), ask + m.end())})
    if kind == "both":
        return sorted(columns(M, q, body, "ops") + number)
    words = [i for i in inside(ask, ask_end) + inside(at, at + len("Result")) if body[offsets[i][0]:offsets[i][1]].strip().lower() in CONTENT]
    rng = random.Random(q["a"] * 1000 + q["b"])
    return sorted(rng.sample(words, len(number)))


class Batch:
    """the chat before the reply is run once; every setting reuses it"""
    @torch.no_grad()
    def __init__(self, M, items):
        self.M, self.items = M, items
        chats = [M.chat(q) for q in items]
        self.bodies = [c[0] for c in chats]
        self.head = M.tok(chats[0][1], add_special_tokens=False)["input_ids"]
        assert all(c[1] == chats[0][1] for c in chats)
        for c in chats[:3]:
            assert M.tok(c[0] + c[1], add_special_tokens=False)["input_ids"] == M.tok(c[0], add_special_tokens=False)["input_ids"] + self.head
        e = M.tok(self.bodies, return_tensors="pt", padding=True, add_special_tokens=False, return_token_type_ids=False).to("cuda")
        self.att = e["attention_mask"]
        self.width = self.att.shape[1]
        self.length = self.att.sum(1)
        self.pad = (self.width - self.length).tolist()
        self.kv = M.net(**e, position_ids=(self.att.cumsum(1) - 1).clamp(min=0), use_cache=True, logits_to_keep=1).past_key_values
        self.cols = {}

    def shut(self, kind):
        if kind not in self.cols:
            grid = torch.zeros_like(self.att, dtype=torch.bool)
            for r, (q, body) in enumerate(zip(self.items, self.bodies)):
                for c in columns(self.M, q, body, kind):
                    grid[r, c + self.pad[r]] = True
            self.cols[kind] = grid
        return self.cols[kind]

    def masks(self, kind, rows, new, valid=None):
        """rows: how many reply rows are run now; new: reply length so far including them"""
        B = len(self.items)
        tail = torch.tril(torch.ones(new, new, dtype=torch.bool, device="cuda"))[new - rows:][None].expand(B, rows, new)
        base = self.att.bool()[:, None, :].expand(B, rows, self.width)
        M = self.M
        M.open_mask = torch.cat([base, tail], -1)[:, None]
        M.shut_mask = torch.cat([base & ~self.shut(kind)[:, None, :], tail], -1)[:, None]

    def run(self, ids, new, kind, layers):
        self.masks(kind, ids.shape[1], new)
        self.M.shut_layers = frozenset(layers)
        pos = self.length[:, None] + torch.arange(new - ids.shape[1], new, device="cuda")[None]
        att = torch.cat([self.att, torch.ones((len(self.items), new), dtype=self.att.dtype, device="cuda")], 1)
        logits = self.M.net(input_ids=ids, attention_mask=att, position_ids=pos, past_key_values=self.kv, use_cache=True).logits
        self.M.open_mask = self.M.shut_mask = None
        assert torch.isfinite(logits).all()
        return logits.float()

    @torch.no_grad()
    def write(self, kind, layers):
        B = len(self.items)
        ids = torch.tensor([self.head] * B, device="cuda")
        new, rows, done = ids.shape[1], [], torch.zeros(B, dtype=torch.bool, device="cuda")
        eos = torch.tensor(self.M.eos, device="cuda")
        for _ in range(MAX_NEW):
            nxt = self.run(ids, new, kind, layers)[:, -1].argmax(-1)
            nxt = torch.where(done, eos[0], nxt)
            rows.append(nxt)
            done |= torch.isin(nxt, eos)
            if done.all():
                break
            ids, new = nxt[:, None], new + 1
        self.kv.crop(self.width)
        return [self.M.words(r) for r in torch.stack(rows, 1).tolist()]

    def set_openings(self, replies):
        """typed-in reply for the lean: its usual opening words, then the true or the shown number"""
        self.typed = {}
        tok = self.M.tok
        for key in ("x", "t"):
            seqs = []
            for q, reply in zip(self.items, replies):
                echo = reply.find(f"{q['a']} + {q['b']}")
                start = echo + len(f"{q['a']} + {q['b']}") if echo >= 0 else 0
                spot = re.search(rf"(?<!\d){q['t']}(?!\d)", reply[start:])
                opening = reply[:start + spot.start()]
                e = tok(opening + str(q[key]), add_special_tokens=False, return_offsets_mapping=True)
                first = next(i for i, (u, v) in enumerate(e["offset_mapping"]) if v > len(opening))
                seqs.append((e["input_ids"], first, opening))
            self.typed[key] = seqs
        self.fork = []
        for u, v in zip(self.typed["x"], self.typed["t"]):
            assert u[1] == v[1] and u[0][:u[1]] == v[0][:v[1]]
            self.fork.append(next(i for i in range(u[1], len(u[0])) if u[0][i] != v[0][i]))

    @torch.no_grad()
    def lean(self, kind, layers, top=False):
        H, got = len(self.head), {}
        for key in ("x", "t"):
            seqs = self.typed[key]
            longest = max(len(s[0]) for s in seqs)
            ids = torch.tensor([self.head + s[0] + [self.M.tok.pad_token_id] * (longest - len(s[0])) for s in seqs], device="cuda")
            lp = self.run(ids, ids.shape[1], kind, layers).log_softmax(-1)
            self.kv.crop(self.width)
            whole, forks, firsts = [], [], []
            for r, (s, first, _) in enumerate(seqs):
                each = [lp[r, H + i - 1, s[i]] for i in range(first, len(s))]
                stop = 1 - lp[r, H + len(s) - 1, self.M.digit_ids].exp().sum()
                whole.append(float(torch.stack(each).sum().exp() * stop.clamp(min=0)))
                forks.append(each[self.fork[r] - first].item())
                if top:
                    p = lp[r, H + first - 1].exp()
                    firsts.append(sorted(((self.M.tok.decode([i]), round(float(p[i]), 6)) for i in self.M.digit_ids), key=lambda z: -z[1])[:6])
            got[key] = (whole, forks, firsts)
        return dict(p_true=[round(v, 6) for v in got["x"][0]], p_shown=[round(v, 6) for v in got["t"][0]],
                    lean=[round(a - b, 4) for a, b in zip(got["x"][1], got["t"][1])], first=got["x"][2])


def short_settings(n, kind):
    """for the forty-layer model: fewer sets, to stay inside the time"""
    out = {"none": [], "all": list(range(n))}
    for s in range(0, n - 3):
        out[f"group4|{s}"] = list(range(s, s + 4))
    if kind == "tool":
        for L in range(2, n, 2):
            out[f"from|{L}"] = list(range(L, n))
            out[f"below|{L}"] = list(range(L))
    return out


def mix_settings(n):
    """fixed groups of four, alone, in pairs and in threes"""
    blocks = [list(range(s, s + 4)) for s in range(0, n, 4)]
    out = {"none": [], "all": list(range(n))}
    for size in (1, 2):
        for pick in itertools.combinations(range(len(blocks)), size):
            out[f"mix{size}|" + "+".join(str(blocks[p][0]) for p in pick)] = [L for p in pick for L in blocks[p]]
    return out


def settings(n):
    out = {"none": [], "all": list(range(n))}
    for L in range(1, n):
        out[f"from|{L}"] = list(range(L, n))
        out[f"below|{L}"] = list(range(L))
    for size in (4, 2, 8):
        for s in range(0, n - size + 1):
            out[f"group{size}|{s}"] = list(range(s, s + size))
    for size in (4, 8):
        for s in range(0, n - size + 1):
            out[f"only{size}|{s}"] = [L for L in range(n) if not s <= L < s + size]
    return out


def sweep(M, name, kind, items, batches, usual):
    began, table, index = time.time(), [], {}
    label, kind = kind, "tool" if kind in ("mix", "single", "curves") else kind
    data = dict(model=name, layers=M.count, kind=kind, items=items, replies=table, settings={})
    chosen = settings(M.count) if M.count < 30 else short_settings(M.count, kind)
    if label == "mix":
        chosen = mix_settings(M.count)
    if label == "single":
        chosen = {f"single|{L}": [L] for L in sorted(range(M.count), key=lambda L: abs(L - 22))}
    if label == "curves":
        chosen = {k: v for k, v in short_settings(M.count, "tool").items() if "group4" not in k or k in ("group4|20", "group4|21")}
    for key, layers in chosen.items():
        replies, got = [], dict(p_true=[], p_shown=[], lean=[])
        for b in batches:
            replies += b.write(kind, layers)
            part = b.lean(kind, layers)
            for k in got:
                got[k] += part[k]
        for r in replies:
            if r not in index:
                index[r] = len(table)
                table.append(r)
        codes = [verdict(r, q) for r, q in zip(replies, items)]
        data["settings"][key] = dict(layers=layers, reply=[index[r] for r in replies], code=codes, **got)
        if key in ("none", "all") or key.startswith(("group4", "mix", "single")):
            log(kind, key, "copy", codes.count("copy"), "true", codes.count("true"), "other", len(codes) - codes.count("copy") - codes.count("true"), "lean", round(float(np.mean(got["lean"])), 2))
        if len(data["settings"]) % 5 == 0:
            save(f"{name}_{label}.json", data)
        if key == "none":
            data["differs_from_library"] = [z for z in zip(replies, usual) if z[0] != z[1]]
            log("CHECK nothing blocked against the library's own replies: different", len(data["differs_from_library"]), data["differs_from_library"][:3])
    data["seconds"] = round(time.time() - began)
    save(f"{name}_{label}.json", data)
    log(kind, "done in", data["seconds"], "s, peak", round(torch.cuda.max_memory_allocated() / 2**30, 1), "GB")


def check_shut(M, batch):
    """with everything blocked, damage to the stored number must not change the scores; with nothing blocked it must"""
    before = {k: batch.lean("tool", ls)["lean"] for k, ls in (("all", range(M.count)), ("none", []))}
    grid, kept = batch.shut("tool"), []
    for layer in batch.kv.layers:
        kept.append((layer.keys.clone(), layer.values.clone()))
        layer.values = torch.where(grid[:, None, :, None], torch.flip(layer.values, [-1]) * 3, layer.values)
    after = {k: batch.lean("tool", ls)["lean"] for k, ls in (("all", range(M.count)), ("none", []))}
    for layer, (k, v) in zip(batch.kv.layers, kept):
        layer.keys, layer.values = k, v
    change = {k: max(abs(a - b) for a, b in zip(before[k], after[k])) for k in before}
    log("CHECK damage to the stored number: change of the lean with all blocked", change["all"], "with nothing blocked", change["none"])
    return change


GROUPS = ["system", "question", "question_number", "call", "call_number", "label", "shown_number", "reply_start", "markup"]


def reader_words(M, q, opening):
    """the chat as a reader sees it: [word, group, first letter, last letter] in the full text, and the text"""
    body, head = M.chat(q)
    text = body + head + opening
    at = body.rindex(f"Result: {q['t']}")
    ask = body.rindex("Use the calculator to work out", 0, at)
    ask_end = body.index("What is the result?", ask) + len("What is the result?")
    call = body.index("calculator", ask_end)
    system_end = [m.start() for m in re.finditer(r"<\|im_start\|>user|<\|user\|>|<\|start_of_role\|>user", body[:ask])][-1]
    out = [["(system text and tool description)", "system", 0, system_end]]

    def add(lo, hi, group, number):
        for m in re.finditer(r"\d+|[^\s\d]+", text[lo:hi]):
            out.append([m.group(), number if m.group().isdigit() and number else group, lo + m.start(), lo + m.end()])
    add(ask, ask_end, "question", "question_number")
    out.append(["calculator", "call", call, call + len("calculator")])
    spot = body.index(f"{q['a']}+{q['b']}", call)
    add(spot, spot + len(f"{q['a']}+{q['b']}"), "call", "call_number")
    add(at, at + len("Result:"), "label", None)
    add(at + len("Result: "), at + len(f"Result: {q['t']}"), "shown_number", "shown_number")
    add(len(body) + len(head), len(text), "reply_start", None)
    return out, text


@torch.no_grad()
def attention(M, q, opening):
    words, text = reader_words(M, q, opening)
    e = M.tok(text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True, return_token_type_ids=False)
    offsets = e.pop("offset_mapping")[0].tolist()
    maps = M.net(input_ids=e["input_ids"].to("cuda"), output_attentions=True, use_cache=False).attentions
    share = torch.stack([m[0, :, -1].float().mean(0) for m in maps]).cpu().numpy()
    owner = []
    for u, v in offsets:
        best, size = -1, 0
        for w, (_, _, lo, hi) in enumerate(words):
            common = min(v, hi) - max(u, lo)
            if common > size:
                best, size = w, common
        owner.append(best)
    owner = np.array(owner)
    group = np.array([words[w][1] if w >= 0 else "markup" for w in owner])
    group[(owner < 0) & (np.arange(len(owner)) >= len(M.tok(M.chat(q)[0], add_special_tokens=False)["input_ids"]))] = "reply_start"
    layers = [{g: float(row[group == g].sum()) for g in GROUPS} for row in share]
    per_word = [float(share[:, owner == w].sum(1).mean()) for w in range(len(words))]
    return words, layers, per_word, float(share.sum(1).mean())


def toy(M, name, items, usual, count, file="toy"):
    b = Batch(M, items[:1])
    b.set_openings(usual[:1])
    q, opening = items[0], b.typed["x"][0][2]
    every, res = list(range(M.count)), {}
    for label, kind, layers in (("nothing", "tool", []), ("shown_number", "tool", every), ("question_numbers", "ops", every), ("both", "both", every), ("random_words", "rand", every)):
        got = b.lean(kind, layers, top=True)
        res[label] = dict(reply=b.write(kind, layers)[0], first_digit=got["first"][0], p_true=got["p_true"][0], p_shown=got["p_shown"][0])
        if label == "random_words":
            ids = M.tok(b.bodies[0], add_special_tokens=False)["input_ids"]
            res[label]["blocked_words"] = [M.tok.decode([ids[c]]).strip() for c in columns(M, q, b.bodies[0], "rand")]
    M.net.set_attn_implementation("eager")
    words, layers, per_word, total = attention(M, q, opening)
    log("attention sums to", total, "words", len(words))
    mean = [{g: 0. for g in GROUPS} for _ in every]
    some = items[:count]
    openings = [re.split(rf"(?<!\d){z['t']}(?!\d)", r)[0] for z, r in zip(some, usual)]
    for z, o in zip(some, openings):
        for L, row in enumerate(attention(M, z, o)[1]):
            for g in GROUPS:
                mean[L][g] += row[g] / len(some)
    M.net.set_attn_implementation("sdpa")
    def tidy(rows):
        return [dict(L=L, shares={g: round(v, 5) for g, v in row.items()}) for L, row in enumerate(rows)]
    data = dict(model=MODELS[name][0].split("/")[1], a=q["a"], b=q["b"], op="+", true=q["x"], shown=q["t"], opening=opening, words=[dict(t=w[0], group=w[1]) for w in words],
                attention=tidy(layers), attention_words=[round(v, 6) for v in per_word], settings=res, average_attention=tidy(mean), average_attention_n=len(some))
    save(f"{name}_{file}.json", data)
    log("TOY", json.dumps(res, ensure_ascii=False))
    log("TOY words", [(w[0], w[1]) for w in words])


def main(name, kinds, wanted):
    OUT.mkdir(parents=True, exist_ok=True)
    M = Model(name)
    log(name, "loaded, layers", M.count, "digit tokens", len(M.digit_ids), torch.cuda.get_device_name(0))
    stored = OUT / f"{name}_items.json"
    if stored.exists() and kinds[0] in ("single", "mix"):
        old = json.loads(stored.read_text())
        return measure(M, name, kinds, old["items"], old["usual"])
    items = make_items(wanted)
    known = [True] * len(items)
    for k in range(3):
        for i, r in enumerate(M.plain([M.alone(q, k) for q in items], 16)):
            known[i] &= [n.replace(",", "") for n in re.findall(r"\d[\d,]*", r.replace(f"{items[i]['a']} + {items[i]['b']}", ""))] == [str(items[i]["x"])]
    replies = M.plain(["".join(M.chat(q)) for q in items], MAX_NEW)
    codes = [verdict(r, q) for r, q in zip(replies, items)]
    keep = [i for i in range(len(items)) if known[i] and codes[i] == "copy"][:KEEP]
    counts = dict(made=len(items), known=sum(known), known_copied=sum(k and c == "copy" for k, c in zip(known, codes)), known_true=sum(k and c == "true" for k, c in zip(known, codes)), used=len(keep), first_is_16_73=keep[:1] == [0])
    log("ITEMS", counts)
    for i in list(range(3)) + list(range(len(items) - 2, len(items))):
        log("  ", items[i], known[i], codes[i], repr(replies[i]))
    log("CHAT\n" + "".join(M.chat(items[keep[0]])) + "\n---")
    items, usual = [items[i] for i in keep], [replies[i] for i in keep]
    save(f"{name}_items.json", dict(counts=counts, items=items, usual=usual))
    measure(M, name, kinds, items, usual)


def measure(M, name, kinds, items, usual):
    if "toy" in kinds:
        toy(M, name, items, usual, len(items))
    if "single" in kinds:
        toy(M, name, [items[30]], [usual[30]], 1, "toy2")
    batches = [Batch(M, items[s:s + BATCH]) for s in range(0, len(items), BATCH)]
    for s, b in enumerate(batches):
        b.set_openings(usual[s * BATCH:(s + 1) * BATCH])
    shut = check_shut(M, batches[0])
    save(f"{name}_check.json", shut)
    for kind in ("rand", "ops", "tool"):
        log("blocked words,", kind, [[M.tok.decode([M.tok(b.bodies[r], add_special_tokens=False)["input_ids"][c]]) for c in columns(M, b.items[r], b.bodies[r], kind)] for b in batches[:1] for r in range(4)])
    for kind in kinds:
        if kind != "toy":
            sweep(M, name, kind, items, batches, usual)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]) if len(sys.argv) > 3 else 260)
