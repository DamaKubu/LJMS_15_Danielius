"""Does our data support the Platonic Representation Hypothesis? PREDICTIONS, written 28 Dec 2026 before the run.
Table of a model = cosines between the centred states of 120 English words (mean of 8 sentences), at 0.45 of the depth (fixed before).
Agreement of two models = rank correlation of the tables; also shared 10 nearest neighbours (the measure of the paper).
P1 trained models agree far more than untrained ones of the same design. FAILS if untrained ones reach half of it.
P2 within one family (Qwen2.5: 0.5, 1.5, 3, 7, 14B) the bigger model agrees more with models of OTHER families. FAILS if 14B is not above 0.5B, or if there is no order.
P3 over all models: lower loss on the same text goes with more agreement with other families. FAILS if the rank correlation is not negative.
P4 Gemma: either the family is different (all three Gemmas low), or only our measure (a few huge coordinates) hides the agreement."""
import gc, json, os, subprocess, sys, time
sys.path[:0] = ["../final_battery/scripts", "../shapes/scripts"]
os.environ.update(HF_HOME="../hf_cache", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import engines, numpy as np, torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
WANT = "CARD_WANT"
def free():
    a = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return float(a.split()[0]) / 1024
S = json.load(open("stimuli.json")); R = json.load(open("converge.json")) if os.path.exists("converge.json") else {}
LIST = [("qwen2.5-0.5b", 0), ("qwen2.5-1.5b", 0), ("qwen2.5-3b", 0), ("qwen2.5-7b", 0), ("qwen2.5-14b", 0), ("gemma3-4b", 0), ("gemma3-12b", 0), ("gemma2-9b", 0), ("llama3.1-8b", 0), ("qwen3-8b", 0),
        ("qwen2.5-1.5b", 1), ("qwen2.5-7b", 1), ("qwen2.5-3b", 1), ("gemma3-4b", 1), ("qwen2.5-0.5b", 1)]
def run(name, raw):
    key = name + ("|untrained" if raw else "")
    if key in R: return
    path = engines.snapshot("Qwen/Qwen2.5-0.5B-Instruct" if name == "qwen2.5-0.5b" else engines.MODELS[name]["repo"]); t = time.time()
    tok = AutoTokenizer.from_pretrained(path); torch.manual_seed(0)
    if raw:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"): m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path), torch_dtype=torch.bfloat16)
        torch.set_default_dtype(torch.float32)
    else:
        four = engines.MODELS.get(name, {}).get("bits") == 4 or "8b" in name
        kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)) if four else {}
        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map={"": 0}, **kw)
    m.eval(); acc = None
    with torch.no_grad():
        for f in S["frames"]:
            for i in range(0, 120, 24):
                ids = [tok(f + w)["input_ids"] for w in S["words"][i:i + 24]]; n = max(map(len, ids))
                x = torch.zeros(len(ids), n, dtype=torch.long); a = torch.zeros_like(x)
                for k, z in enumerate(ids): x[k, :len(z)] = torch.tensor(z); a[k, :len(z)] = 1
                h = m(input_ids=x.cuda(), attention_mask=a.cuda(), output_hidden_states=True, logits_to_keep=1).hidden_states
                last = torch.tensor([len(z) - 1 for z in ids]).cuda(); g = torch.stack([s[torch.arange(len(ids)).cuda(), last].float().cpu() for s in h], 1)
                if acc is None: acc = torch.zeros(120, len(h), g.shape[2])
                acc[i:i + 24] += g / len(S["frames"])
        nll = chars = 0
        for t_ in S["texts"]:
            x = tok(t_, return_tensors="pt")["input_ids"].cuda(); lg = m(input_ids=x).logits[0, :-1].float()
            nll += float(torch.nn.functional.cross_entropy(lg, x[0, 1:], reduction="sum")); chars += len(t_)
    if not torch.isfinite(acc).all(): raise RuntimeError("not finite")
    L = acc.shape[1] - 1
    np.savez_compressed("conv_" + key.replace("|", "_") + ".npz", **{str(q): acc[:, max(1, round(q * L))].half().numpy() if acc[:, max(1, round(q * L))].abs().max() < 6e4 else acc[:, max(1, round(q * L))].numpy() for q in (.15, .3, .45, .6, .8)})
    R[key] = dict(loss_per_char=nll / chars, layers=L, width=acc.shape[2]); json.dump(R, open("converge.json", "w"))
    print(time.strftime("%H:%M:%S"), key, R[key], round(time.time() - t), "s", flush=True)
if __name__ == "__main__":
    if os.path.exists(WANT): sys.exit("someone already asked for the card")
    open(WANT, "w").write("one_map")
    try:
        for name, raw in LIST:
            need = {"qwen2.5-0.5b": 3, "qwen2.5-1.5b": 5, "qwen2.5-3b": 8, "gemma3-4b": 11, "gemma3-12b": 11, "gemma2-9b": 10, "qwen2.5-14b": 12, "llama3.1-8b": 8, "qwen3-8b": 8, "qwen2.5-7b": 16}.get(name, 17)
            t = time.time()
            while free() < need and time.time() - t < 60: time.sleep(5)
            if free() < need: print("no room", name, round(free(), 1), flush=True); continue
            try: run(name, raw)
            except Exception as e: print("FAILED", name, raw, repr(e)[:300], flush=True)
            gc.collect(); torch.cuda.empty_cache()
    finally: os.remove(WANT)
    print("ALL DONE", flush=True)
