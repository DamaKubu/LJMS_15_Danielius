"""Does the map form during training? Pythia 70M, 410M, 1.4B at 8 moments. PREDICTIONS, written 28 Dec 2026 before the run:
T1 agreement with the 9 fixed outside models is about 0 at step 0 and rises with training. FAILS if the last is not above step 1000, or no order (rank corr of step and agreement below 0.8).
T2 at the end the bigger model agrees more (1.4B > 410M > 70M)."""
import gc, json, os, subprocess, sys, time
sys.path[:0] = ["../final_battery/scripts", "../shapes/scripts"]
os.environ.update(HF_HOME="../hf_cache", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import engines, numpy as np, torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
WANT = "CARD_WANT"
def free():
    a = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return float(a.split()[0]) / 1024
S = json.load(open("stimuli.json")); R = json.load(open("pythia.json")) if os.path.exists("pythia.json") else {}
STEPS = [0, 64, 512, 1000, 3000, 10000, 40000, 143000]
def run(name, raw):
    key = name + ("|untrained" if raw else "")
    if key in R: return
    t = time.time(); m_, st = name.split("@")
    hub = os.path.join(os.environ["HF_HOME"], "hub", "models--EleutherAI--" + m_)
    path = os.path.join(hub, "snapshots", open(os.path.join(hub, "refs", "step" + st)).read().strip())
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
                h = m(input_ids=x.cuda(), attention_mask=a.cuda(), output_hidden_states=True, ).hidden_states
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
    R[key] = dict(loss_per_char=nll / chars, layers=L, width=acc.shape[2]); json.dump(R, open("pythia.json", "w"))
    print(time.strftime("%H:%M:%S"), key, R[key], round(time.time() - t), "s", flush=True)
if __name__ == "__main__":
    t = time.time()
    while os.path.exists(WANT) and time.time() - t < 1200: time.sleep(5)
    if os.path.exists(WANT): sys.exit("someone already asked for the card")
    open(WANT, "w").write("one_map")
    try:
        t = time.time()
        while free() < 6 and time.time() - t < 60: time.sleep(5)
        for m in ("pythia-70m", "pythia-410m", "pythia-1.4b"):
            for s_ in STEPS:
                try: run(f"{m}@{s_}", 0)
                except Exception as e: print("FAILED", m, s_, repr(e)[:300], flush=True)
                gc.collect(); torch.cuda.empty_cache()
    finally: os.remove(WANT)
    print("ALL DONE", flush=True)
