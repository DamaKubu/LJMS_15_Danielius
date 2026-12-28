"""python lang_states.py REPO OUT: states of 360 words, 8 English frames, every layer, float32, one text at a time length-grouped"""
import sys, os
os.environ.update(HF_HUB_OFFLINE="1")
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "../shapes/scripts")
import words as W
repo, out = sys.argv[1:]
tok = AutoTokenizer.from_pretrained(repo)
net = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
frames = W.FRAMES["en"][0] + W.FRAMES["en"][1]
words = W.EN + W.ES + W.LT
X = None
with torch.no_grad():
    for f, fr in enumerate(frames):
        ids = [tok(f"{fr} {w}")["input_ids"] for w in words]
        for n in sorted({len(i) for i in ids}):
            who = [k for k, i in enumerate(ids) if len(i) == n]
            h = net.model(torch.tensor([ids[k] for k in who]), output_hidden_states=True).hidden_states
            if X is None:
                X = np.zeros((len(frames), len(words), len(h), h[0].shape[-1]), np.float32)
            for l, s in enumerate(h):
                X[f, who, l] = s[:, -1].numpy()
        print(fr, flush=True)
np.save(out, X)
