"""python langs.py MODEL OUT [--cpu] [--log]   States of the 120 words in 12 languages after every layer, mean over 8 sentences: main (English sentences), then own (sentences of the language itself).
Saves OUT/MODEL.main.pt and OUT/MODEL.own.pt: x [12, 120, layers, d] in 16 bit, divided by scale[layer]. On the PC it first makes the file of studies 1 and 2 (runs\\night) if it is not there, so that every model is loaded once."""
import setup
import argparse
import os
import time

import torch

import langs_words as LW
import shapes
from setup import PC, ROOT, say

NIGHT = os.path.join("runs", "night")
seen_others = setup.others


def not_held():
    """our other jobs, without the plant_judge queue that hold.py has suspended"""
    import psutil
    left = []
    for pid, text in seen_others():
        try:
            p = psutil.Process(pid)
            if "queue_run.py" in " ".join(p.cmdline()) and p.status() == psutil.STATUS_STOPPED:
                continue
        except psutil.Error:
            continue
        left.append((pid, text))
    return left


setup.others = not_held


class Study(shapes.Study):
    """The scan of Falcon3-Mamba on the card gives slightly different numbers each time (the exact checks of shapes.py cannot hold, nothing is planted here). For it the check is: two equal passes, and a text alone against the same text in a batch, differ by less than 2 % of the length of the states at every layer."""

    def check(self):
        if self.e.kind != "fmamba":
            return super().check()
        ids = [self.e.ids(z) for z in ("The word is bread.", "Today is Monday, and here is a much longer line about nothing in particular.", "She wrote: two")]
        seen = []
        for group in ([0, 1, 2], [0, 1, 2], [0]):
            now = {}
            self.b.forward(self.pad(ids, group), None, None, lambda n, s: now.__setitem__(n, s[0, :len(ids[0])].float().cpu()))
            seen.append(now)
        out = {}
        for name, k in (("repeat", 1), ("batch", 2)):
            out[name] = max(float((seen[k][n] - seen[0][n]).norm() / seen[0][n].norm()) for n in range(self.b.count))
        say("CHECK, relative", {k: f"{z:.2g}" for k, z in out.items()})
        if not max(out.values()) < 0.02:
            raise RuntimeError("a check failed")
        return out


def save(study, name, frames):
    path = os.path.join(study.folder, f"{study.a.model}.{name}.pt")
    if os.path.exists(path):
        say(name, "is there")
        return
    t = time.time()
    x = study.means([[[f + w for f in frames[lang]] for lang in LW.LANGS for w in LW.WORDS[lang]]])[0]
    if not torch.isfinite(x).all():
        raise RuntimeError("states not finite")
    scale = x.abs().amax((0, 2)) / 1000
    x = (x / scale[None, :, None]).half().reshape(len(LW.LANGS), 120, x.shape[1], x.shape[2])
    pieces = [[len(study.e.ids("The word is " + w)) - len(study.e.ids("The word is")) for w in LW.WORDS[lang]] for lang in LW.LANGS]
    torch.save(dict(x=x, scale=scale, langs=LW.LANGS, five=study.five, pieces=pieces, kind=study.e.kind, group=study.e.spec["group"]), path + ".part")
    os.replace(path + ".part", path)
    say(name, f"done in {(time.time() - t) / 60:.1f} min, {os.path.getsize(path) / 2 ** 20:.0f} MiB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--log", action="store_true")
    a = p.parse_args()
    a.tiny = None
    if a.log:
        setup.log_to(os.path.join(ROOT, a.out, a.model + ".log"))
    study = Study(a)
    if PC:
        study.folder = os.path.join(ROOT, NIGHT)
        study.run()
        study.folder = os.path.join(ROOT, a.out)
    else:
        study.check()
    save(study, "main", {lang: LW.FRAMES_EN for lang in LW.LANGS})
    save(study, "own", LW.OWN)
    say("LANGS DONE", a.model)


if __name__ == "__main__":
    with torch.no_grad():
        main()
