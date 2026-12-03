"""Checks of `inkling serve`'s n > 1 (several samples of one prompt). Run on the Mac:

    python3 -I multi_test.py BINARY MODEL

- each sample of an n > 1 request is, token for token, the n = 1 reply with the seed its e line reports
  (also with a thinking budget that triggers, and a token limit that cuts)
- the e lines carry finite entropy statistics, and the E line the totals
- a cancel during the second sample ends the request with E cancel
- n = 1 after an n > 1 request still gives the same reply as before it (the prompt's state is intact)
- requests that can't run n > 1 (top_k, top_p, n out of range) get an F line

INKSERVE_TEST_REF=drafter.gguf runs the engine with DSpark. n = 1 then decodes speculatively, with another random stream,
so the samples are not compared with n = 1 replies; n = 1 before and after the n > 1 requests must still agree (the drafter's
state is intact). Standard library only.
"""
import math
import os
import subprocess
import sys

BIN, MODEL = sys.argv[1], sys.argv[2]
REF = ["--ref", os.environ["INKSERVE_TEST_REF"]] if os.environ.get("INKSERVE_TEST_REF") else []
M64 = (1 << 64) - 1


def sample_seed(seed, i):
    if i == 0:
        return seed
    z = (seed + i * 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


class Engine:
    def __init__(self):
        self.p = subprocess.Popen([BIN, "serve", "-m", MODEL, "-c", "8192"] + REF, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.p.stdout.readline()

    def send(self, prompt, **kw):
        body = prompt.encode()
        fields = " ".join(f"{k}={v}" for k, v in kw.items())
        self.p.stdin.write(f"G {fields} len={len(body)}\n".encode() + body)
        self.p.stdin.flush()

    def gen(self, prompt, cancel_at=None, **kw):
        """-> (samples: {i: [tokens]}, ends: {i: {fields}}, end: {fields}). n = 1 replies are sample 0."""
        self.send(prompt, **kw)
        samples, ends = {}, {}
        while True:
            line = self.p.stdout.readline().decode().strip()
            f = line.split()
            if not f:
                raise SystemExit("engine died")
            if f[0] == "T":
                samples.setdefault(0, []).append(int(f[1]))
            elif f[0] == "t":
                i = int(f[1])
                samples.setdefault(i, []).append(int(f[2]))
                if cancel_at == (i, len(samples[i])):
                    self.p.stdin.write(b"X\n")
                    self.p.stdin.flush()
            elif f[0] == "e":
                ends[int(f[1])] = dict(x.split("=") for x in f[3:]) | {"reason": f[2]}
            elif f[0] == "E":
                return samples, ends, dict(x.split("=") for x in f[2:]) | {"reason": f[1]}
            elif f[0] == "F":
                return None, None, {"reason": "F", "msg": line}

    def close(self):
        self.p.stdin.close()
        self.p.wait()


fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    fails += 0 if ok else 1


def msg(role, s):
    return f"<|message_{role}|><|content_text|>{s}<|end_message|>"


PROMPT = msg("system", "Thinking effort level: 0.2") + msg("user", "Name three prime numbers between 50 and 100, and say why each is prime.")
e = Engine()

# n = 1 before anything else, to compare with afterwards
before, _, _ = e.gen(PROMPT, seed=7, max=160, min_p=0.05)

for label, kw in (("plain", dict(max=160)), ("budget", dict(max=160, budget=24)), ("short", dict(max=40))):
    samples, ends, end = e.gen(PROMPT, seed=7, n=3, min_p=0.05, **kw)
    check(f"{label}: three samples and three e lines", samples is not None and sorted(samples) == [0, 1, 2] and sorted(ends) == [0, 1, 2],
          end.get("msg", ""))
    if samples is None:
        continue
    check(f"{label}: the samples differ", len({tuple(v) for v in samples.values()}) == 3)
    for i in range(3):
        seed = sample_seed(7, i)
        check(f"{label}: sample {i} reports its seed", int(ends[i]["seed"]) == seed)
        if REF:
            continue
        alone, _, end1 = e.gen(PROMPT, seed=seed, min_p=0.05, **kw)
        check(f"{label}: sample {i} == n=1 with its seed", alone[0] == samples[i],
              f"{len(alone[0])} vs {len(samples[i])} tokens, first difference at "
              f"{next((k for k, (a, b) in enumerate(zip(alone[0], samples[i])) if a != b), min(len(alone[0]), len(samples[i])))}")
        check(f"{label}: sample {i} reason and count match", end1["reason"] == ends[i]["reason"] and int(end1["gen"]) == int(ends[i]["gen"]),
              f"{end1['reason']}/{end1['gen']} vs {ends[i]['reason']}/{ends[i]['gen']}")
    for i in range(3):
        st = [float(ends[i][k]) for k in ("ent_mean", "ent_tail", "ent_worst")]
        check(f"{label}: sample {i} entropy statistics finite and ordered", all(math.isfinite(x) and x >= 0 for x in st) and st[2] >= st[0] - 1e-9,
              str(st))
    check(f"{label}: E totals", int(end["gen"]) == sum(int(ends[i]["gen"]) for i in range(3)), f"{end['gen']}")

after, _, _ = e.gen(PROMPT, seed=7, max=160, min_p=0.05)
check("n=1 unchanged by the n>1 requests", after[0] == before[0])

samples, ends, end = e.gen(PROMPT, seed=11, n=3, max=160, cancel_at=(1, 5))
check("cancel during sample 1 ends with E cancel", end["reason"] == "cancel", end["reason"])
check("the cancelled sample's e line says cancel", ends.get(1, {}).get("reason") == "cancel")
if os.environ.get("INKSERVE_MULTI_SEQ"):
    check("one after another: sample 2 never started", 2 not in samples)
else:
    check("side by side: every sample has an e line", sorted(ends) == [0, 1, 2], str(sorted(ends)))

for kw in (dict(n=2, top_k=40), dict(n=2, top_p=0.9), dict(n=9), dict(n=0)):
    _, _, end = e.gen(PROMPT, max=10, **kw)
    check(f"refused: {kw}", end["reason"] == "F", end.get("msg", end["reason"]))

e.close()
print("all passed" if fails == 0 else f"{fails} failed")
sys.exit(1 if fails else 0)
