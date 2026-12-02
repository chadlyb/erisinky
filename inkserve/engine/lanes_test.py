"""Interleaving checks for `inkling serve`. Run on the Mac: python3 -I lanes_test.py BINARY MODEL TEXTFILE.

Overlapping requests (shared openings, different lengths, GPU and CPU sampling, budgets) must each give the tokens and the
logits they give alone, whatever the turns. INKSERVE_SLICE_MS=0 changes over after every token. TEXTFILE: as prefix_test.py.
"""
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time

BIN, MODEL = sys.argv[1], sys.argv[2]
REF = ["--ref", os.environ["INKSERVE_TEST_REF"]] if os.environ.get("INKSERVE_TEST_REF") else []      # run with DSpark
TEXT = re.sub(r"<\|", "< |", open(sys.argv[3], errors="replace").read())
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name, detail, flush=True)


class Engine:
    def __init__(self, **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith("INK")}
        e.update(env)
        self.p = subprocess.Popen([BIN, "serve", "-m", MODEL, "-c", "65536"] + REF, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e)
        self.lanes = int(dict(x.split("=") for x in self.p.stdout.readline().decode().split()[1:])["lanes"])
        self.q, self.n, self.order, self.err = {}, 0, [], b""
        threading.Thread(target=self.read, daemon=True).start()
        threading.Thread(target=self.drain, daemon=True).start()

    def drain(self):
        for l in self.p.stderr:
            self.err += l

    def read(self):
        for line in self.p.stdout:
            f = line.decode().split()
            i = int(f[0][1:])
            if f[1] == "T":
                self.order.append(i)
            self.q[i].put((time.time(), f[1:]))
        for q in self.q.values():
            q.put((time.time(), None))

    def send(self, prompt, **kw):
        self.n += 1
        self.q[self.n] = queue.Queue()
        b = prompt.encode()
        self.p.stdin.write(f"G id={self.n} {' '.join(f'{k}={v}' for k, v in kw.items())} len={len(b)}\n".encode() + b)
        self.p.stdin.flush()
        return self.n

    def stop(self, i):
        self.p.stdin.write(f"X {i}\n".encode())
        self.p.stdin.flush()

    def result(self, i, after=lambda f: None):
        toks, info, t = [], {}, None
        while True:
            t, f = self.q[i].get(timeout=600)
            if f is None:
                raise RuntimeError("engine died: " + self.err.decode()[-2000:])
            after(f)
            if f[0] == "P":
                info.update(x.split("=") for x in f[1:])
                info["tp"] = t
            elif f[0] == "T":
                info.setdefault("tt", t)
                toks.append(f[1])
            elif f[0] == "E":
                info.update(x.split("=") for x in f[2:])
                info.update(reason=f[1], te=t)
                return toks, info
            else:
                return toks, dict(reason="F " + " ".join(f[1:]))

    def gen(self, prompt, **kw):
        return self.result(self.send(prompt, **kw))

    def close(self):
        self.p.stdin.close()
        return self.p.wait()


def sys_(s):
    return "<|message_system|><|content_text|>" + s + "<|end_message|>"


def user(s):
    return "<|message_user|><|content_text|>" + s + "<|end_message|>"


SYS = sys_("You are a coding agent.\n" + TEXT[:24000])
CASES = {
    "short": (user("What is 2+2? Explain."), dict(temp=1, seed=1, max=90)),
    "budget": (user("Is 3599 prime?"), dict(temp=1, seed=2, max=120, budget=10)),
    "greedy": (SYS + user("A: " + TEXT[30000:38000]), dict(temp=0, max=100)),
    "shared1": (SYS + user("B: " + TEXT[38000:70000]), dict(temp=1, seed=4, max=150)),
    "shared2": (SYS + user("B: " + TEXT[38000:70000] + "\nAnd?"), dict(temp=1, seed=5, max=100)),
    "topk": (SYS + user("C: " + TEXT[70000:74000]), dict(temp=1, seed=6, max=60, top_k=40, top_p=0.95)),
    "topk2": (user("Write a poem."), dict(temp=1, seed=7, max=70, top_k=20)),
    "long": (user(TEXT[:100000] + "\nSummarize."), dict(temp=1, seed=8, max=120)),
    "one": (user("Say OK."), dict(temp=1, seed=9, max=1)),
    "zero": (user("Say OK!"), dict(temp=1, seed=9, max=0)),
}
ref = Engine(INKSERVE_DEBUG="nosplit", INKSERVE_CACHE_GB="0")
want = {}
for k, (p, kw) in CASES.items():
    ref.gen(user("unrelated"), max=2)
    want[k] = ref.gen(p, **kw)
    print(f"     {k}: {want[k][1]['prompt']} tokens, {want[k][1]['reason']} after {len(want[k][0])}", flush=True)
ref.close()


def same(k, r, what):
    ok = r[0] == want[k][0] and r[1]["h"] == want[k][1]["h"] and r[1]["reason"] == want[k][1]["reason"] and r[1]["think"] == want[k][1]["think"]
    check(f"{what}{k}", ok, f"from={r[1]['from']} cached={r[1]['cached']}/{r[1]['prompt']}" + ("" if r[0] == want[k][0] else " TOKENS DIFFER")
          + ("" if r[1]["h"] == want[k][1]["h"] else " LOGITS DIFFER"))


rng = random.Random(1)
for lanes, slice_, gb in (("3", "250", "8"), ("3", "0", "8"), ("2", "20", "0"), ("6", "0", "1"), ("10", "5", "8"), ("1", "250", "8")):
    e = Engine(INKSERVE_LANES=lanes, INKSERVE_SLICE_MS=slice_, INKSERVE_CACHE_GB=gb)
    check("lanes", e.lanes == int(lanes))
    for rnd in range(3):
        ks = list(CASES)
        rng.shuffle(ks)
        ids = []
        for k in ks:
            ids.append((k, e.send(CASES[k][0], **CASES[k][1])))
            time.sleep(rng.choice([0, 0, 0.05, 0.4]))
        n0 = len(e.order)
        for k, i in ids:
            same(k, e.result(i), f"lanes {lanes} slice {slice_} cache {gb} round {rnd}: ")
        switches = sum(a != b for a, b in zip(e.order[n0:], e.order[n0 + 1:]))
    print(f"     {switches} changes of reply in the last round", flush=True)
    check("exits cleanly", e.close() == 0)

e = Engine(INKSERVE_LANES="3", INKSERVE_CACHE_GB="8", INKSERVE_IDLE_S="4")
# an opening that a running prefill is computing is not computed twice
a = e.send(*CASES["shared1"][:1], **CASES["shared1"][1])
time.sleep(0.1)
b = e.send(*CASES["shared2"][:1], **CASES["shared2"][1])
ra, rb = e.result(a), e.result(b)
same("shared1", ra, "together: ")
same("shared2", rb, "together: ")
check("the shared opening is reused", int(rb[1]["cached"]) > 10000, rb[1]["cached"])
# a short request does not wait for a long reply or a long prefill
a = e.send(user("Write a 3000 word story."), temp=1, seed=1, max=1500)
time.sleep(1)
t0 = time.time()
r = e.gen(*CASES["short"][:1], **CASES["short"][1])
same("short", r, "during a reply: ")
check("first token soon", r[1]["tt"] - t0 < 1.5, f"{r[1]['tt'] - t0:.2f} s")
e.stop(a)
check("stop by id", e.result(a)[1]["reason"] == "cancel")
a = e.send(sys_("Other.") + user(TEXT[::-1][:100000]), temp=1, seed=1, max=5)
time.sleep(0.5)
t0 = time.time()
r = e.gen(*CASES["short"][:1], **CASES["short"][1])
same("short", r, "during a prefill: ")
check("first token within three chunks", r[1]["tt"] - t0 < 4, f"{r[1]['tt'] - t0:.2f} s")
e.result(a)
# stops: in a prefill (what it did is kept), while waiting for a lane, after the end
p = sys_("Third.") + user(TEXT[::-1][5000:105000])
a = e.send(p, max=5)
time.sleep(3)
t0 = time.time()
e.stop(a)
r = e.result(a)
check("stopped in a prefill", r[1]["reason"] == "cancel" and not r[0] and r[1]["te"] - t0 < 4, f"{r[1]['te'] - t0:.2f} s")
r = e.gen(p, temp=0, max=5)
check("the retry goes on from there", int(r[1]["cached"]) > 2000, f"{r[1]['cached']}/{r[1]['prompt']}")
x = Engine(INKSERVE_DEBUG="nosplit", INKSERVE_CACHE_GB="0")
w = x.gen(p, temp=0, max=5)
x.close()
check("and gives the same", w[0] == r[0] and w[1]["h"] == r[1]["h"])
running = [e.send(user(f"Write a long story {i}."), temp=1, seed=i, max=2000) for i in range(3)]
late = e.send(user("Hi"), max=5)
time.sleep(0.5)
e.stop(late)
check("stopped while waiting", e.result(late)[1]["reason"] == "cancel")
e.stop(late)
for i in running:
    e.stop(i)
check("all stop", all(e.result(i)[1]["reason"] == "cancel" for i in running))
# bad requests don't disturb the others
a = e.send(*CASES["short"][:1], **CASES["short"][1])
b = e.send("x", nonsense=1)
c = e.send(user(TEXT * 3), max=5)
e.p.stdin.write(b"X 999\n\n")
check("bad field refused", e.result(b)[1]["reason"].startswith("F unknown field"))
check("too long", e.result(c)[1]["reason"] == "context")
same("short", e.result(a), "beside bad requests: ")
# idle contexts are parked and freed, and can be resumed
same("shared1", e.gen(*CASES["shared1"][:1], **CASES["shared1"][1]), "before idling: ")
ids = [(k, e.send(CASES[k][0], **CASES[k][1])) for k in ("greedy", "long", "shared2")]
for k, i in ids:
    same(k, e.result(i), "three at once: ")
rss = lambda: int(subprocess.run(["ps", "-o", "rss=", "-p", str(e.p.pid)], capture_output=True, text=True).stdout) / 2**20
before = rss()
time.sleep(12)
print(f"     resident {before:.1f} GiB, after idling {rss():.1f}", flush=True)
for k in ("long", "greedy", "shared2"):
    r = e.gen(*CASES[k][:1], **CASES[k][1])
    same(k, r, "after idling: ")
    check("  from memory", int(r[1]["cached"]) >= int(r[1]["prompt"]) - 2, r[1]["cached"])
# conversations that take turns (no overlap) each keep a lane; a fourth one takes the least recently used
def talk(e, what, extra=0):
    ref = Engine(INKSERVE_DEBUG="nosplit", INKSERVE_CACHE_GB="0")
    conv = {n: SYS + user(f"{n}: " + TEXT[40000 + 9000 * i:40000 + 9000 * i + 8000]) for i, n in enumerate("ABCD"[:3 + extra])}
    froms = []
    for turn in range(3):
        for n in conv:
            kw = dict(temp=1, seed=turn, max=30)
            r, w = e.gen(conv[n], **kw), ref.gen(conv[n], **kw)
            ref.gen(user("unrelated"), max=1)
            check(f"{what}{n} turn {turn}", r[0] == w[0] and r[1]["h"] == w[1]["h"], f"from={r[1]['from']} cached={r[1]['cached']}/{r[1]['prompt']}")
            froms.append(r[1]["from"])
            conv[n] += "<|message_model|><|content_text|>Noted." + "<|end_message|><|content_model_end_sampling|>" + user(f"Turn {turn}. Go on." + TEXT[:300])
    ref.close()
    return froms


x = Engine(INKSERVE_LANES="3", INKSERVE_CACHE_GB="8")
f = talk(x, "turns: ")
check("each continues in its lane", f[3:] == ["point"] * 6, f)
x.close()
x = Engine(INKSERVE_LANES="3", INKSERVE_CACHE_GB="8")
f = talk(x, "four in three lanes: ", 1)
check("none starts over", "cold" not in f[1:], f)
x.close()
x = Engine(INKSERVE_LANES="3", INKSERVE_CACHE_GB="8", INKSERVE_FREE="20")
f = talk(x, "memory short: ")
check("one lane, the others parked", f[3:] == ["slot"] * 6, f)
ids = [(k, x.send(CASES[k][0], **CASES[k][1])) for k in ("short", "greedy", "shared2", "topk")]
for k, i in ids:
    same(k, x.result(i), "memory short, at once: ")
x.close()
# what the log reports: lanes, waiting, pauses, memory
x = Engine(INKSERVE_LANES="2", INKSERVE_CACHE_GB="8")
A, B = user("Tell a long story about a ship."), user("Tell a long story about a train.")
kw = dict(temp=1, seed=1, max=250)
a, b, c = x.send(A, **kw), x.send(B, **kw), x.send(user("And one about a bridge."), **kw)
(_, a), (_, b), (_, c) = x.result(a), x.result(b), x.result(c)
check("lanes: empty, new, then taken", [(i["lane"], i["lanes"]) for i in (a, b, c)] == [("empty", "1"), ("new", "2"), ("taken", "2")], (a["lane"], b["lane"], c["lane"]))
check("the third waited for a lane", c["why"] == "lane" and int(c["wait"]) > 1e6 and a["why"] == b["why"] == "-" and max(int(a["wait"]), int(b["wait"])) < 1e6, (a["wait"], b["wait"], c["wait"]))
check("overlapping requests paused", min(int(a["paused"]), int(b["paused"])) > 5e5, (a["paused"], b["paused"], c["paused"]))
check("free memory", all(0 <= int(i["free"]) <= 100 for i in (a, b, c)), a["free"])
r = x.gen(SYS + user("Hello."), **kw)[1]
t = x.gen(SYS + user("Hello.") + "<|message_model|><|content_text|>Hi.<|end_message|><|content_model_end_sampling|>" + user("Go on."), **kw)[1]
check("a conversation goes on in its own lane, alone, unpaused", t["lane"] == "own" and int(t["paused"]) < 1e5 and int(t["wait"]) < 1e5, (r["lane"], t["lane"], t["paused"], t["wait"]))
P = SYS + user(TEXT[:20000])
a, b = x.send(P + user("1"), **kw), x.send(P + user("2"), **kw)
(_, a), (_, b) = x.result(a), x.result(b)
check("the second waited for the shared opening", b["why"] == "opening" and int(b["wait"]) > 1e5, (b["why"], b["wait"], b["from"]))
x.close()
# the front end goes away in the middle
for i in range(3):
    e.send(user(f"Write a long story {i}."), max=2000)
time.sleep(1)
t0 = time.time()
check("exits when its input closes", e.close() == 0 and time.time() - t0 < 3, f"{time.time() - t0:.1f} s")
print("FAILED" if fails else "all passed", fails)
sys.exit(bool(fails))
