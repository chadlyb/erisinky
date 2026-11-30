"""Prefix cache checks for `inkling serve` (src/prefix.rs). Run on the Mac: python3 -I prefix_test.py BINARY MODEL TEXTFILE.

Interleaves conversations and checks that every reuse (live context, restore point, parked conversation, cartridge) gives the
logits and the tokens of one whole-prompt prefill in an engine without the cache, bit for bit.
TEXTFILE: any long text, at least 150 KB. INKSERVE_TEST_REF=drafter.gguf: run with DSpark.
"""
import glob
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time

BIN, MODEL = sys.argv[1], sys.argv[2]
TEXT = open(sys.argv[3], errors="replace").read()
REF = ["--ref", os.environ["INKSERVE_TEST_REF"]] if os.environ.get("INKSERVE_TEST_REF") else []
fails = 0


class Engine:
    def __init__(self, **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith("INK")}
        e.update(env)
        self.p = subprocess.Popen([BIN, "serve", "-m", MODEL, "-c", "65536"] + REF, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e)
        assert self.p.stdout.readline().startswith(b"R ")

    def gen(self, prompt, **kw):
        kw = {"temp": 0, "max": 24, **kw}
        body = prompt.encode()
        t0 = time.time()
        self.p.stdin.write(f"G {' '.join(f'{k}={v}' for k, v in kw.items())} len={len(body)}\n".encode() + body)
        self.p.stdin.flush()
        toks, text, info = [], b"", {}
        while True:
            line = self.p.stdout.readline().decode().split()
            if not line:
                raise RuntimeError("engine died: " + self.p.stderr.read().decode()[-2000:])
            if line[0] == "P":
                info = dict(x.split("=") for x in line[1:])
                info["wall"] = time.time() - t0
            elif line[0] == "T":
                toks.append(line[1])
                text += bytes.fromhex(line[3])
            elif line[0] == "E":
                info["reason"] = line[1]
                return toks, text.decode("utf-8", "replace"), info
            else:
                raise RuntimeError(line)

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        return self.p.stderr.read().decode()


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name, detail, flush=True)


def sys_(s):
    return "<|message_system|><|content_text|>" + s + "<|end_message|>"


def user(s):
    return "<|message_user|><|content_text|>" + s + "<|end_message|>"


def reply(s):
    return "<|message_model|><|content_text|>" + s + "<|end_message|><|content_model_end_sampling|>"


def cut(a, b):
    return re.sub(r"<\|", "< |", TEXT[a:b])


SYS = sys_("You are a coding agent.\n" + cut(0, 12000))
SYS2 = sys_("You review code.\n" + cut(12000, 20000))
DOC = cut(30000, 60000)
A1 = SYS + user("Task A: " + cut(60000, 68000))
A2 = A1 + reply("Done with the first part.") + user("Now part two: " + cut(68000, 70000))
A3 = A2 + reply("Second part done.") + user("And three.")
B1 = SYS + user("Task B: " + cut(70000, 90000))
B2 = B1 + reply("B is done.") + user("More B please.")
C1 = SYS2 + user(DOC + "\nQuestion one?")
D1 = SYS2 + user(DOC + "\nA different question, two?")
E1 = SYS2 + user(DOC + "\nThird question?")
F1 = user("What is 2+2?")
LONG = SYS + user(cut(0, 130000)) + user("Summarize.")
ALL = dict(A1=A1, A2=A2, A3=A3, B1=B1, B2=B2, C1=C1, D1=D1, E1=E1, F1=F1, LONG=LONG)
SEEDS = [dict(), dict(temp=1.0, seed=5), dict(temp=1.0, top_p=0.9, top_k=40, seed=6)]
if REF:
    SEEDS = [dict(), dict(temp=1.0, seed=5)]

ref = Engine(INKSERVE_DEBUG="nosplit", INKSERVE_CACHE_GB="0")
want = {}
for k, p in ALL.items():
    for i, s in enumerate(SEEDS):
        ref.gen(user("unrelated"))            # so that nothing is reused
        t, _, info = ref.gen(p, **s)
        want[k, i] = (info["h"], t)
        if i == 0:
            print(f"     {k}: {info['prompt']} tokens, whole prefill {int(info['us']) / 1e6:.2f} s", flush=True)
ref.close()


def run(e, k, expect=None, i=0, least=0, what=""):
    """`expect`: where the state must come from. With DSpark, sampled tokens depend on the drafter's context, so only their
    logits are compared; greedy tokens go through other kernels than plain steps, so they are compared without it only."""
    t, text, info = e.gen(ALL[k], **SEEDS[i])
    h, toks = want[k, i]
    ok = info["h"] == h and (bool(REF) or t == toks) and (expect is None or info["from"] == expect) and int(info["cached"]) >= least
    check(f"{what}{k} seed {i}", ok, f"from={info['from']} cached={info['cached']}/{info['prompt']} {int(info['us']) / 1e6:.3f} s"
          + ("" if info["h"] == h else " LOGITS DIFFER") + ("" if t == toks or REF else " TOKENS DIFFER"))
    return info


e = Engine(INKSERVE_CACHE_GB="20")
run(e, "A1", "cold")
run(e, "A2", "point", least=3000)
run(e, "B1", "point", least=2000)             # the system prompt is shared
run(e, "A3", "slot", least=5000)
run(e, "B2", "slot", least=6000)
run(e, "C1", "cold")
run(e, "D1", "point", least=1000)             # the system prompt; leaves a point where it parts from C1
run(e, "E1", "point", least=8000)             # the document too
run(e, "A3", "slot", least=5000)
run(e, "F1", "cold")
run(e, "B2", "slot", least=6000)
for i in range(1, len(SEEDS)):
    for k in ("A2", "B2", "C1", "A3", "D1", "LONG", "A1", "E1", "F1", "B1", "LONG"):
        run(e, k, i=i)
# the client sends back exactly what was generated
t, text, info = e.gen(A1, max=30)
cont = A1 + text + "<|end_message|>"
_, _, i1 = e.gen(cont, max=2)
check("live continuation", i1["from"] in ("live", "point"), i1["from"])
t, text, info = e.gen(B1, max=30)
e.gen(C1)
e.gen(B1 + text + user("go on"), max=2)
e.close()

e = Engine(INKSERVE_CACHE_GB="0.9")            # holds about one conversation
for k in ("A1", "B1", "A2", "B2", "C1", "A3", "B2", "LONG", "A1"):
    run(e, k, what="small budget: ")
e.close()
e = Engine(INKSERVE_CACHE_GB="0")
for k, f in (("A1", "cold"), ("A2", "point"), ("B1", "cold"), ("A3", "cold")):
    run(e, k, f, what="off: ")
e.close()

d = tempfile.mkdtemp()
try:
    ENV = dict(INKSERVE_CACHE_GB="20", INKSERVE_CACHE_DIR=d)
    e = Engine(**ENV)
    run(e, "A1", "cold", what="disk, first run: ")
    run(e, "C1", "cold", what="disk, first run: ")
    e.close()
    fs = glob.glob(d + "/*.inkpfx")
    check("two cartridges, private", len(fs) == 2 and all(stat.S_IMODE(os.stat(f).st_mode) == 0o600 for f in fs) and len(os.listdir(d)) == 2,
          ", ".join(f"{os.path.getsize(f) / 2**20:.0f} MiB" for f in fs))
    for i in range(len(SEEDS)):
        e = Engine(**ENV)
        run(e, "B1", "slot", i, 2000, "restart: ")
        run(e, "D1", "slot", i, 1000, "restart: ")
        run(e, "A2", "slot", i, 2000, "restart: ")
        e.close()
    e = Engine(**ENV, INK_SPLITS="8")
    t, _, info = e.gen(B1)
    check("other settings: no cartridge", info["from"] == "cold", info["from"])
    e.close()
    for f in glob.glob(d + "/*.inkpfx"):
        os.utime(f, (0, 0))
    for name, damage in (("flipped byte", lambda b: b[:-1000000] + bytes([b[-1000000] ^ 1]) + b[-999999:]),
                         ("truncated", lambda b: b[:len(b) // 2]), ("bad token", lambda b: b[:70] + bytes([b[70] ^ 1]) + b[71:]),
                         ("bad header", lambda b: b[:30] + bytes([b[30] ^ 1]) + b[31:]), ("empty", lambda b: b"")):
        shutil.rmtree(d)
        e = Engine(**ENV)
        e.gen(A1, max=1)
        e.close()
        (f,) = glob.glob(d + "/*.inkpfx")
        b = open(f, "rb").read()
        open(f, "wb").write(damage(b))
        e = Engine(**ENV)
        run(e, "B1", "cold", what=name + ": ")
        run(e, "A1", "point", what=name + ", after: ")
        e.close()
    shutil.rmtree(d)
    os.mkdir(d, 0o755)
    e = Engine(**ENV)
    run(e, "A1", "cold", what="folder open to others: ")
    err = e.close()
    check("  refused", "chmod 700" in err and not os.listdir(d))
    shutil.rmtree(d)
    e = Engine(**ENV, INKSERVE_CACHE_DISK_GB="0.4")
    for k in ("A1", "C1", "B1"):
        run(e, k, what="disk limit: ")
    e.close()
    check("disk limit holds", sum(os.path.getsize(f) for f in glob.glob(d + "/*")) <= 0.4 * 2**30)
finally:
    shutil.rmtree(d, ignore_errors=True)
print("FAILED" if fails else "all passed", fails)
sys.exit(bool(fails))
