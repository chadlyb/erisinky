# Architecture

## Processes

inkserve (Go) starts `inkling serve` (Rust) as a child process and talks to it over its stdin and stdout. If the engine exits, inkserve exits with status 1, so a supervisor can restart both. Closing the engine's stdin stops it.

The engine side is [src/serve.rs](../src/serve.rs). The engine changes it relies on (native weights, GPU sampling, the verify pass, DSpark) are listed in [MYCHANGES.md](../MYCHANGES.md). Two invariants keep upstream speed-ups easy to pick up:
- Q4_K_M's prefill logits are bit-identical to stock erisinky's. Decode steps can round differently where the split count differs (24 on an M5 Max).
- Prefill is bit-identical with and without the verify kernels, which run only inside `encode_verify`.

## Engine protocol

It's line-based. Requests overlap, up to the engine's lanes; more wait in the engine. A request with `id=ID` gets every line back with `@ID ` in front; inkserve always sends one.

| Direction | Line | Meaning |
|---|---|---|
| → engine | `G id= max= temp= top_p= top_k= seed= budget= mark= len=N` + N bytes | generate from this prompt text. With `mark=1` (inkserve) only control tokens right after a 0xFF byte count, and text that spells one stays text; without it every literal control token counts |
| → engine | `X`, `X ID` | stop a request, running or waiting |
| ← engine | `R ctx= vocab= eos= lanes=` | loaded (once) |
| ← engine | `P prompt= cached= us= h= from=` | prefill done; `h` hashes the last logits, for tests |
| ← engine | `T ID s\|n HEX` | one token: control (`s`) or text (`n`), its bytes in hex |
| ← engine | `E REASON gen= think= us=` | end: `stop`, `length`, `cancel`, `context` or `error` (a GPU command failed, or invalid logits) |
| ← engine | `F MESSAGE` | malformed request |

The engine tokenizes, so inkserve never needs the vocabulary. Hex keeps token bytes (which may split a UTF-8 character) safe in a line protocol.

## Prefix cache

Inkling's state per token is the K/V cache plus small recurrent state: convolutions on K, V and both residual branches.
- The full-attention K/V only grows, so any prefix of it stays valid.
- The 40 sliding-window layers keep a 1,024-key ring each, and the convolution state is overwritten as the context advances. Going back needs a copy of those: a **snapshot** (≤160 MiB, from erisinky's `Engine::snapshot`).

A copy of that state together with its position is a **restore point**. The engine ([src/prefix.rs](../src/prefix.rs)) keeps up to a few per conversation:
- two tokens before the end of each prompt,
- before the first user message (the system prompt and tools, which other conversations share), if that is 256 tokens or more,
- where a prompt parts from another conversation, if that is 1,024 tokens or more past what was cached.

A prompt continues from whichever of these reaches deepest into it (`from=` in the `P` line):
1. `live`: **the live context,** if the prompt extends it. This happens when the client sends back exactly what the model generated, reasoning included.
2. `point`: **a restore point of the live context.** The usual case: the client re-renders the reply differently, for example without the reasoning; the agent harnesses here do that.
3. `slot`: **a restore point of a parked conversation,** or a cartridge.
4. `cold`: nothing, a full prefill.

**Parking.** A request that would lose a point of the live conversation parks it first: its full-attention K/V (32 KiB per token) and its points (up to 160 MiB each) are copied to memory, up to `-cache-gb` (default 4; 0 turns all of this off). They are kept in pages, and a page with the same bytes as one already held is stored and counted once, so a shared opening and nearby points cost little extra. The bytes are compared, not only the tokens: generated tokens can have slightly different K/V from the same tokens prefilled. The least recently used go first. So two or three conversations that take turns each resume in a fraction of a second.

**Cartridges.** With `-cache-dir`, the point before the first user message is written to disk after the reply (1,024 tokens or more), so a restart doesn't prefill the system prompt again. A cartridge is used only by the same engine binary, model file, GPU, OS build, K/V format and `INK_*` settings, only for exactly the same tokens, and only if its checksum holds. It contains the prompt: the folder must be private (0700). `-cache-disk-gb` limits the folder.

Every reuse gives the logits of a whole-prompt prefill, bit for bit (`engine/prefix_test.py`), except that a context extended by generated tokens holds those tokens' state from decode steps, as before.

Why two tokens: after the snapshot, the last two prompt tokens are prefilled together. Prefill results don't depend on where a prompt is split, so a cached request gives bit-identical logits to a whole-prompt prefill (`proto_test.py` checks the hashes).

**Upstream bug avoided:** at erisinky `3890bd5`, a *one-token* prefill on a freshly allocated batch arena gives wrong logits: the reply starts with junk tokens. Two tokens or more are fine. So `feed()` sends single tokens through a decode step instead. The cause: `mix_t` sent a one-token batch to the decode mix kernel. Upstream pull request #2, merged in this repository, fixes it (the inky fork found it too, `715c0b6`). `feed()` keeps the decode step, which is the cheaper way to feed one token.

## Lanes

A lane is a context of its own: full-attention K/V, sliding-window rings, convolution state. The engine holds one at a time, and changing over swaps the buffers (`Engine::swap_kv`); nothing is copied. The weights and the working memory are shared. Running requests take turns: 2,048 tokens of prefill, or 250 ms of decoding. A new request goes first. Alone, a request is not cut up, and runs as fast as with one lane.

**Which lane.** Conversations are told apart by their tokens; clients send no id.
- A request continues in the lane that holds its conversation.
- Another conversation gets a new lane, if there are fewer than `-lanes` and 25% of the Mac's memory would stay free. It starts from the longest opening any lane, parked conversation or cartridge has.
- Otherwise it takes an idle lane, whose conversation is parked, or waits for one.
- If a running prefill is about to compute an opening it shares (1,024 tokens or more), it waits for that instead of computing it too.
- After 10 minutes without a request, or with less than 15% of the memory free, the idle lanes but the last are parked and freed.

**Exact.** A request's tokens and logits are those it has alone, bit for bit (`engine/lanes_test.py`): its state is its own, prefill doesn't depend on where it is split, and the draws depend on the seed and the position only. A request that fails (invalid logits, a GPU command error) ends alone; its context is cleared.

**What it's good for.** It cuts waiting, not work. Measured on an M5 Max (`native-q8rest-o6`, 2026-11-30), four lanes against one request after the other:

| | One after the other | 4 lanes |
|---|---|---|
| First token of a short request during a 1,500-token reply | 15.9 s | 0.2 s |
| ... during a 30K-token prefill | 20.0 s | 1.2–1.7 s |
| 2 agents (~18K prompts, 250-token replies): median first token / average turn | 4.6 / 8.8 s | 1.9 / 9.6 s |
| 3 agents | 8.4 / 12.6 s | 1.5 / 14.1 s |
| 4 agents | 12.1 / 16.4 s | 1.5 / 18.4 s |
| 8 agents | 27.0 / 31.2 s | 16.8 / 33.7 s |

Agents with equal work finish each turn 8–12% later, because they share the GPU, and all of them together 2% later. A client that acts only on complete replies gains nothing in that case: use `-lanes 1`. One stream keeps its speed; a new short conversation in a lane of its own costs about 17 ms more. Conversations that take turns start a turn sooner, as nothing is copied: 188 against 278 ms at 45K tokens, 156 against 182 at 7K.

With DSpark or `--kv-disk` there is one lane: their state belongs to one context. A request stopped in its prefill keeps what it has computed, so a retry goes on from there.

## Thinking budget

The engine counts tokens inside `<|content_thinking|>`. At the budget it emits `<|end_message|>` itself, which closes the thinking message, and bans `<|content_thinking|>` for the rest of the reply. The model then writes text or calls a tool. Unlike an output cap, the reply still has an answer.

## Sampling

There are two paths. Both draw from softmax(softcap(logits) / temperature) and apply the budget above.

- **GPU, chained** (`gen_chained`): used without top-k or top-p, which covers the model's defaults. Each decode step ends with three kernels:
  - `k_gumbel` adds Gumbel noise to softcap(logit) / T. The noise comes from a hash of (seed, position, token).
  - erisinky's argmax picks the winner and writes it to the token buffer, where the next step reads it. Argmax of logit plus Gumbel noise is an exact draw from the softmax.
  - `k_sampstate` runs the thinking budget's state machine. Its state sits in three spare token slots past the context.

  Because the next token never has to visit the CPU, the engine commits step *q*+1 while step *q* runs, and streams token *q* meanwhile. Decoding then runs at erisinky's GPU-chained speed.
- **GPU, speculative** (`gen_dspark`): replaces the chained path when inkserve runs with `-dspark`.
  - Each cycle, the DSpark drafter proposes 1–3 tokens, and one verify pass of the main model checks them.
  - Standard speculative sampling keeps the output distribution exact.
  - The CPU applies the thinking budget, eos and the token limit to the accepted tokens. Rejected positions are rolled back.
  - It falls back to stretches of chained-style plain steps while no draft depth beats a plain step.
  - See [DSPARK.md](../DSPARK.md) → DSpark in the engine's serve loop.
- **CPU** (`Pick`): used with top-k or top-p, or with `INKSERVE_CPU_SAMPLE=1`. It reads the logits back after each step, ignoring tokens more than 30 nats below the best. A raw-logit pre-filter keeps `tanh` off the rest. This costs ~1 ms per token: the sampler itself, plus the GPU idling while the CPU samples.

The paths use different random streams, so a given seed gives different replies on each. `engine/sample_test.py` checks they draw the same distribution. The noise's uniform `u` uses 23 random bits plus a half step, which float holds exactly. With 24 bits, the top value rounds to 1.0, the noise becomes infinite, and a random token wins on ~1% of steps. The test's temperature-0.01 check catches that.

**The stop token's step.** On the GPU path, the step that consumes the stop token has already run when the CPU sees the token. Its state is still valid: the template writes `<|content_model_end_sampling|>` after every assistant message, so the next prompt holds that same token there. The live context includes it.

**Cache growth.** Growing the K/V cache copies it, so it needs an idle GPU. The chained loop waits for the step in flight before it grows the cache, which happens about every 1/16 of the context.

## Prompt format

[template.go](template.go) follows the model's `chat_template.jinja` line by line:
- tool declarations as sorted, compact JSON
- the effort line before the first non-system message, as a number (`high` = 0.9)
- reasoning, text and tool-call messages for the assistant
- `<|content_model_end_sampling|>` after each assistant turn

Numbers in tool arguments are printed as Python would print them (`2.50` → `2.5`), since the template's `tojson` re-encodes parsed values.

[parse.go](parse.go) reads the reply the same way in reverse. Text is emitted only in whole UTF-8 characters. Stop strings hold back text that could be the start of one. A tool-call message whose JSON doesn't parse is passed on as text and logged.
