# inkserve

An OpenAI-style HTTP server for Thinking Machines' Inkling 2 Mini on Apple silicon. It wraps [erisinky](https://github.com/Eriskii/erisinky), a hand-fused Rust + Metal engine for the model, and adds what an agent harness needs:

- `/v1/chat/completions`, streamed or not, with `reasoning_content` and `usage`
- tool calls, rendered and parsed in Inkling's own format
- a **prefix cache** across requests, so an agent turn reads only its new tokens
- a **thinking budget**, which ends runaway reasoning and lets the model answer
- the model's chat template, matched byte for byte (checked against `transformers`)

**Status:** an experiment, shared as a fork of erisinky. The repository's root is erisinky (its GPL-3.0-or-later `gpl-license` branch, plus upstream pull request #2) with our engine changes; this folder holds the Go server. All of it is GPL-3.0-or-later (the repository's [LICENSE](../LICENSE)). Measurements cite raw data in the author's private notes (`notes/…`), which are not in this repository.

## How it fits together

```
client ──HTTP──▶ inkserve (Go) ──stdin/stdout──▶ inkling serve (Rust + Metal: this repository's engine, src/serve.rs)
```

- **inkserve** renders the chat into a prompt, sends it to the engine, and turns the tokens that come back into reasoning, text and tool calls.
- **`inkling serve`** keeps the model loaded, finds the cached prefix, prefills the rest, and samples. It runs up to `-lanes` requests at a time, taking turns on the GPU; inkserve queues the others.

Details: [ARCHITECTURE.md](ARCHITECTURE.md). Terms: [GLOSSARY.md](GLOSSARY.md). The engine's changes (native weights, GPU sampling, DSpark), the weights and their results are in the repository's [README](../README.md#my-changes).

## Requirements

- An Apple silicon Mac with Metal 4 (built and tested on an M5 Max).
- The engine at the repository's root, built: `cargo build --release --locked` there gives `target/release/inkling`.
- A GGUF the engine loads. `native-q8rest-o6` (recommended) is built with `tools/inkconvert`, and so is the DSpark drafter. The repository's README has the steps. The Q4_K_M from `lmstudio-community/Inkling-2-Mini-GGUF` also works, with more drift.
- ~17.6 GB of memory for the weights, plus the KV cache: 32 KiB per token of context, plus 160 MiB for the sliding-window layers.

## Building

Anywhere with Go 1.27, in this folder:
```
GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -o build/inkserve-darwin-arm64 .
```

## Running

```
inkserve -listen 127.0.0.1:8045 -engine ~/erisinky-eval/src/target/release/inkling \
  -model /Volumes/TB5/llm/inkling-speed/Inkling-2-Mini-native-q8rest-o6.gguf -ctx 131072
```

| Flag | Default | Meaning |
|---|---|---|
| `-listen` | `127.0.0.1:8045` | API address |
| `-name` | `inkling-erisinky` | model id the API reports and accepts |
| `-ctx` | 131072 | context length in tokens |
| `-effort` | `high` | default reasoning effort |
| `-budget` | 8192 | default thinking budget in tokens (0: no limit) |
| `-temperature`, `-top-p`, `-top-k` | 1.0, 1.0, 0 | default sampling (the model's own defaults). With top-p or top-k set, sampling moves to the CPU, ~1 ms per token slower (ARCHITECTURE.md → Sampling) |
| `-min-p` | 0.05 | default min-p: tokens less likely than this share of the most likely one are never drawn (0: off). It stays on the GPU and in DSpark. Why it's on: see Tool calls below |
| `-max-tokens` | 0 | default reply limit (0: up to the end of the context) |
| `-dspark` | off | path to `Inkling-2-Mini-dspark.gguf`: speculative decoding with the drafter. It's exact in distribution, and 1.28× faster on agent replies (1.13–1.44× by task; DSPARK.md → The global layer). It applies to the default sampling path (no top-k / top-p), and costs 4 KiB of memory per token of context |
| `-lanes` | 4 | conversations that can run at the same time, taking turns (ARCHITECTURE.md → Lanes). Each holds its K/V in memory (32 KiB per token, plus up to 160 MiB), on top of `-cache-gb`. 1: one request after the other |
| `-cache-gb` | 4 | memory for parked conversations and shared openings, in GiB. 0 keeps only the live conversation (ARCHITECTURE.md → Prefix cache) |
| `-cache-dir` | off | a private folder (0700) for system-prompt cartridges, which survive restarts. They hold prompt contents |
| `-cache-disk-gb` | 8 | disk limit for `-cache-dir`, in GiB |

Per request, it reads:
- `reasoning_effort`, or `chat_template_kwargs.reasoning_effort`. `none` doesn't turn thinking off: the model still thinks, about as long as at `low` (its model card says so)
- `thinking_budget` (omlx's name) or `thinking_budget_tokens` (LM Studio's name). `1` turns thinking off in effect: one thinking token, then the answer or tool call. `0` means no limit
- `max_tokens` or `max_completion_tokens`
- `temperature`, `top_p`, `top_k`, `min_p`, `seed` and `stop`
- `tools`, plus `tool_choice` of `auto` or `none`
- `n` (1–8) and `vote` (non-standard): see Several samples below

It has no authentication, so keep it on loopback behind m5relay. Images and audio are rejected.

### Tool calls

At temperature 1, ~1 in 10 tool calls came out broken (2026-12-01; 60 seeds of one short agent prompt at `low` effort, 4–10 broken by path). The cause is the model, not the engine: right after `{"name":"read_file"`, where `,` belongs, it puts only 76–89% on the comma and ~10% on a long tail of junk tokens (`嗜`, `쎇`, `𣊁`, ...), each ~1e-6 but many. llama.cpp with the Q8_0 file gives the same distribution. Three fixes, together 0 broken of 60 by both paths:
- `-min-p 0.05` cuts that tail (10 → 4 of 60 on the GPU path). Accuracy is unchanged: 60 AIME 2025/2026 problems (effort 0.7, seed 42, the 8,192-token thinking budget, 16,384 cap) gave 48 right against 46 without it, 42 right in both, with 4% fewer tokens; one seed, so the +2 is noise.
- `<|endoftext|>` (a pretraining separator, ~1% there) is never drawn; after it the model wrote unrelated documents.
- A call whose envelope is damaged right after the name (`{"name":"read_file"args":{...}}`, a lost comma) is repaired when the text starts with the header's tool name and a complete JSON object follows; the log notes it. Other damage still goes to the client as text, with a warning in the log.

### Several samples (`n`)

`n` > 1 returns n choices of one prompt, decoded side by side in the engine: each step runs every live sample at once, so they share the GPU's work and its waits (about 1.35×, 1.6× and 1.8× the throughput of one at a time for 2, 4 and 8 samples at 2K context, 1.33×, 1.57× and 1.74× at 16K). Each choice is the reply a request with `n` = 1 and the seed in its `confidence` gets, token for token (without DSpark; with it, `n` = 1 decodes speculatively, with another random stream). Not with `top_k` or `top_p` (the samples are drawn on the GPU), and not streamed yet.

Each choice carries a non-standard `confidence`: the entropy (nats) of the distributions its tokens were drawn from, as `entropy_mean`, `entropy_tail` (the last 256 tokens) and `entropy_worst` (the highest mean over 256 consecutive tokens); lower is more confident. With `"vote": "boxed"` the response also has `vote`: the answer most choices gave as their last `\boxed{}` (a tie goes to the earliest choice), the first choice that gave it, and the counts.

What it buys (IDEAS.md, "Voting and a longer thinking budget"): on all 60 AIME 2025/2026 problems and 24 new ones, a majority over 8 samples got 72.5 of 84 right against 66.5 for one sample, in about 4.8× the time of one (against the served speed of one sample). Stopping once the leading answer was 2 votes ahead would have kept that at about 3 samples per problem. Weighting the votes by the final confidence did worse than this plain count. Most wrong answers came from samples that ran out of thinking budget: rerunning the problems where they did with a `thinking_budget` of 32768 raised the score to 80.0 of 84.

### The log

One line per request, on stderr, with no prompt or reply text. After the time:

| Field | Meaning |
|---|---|
| `prompt`, `cached`, `gen`, `think` | tokens: the prompt, how many of them were reused, the reply, its thinking (with `n` > 1: all samples together) |
| `prefill`, `decode` | time and speed while it had the GPU (with `n` > 1: all samples' tokens per second) |
| `tools`, `total` | tool calls; time from arrival to the end |
| `open` | requests there were when it arrived, with it |
| `queue` | waiting for a slot (all `-lanes` in use) |
| `wait`, `why` | then waiting for the engine: for a `lane` (memory was short) or an `opening` another request was prefilling |
| `first` | time to its first token |
| `paused` | after its start, while others had the GPU |
| `lane`, `lanes` | `own`: its conversation's. `empty`: an unused one. `new`: a new one. `taken`: another conversation's. And how many there were |
| `from` | what it continued from: `live`, a `point` in its lane, a parked `slot`, or `cold` |
| `free` | the Mac's free memory at its end, in percent |
| `temp`, `top_p`, `top_k`, `min_p` | its sampling. With top-p below 1 or top-k set, it ran on the CPU |
| `n` | samples it asked for (decoded side by side) |
| `end` | `stop`, `length`, `cancel` (the client went away), `context`, or an error |

`-` (or 0): not known, because it ended first. A request that never started has no `lane` or `from`, and its `wait` is only in `total`.

### Under m5ctl

On the author's Mac, m5ctl starts and stops inkserve, so its memory budget counts it. There are two catalog entries, both on port 8045 and served under their own ids:
- `inkling-erisinky` (22 GiB): plain decoding.
- `inkling-erisinky-dspark` (23 GiB): with `-dspark`.

The pieces:
- `deploy/serve-m5ctl.sh`, installed as `~/erisinky-eval/serve-m5ctl.sh`. It starts inkserve; give it the argument `dspark` for the DSpark entry.
- `deploy/m5ctl-entries.json`: the two entries as they sit in `~/.config/m5ctl/catalog.json`. Each `match` pattern ends at its own last argument, so only the running entry matches.
- The GGUFs, copied to `~/erisinky-eval/models/` on the internal disk. macOS blocks m5ctl's launchd daemon from reading TB5.

After a catalog change, restart m5ctl with `pkill -f "m5ctl serve"`. launchd starts it again within about 10 s, and loaded models keep running. Unloading stops inkserve, and the engine exits when inkserve's pipe closes.

## Testing

- `go test ./...`: the template against [testdata/golden.json](testdata/golden.json) (rendered by `transformers` from the model's own `chat_template.jinja`; regenerate with [testdata/golden.py](testdata/golden.py)), plus the output parser.
- [engine/proto_test.py](engine/proto_test.py): the engine protocol on the Mac. It checks the prefix cache's paths against a whole-prompt prefill (logit hashes must match) and the thinking budget. Run it once more with `INKSERVE_CPU_SAMPLE=1` for the CPU sampler.
- [engine/prefix_test.py](engine/prefix_test.py): parked conversations and cartridges. Interleaved conversations must give the logits and tokens of a whole-prompt prefill; damaged, foreign and oversized cartridges must be refused.
- [engine/lanes_test.py](engine/lanes_test.py): overlapping requests must give the tokens and logits they give alone, whatever the turns (down to one token). It also covers stops, conversations taking turns, and short memory.
- [engine/sample_test.py](engine/sample_test.py): the GPU sampler against the CPU one. It checks seeds, greedy output, the first token's distribution at temperatures 1 and 2, and the budget.
- With `INKSERVE_TEST_REF=Inkling-2-Mini-dspark.gguf`, both engine tests run the engine with DSpark.
- [testdata/e2e.py](testdata/e2e.py): HTTP end to end against a running server. It covers plain and streamed replies, tool calls, the cache across an agent turn, the budget, stop strings, disconnects and errors.

The Python tests use only the standard library, plus `transformers` for the golden file.

## Speed

Served speed, and how it compares with omlx: [MYCHANGES.md](../MYCHANGES.md#results).
