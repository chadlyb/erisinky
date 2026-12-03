# Changes from upstream

What this repository changes in [Eriskii/erisinky](https://github.com/Eriskii/erisinky), and why. Part-by-part notes on the original engine work are in [MYCHANGES.md](MYCHANGES.md); ideas and what was ruled out are in [IDEAS.md](IDEAS.md).

- **Base:** upstream `d1d5263` (2026-11-22, the GPL-3.0-or-later license commit), plus upstream pull request 2. Compared on 2026-11-29.
- **Size:** 51 files, 9,662 lines added and 120 removed before this file. The upstream engine files gain about 1,940 lines (`src/engine.rs`, the two Metal files, `src/main.rs`, and small edits elsewhere); the rest is new files.
- **Upstream since the base:** `main` (`4be5bed`) has 12 more commits, about 37,500 lines (256K sparse K/V, batching, K/V sharing, offload, LoRA personas). None is merged here: see [Not taken from upstream](#not-taken-from-upstream).

## In short

Upstream is a fast single-stream engine and command-line program for the Q4_K_M file. This fork makes it

1. **closer to the released model:** it reads the release's own expert weights;
2. **a server for coding agents:** a long-lived engine, an OpenAI-style front end, a prefix cache for several conversations;
3. **safer to leave running:** invalid results and failed GPU commands end a reply instead of corrupting it;
4. **faster to decode** on an M5 Max.

## What changed, and why

### Accuracy: the release's own weights

| Change | Why |
|---|---|
| Expert formats NV4 and MX8 (`gguf.rs`, `dot_nv4`, `dot_mx8`, `gscale_at`, branches in the MoE and prefill kernels) | The release ships its experts in NVFP4 and MXFP8. Upstream's file re-quantizes them to Q4_K, which costs accuracy: top-1 agreement with a near-lossless reference is 85–89% for Q4_K_M and 93.6–95.6% for this fork's file ([NATIVE.md](NATIVE.md)) |
| Q8_0 for attention and embedding, Q6_K for the output head | The bit-ablation study found these need 8 bits; the head does not |
| `tools/inkconvert` (Go) | Builds those files, and the drafter's, from the official weights. Hardened with checks from inky: it never overwrites an input, publishes atomically, and refuses bad shapes, scales and truncated files |

### Speed

| Change | Why |
|---|---|
| 24 attention splits in decode on an M5 Max instead of 8 (`default_splits`) | 8 leaves most of its GPU idle at long context. Other GPUs keep 8; `INK_SPLITS` overrides |
| Sampling on the GPU (`k_gumbel`, `k_sampstate`) | Upstream's chained decoding is greedy only. An exact Gumbel-max draw keeps sampled decoding at the chained speed |
| Prefill MoE kernel compiled per weight format and role (`MOE_SG_T`, `Engine::moe_sg`) | One kernel with every format's branches cost 6–8% of a prefill |
| Balanced matvec layouts for the 8-bit formats | The 8-bit file first decoded 8–12% slower than Q4_K_M; now 6–8% |
| Small-batch verify pass (`encode_verify`, `k_mvT`, `k_attn_hs`, `k_moe_*T`, `k_mix_bw`) and DSpark speculative decoding (`engine/dspark.rs`, `gen_dspark`) | Opt-in. Exact in distribution. 1.28× on coding-agent text (59 turns, 2026-12-01) |

Measured on an M5 Max, Q4_K_M, greedy, two alternating runs, upstream `d1d5263` plus pull request 2 against this repository:

| Context | Decode, upstream → here | Prefill, upstream → here |
|---|---|---|
| 5K | 93 → 96 tok/s | 4,400 → 4,431 tok/s |
| 19K | 80 → 89 | 4,258 → 4,284 |
| 54K | 59 → 75 | 3,470 → 3,491 |

(Decode: 128 tokens; prefill: measured again 2026-11-30.) Until then prefill was 6–8% slower than upstream: the native formats had put every weight format's code into one MoE kernel. It is now compiled per format (`k_moe_sg`), and the NV4 unpack reads whole words; `native-q8rest-o6` prefills 3–4% faster for it, at 4,057 tok/s for 5K. The bits are unchanged.

Upstream's results are kept: on the test prompts, Q4_K_M's prefill logits have the same bits, and 300 tokens of greedy text are the same with 24 splits and with 8. With 24 splits decode rounds differently, so on an M5 Max a seed can give other text than upstream.

### Serving

| Change | Why |
|---|---|
| `inkling serve` (`src/serve.rs`): a line protocol over stdin and stdout, cancellation, limits, a thinking budget | At the base, upstream is a command-line program. Agents need a server with the model loaded, and need a reply that still has an answer when thinking runs long |
| `inkserve/` (Go): OpenAI-style HTTP API, the model's chat template (checked byte for byte), tool calls, streaming | So agent harnesses can use it unchanged |
| Prefix cache and parked conversations (`src/prefix.rs`) | An agent turn should read only its new tokens, and two or three conversations taking turns should not prefill everything each time: 0.5 s per turn at 17K, against 4.8 in this fork's earlier version, which kept one conversation. Restored prompts give a whole prefill's logits, bit for bit; tokens the model generated keep the state of their decode steps |
| Cartridges on disk (`-cache-dir`, off by default) | A restart should not prefill the system prompt again. Used only by the same binary, model, GPU, OS build and settings |
| Control tokens are marked (`encode_marked`) | Text that spells `<\|end_message\|>`, such as a source file, must stay text. It used to become the control token, which can end the turn |
| Lanes (`Engine::swap_kv`, `src/serve.rs`): up to 4 requests run interleaved, each in its own context | A short request waited for a long one: 16–20 s for its first token, now 0.2–1.7 s. Tokens and logits are those of the request alone, bit for bit |
| The request log also has waiting time, time to first token, pauses, lanes, free memory and sampling (inkserve/README.md → The log) | It showed whether a request was slow, but not why: queued, paused for others, or sampling on the CPU |
| Keep-alives in streams | Clients time out while a request waits behind others or on a long prompt |
| Several samples per request (`n` 1–8, `src/engine/rows.rs`, `gen_rows`), each with its entropy (`k_ent1`/`k_ent2`), and an optional confidence-weighted vote over `\boxed{}` answers (inkserve/README.md → Several samples) | Voting over samples is the inference-time lever that measurably raised accuracy here (IDEAS.md). The samples are decoded side by side: every dispatch goes out once per sample at its own buffers, then one barrier, so they overlap on the GPU (about 1.35×, 1.6× and 1.8× the throughput of one at a time for 2, 4 and 8 samples at 2K context, 1.33×, 1.57× and 1.74× at 16K). Each sample is the `n` = 1 reply with its seed, bit for bit |
| Min-p sampling (`-min-p`, default 0.05; `min_p` per request), on the GPU and in DSpark's verify kernels; `<\|endoftext\|>` is never drawn; tool calls damaged right after the name are repaired (inkserve/README.md → Tool calls) | At temperature 1 ~1 in 10 tool calls broke: the model leaves ~10% of the mass on a long tail of junk tokens where `,` belongs (llama.cpp's Q8_0 agrees). With the three: 0 of 60 |

### Robustness

| Change | Why |
|---|---|
| The window K/V scratch is zeroed before each prefill (`k_zero`, from inky `79c5157`) | Attention reads parts of it with a zero weight, which does not cancel a NaN |
| Invalid logits are detected on the GPU (`bad_value`, `nonfinite`) and end the reply | Upstream's argmax ignores NaN and continues. After one, the caches are cleared (`scrub`), or every later request would fail |
| Every command buffer's result is checked (`metal.rs`) | Metal reports a failure only on the buffer, and nothing looked. In a test, the engine then answered one conversation with another's results. If the GPU keeps refusing work, the engine exits for a restart |
| Device-memory barrier in `last_tg` (upstream pull request 4, `4652656`) | The last threadgroup reads what others wrote. Precautionary: the failure was shown on M1, not here |
| One-token prefill (upstream pull request 2) | A prefill of one token gave wrong logits. Upstream's later fix (`9378e01`) covers less |

### Tools and tests

Developer commands (`prof_verify`, `kcheck`, `tapcheck`, `dcheck`, `spectest`; `binv` comes with pull request 2), unit tests for the prefix cache, the server and the converter, and end-to-end tests in `inkserve/engine/`. There is no CI.

## Files

| Files | What |
|---|---|
| `src/serve.rs`, `src/prefix.rs`, `src/engine/dspark.rs` | new |
| `src/engine.rs`, `src/prefill.metal`, `src/main.rs`, `src/kernels.metal` | the largest edits. Most of `prefill.metal`'s are new kernels for the verify pass and the drafter; most of `engine.rs`'s removed lines are the batched MoE moving into `moe_ffn` unchanged |
| `src/metal.rs`, `src/tokenizer.rs`, `src/gguf.rs`, `src/session.rs` | small edits (2–21 lines added each) |
| `inkserve/`, `tools/inkconvert/` | new programs |
| `README.md` | 18 lines added at the top, before this file |

## Not taken from upstream

Upstream's newer commits were reviewed (IDEAS.md). None is needed for agent contexts of 1K–70K:

- **Sparse 256K K/V, `.ikv` cartridges, K/V sharing:** approximate, and by upstream's own table slower than dense below about 70K.
- **Batch engine:** for evaluations and rollouts, not interleaved conversations.
- **Vectorized Q6_K unpack:** no gain on these files here.
- **`9378e01`** (one-token fix): pull request 2 already covers it.

A trial merge of `main` conflicts in `README.md`, `src/engine.rs` and `src/main.rs` (2026-11-29).

## Credits

Upstream engine: Eris. Pull request 2: Rowan. Ideas and fixes adopted from [inky](https://github.com/robotgamedevelopers/inky) (which in turn adopted this fork's native weights) and Caleb Jasik's pull request 4; each commit names its sources. Reviewed projects that shaped decisions are listed in IDEAS.md.
