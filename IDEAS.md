# Ideas

Everything considered but not (yet) chosen, with its evidence, and what was ruled out, so it isn't tried twice. Chosen work is in [TODO.md](TODO.md) (engine) and [inkserve/TODO.md](inkserve/TODO.md) (server). When an idea is picked, move it there; when it's done or dropped, move it to the last sections with the result.

Numbers marked *ours* were measured here (M5 Max, 2026-11-29, `native-q8rest-o6` unless noted). Others are their authors' claims, mostly on other hardware; none of those were reproduced.

## Sources

| Short name | What | Reviewed (2026-11-29/30) |
|---|---|---|
| erisinky | [Eriskii/erisinky](https://github.com/Eriskii/erisinky) `main` at `4be5bed`, pull requests 3 and 4 | diffs, README |
| inkling-ikv | [write-up](https://eriskii.net/research/inkling-ikv), [code](https://github.com/Eriskii/inkling-ikv) | write-up; benchmark reports at `ab18bc6` |
| djkz | [djkz/inkling-ikv](https://github.com/djkz/inkling-ikv) at `f0deb79`, [djkz/erisinky](https://github.com/djkz/erisinky) at `b0486e7` | README, engine diff (140 lines over `4be5bed`), loop guard and budget code; nothing built |
| inky | [robotgamedevelopers/inky](https://github.com/robotgamedevelopers/inky) | docs, selected commits, benchmarked |
| chrispatil | [inkling-2-mini-metal-kernel-tuning](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning) (Strata, M3 Max) | README |
| inky-lambda | [antstanley/inky-lambda](https://github.com/antstanley/inky-lambda) (CUDA) | docs |
| inkling-server | [kjaanson/inkling-server](https://github.com/kjaanson/inkling-server) (M1 Pro) | docs |
| inkspren | [orual/inkspren](https://github.com/orual/inkspren) (ROCm; its Metal part is close to upstream erisinky) | docs, result files; again at `f087529` (2026-11-30): new commits, docs, loop-escape code, AIME results |
| loopcd-ots | [tchayintr/apple-loopcd-off-the-shelf](https://github.com/tchayintr/apple-loopcd-off-the-shelf), [paper](https://arxiv.org/abs/2610.02185) | README. No license file: don't copy its code |

Not reviewed: [Hellblazer/erisinky](https://github.com/Hellblazer/erisinky), [jasikpark/erisinky](https://github.com/jasikpark/erisinky) (beyond its pull request 4).

## Speed

- **DFlash2 drafter** ([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), Apache-2.0, 990 MB). *Measured, not worth porting yet.* Offline (MLX, real taps and sampled text, 48 texts, 8,557 tokens, mostly coding-agent turns, T = 1):
  - It proposes well: about 2.6–3.5 tokens kept per cycle at depth 3 on most prompts, 2.7–5.9 at depth 7 (one planning prompt: 2.1–2.3).
  - But checking costs too much here: a verify pass over 2 / 3 / 4 / 6 / 8 tokens takes 17.4 / 20.2 / 23.9 / 33.3 / 41.5 ms at 2K, against 11.1 ms for a plain step (5 and 7 tokens, used below for depth 4 and 6, are interpolated). Projected speed over plain (assuming a 3 ms draft and 1 ms host time, neither measured for DFlash2): 1.09 / 1.11 / 1.05 / 0.98 / 0.87× at depth 2 / 3 / 4 / 5 / 7, and 1.14× with the width chosen by confidence (1.10–1.19× for a 4–2 ms draft). Perfect foresight: 1.54×.
  - DSpark in the same test, real wall time: 1.06× adaptive, 1.07× always depth 3 (the same projection gave 1.10×, so it is about 3% optimistic). So DFlash2 would add a few percent over DSpark, for a new drafter's kernels.
  - Its authors' 2–2.7× and inkspren's +27% come from GPUs where a verify pass is relatively cheaper. What would change the verdict: a cheaper verify pass (at T = 4 the experts alone time at 15 ms of its 23.9).
- **A drafter that fine-tunes as it goes** (online speculative decoding; the verify pass hands the target's distributions over for free). *Measured offline, not worth building* (*ours*, 2026-12-01). Replay in MLX of 9 recorded agent sessions (8K–63K tokens; the drafter's features dumped by a dev `tapdump` from the engine's prefill; the target's distribution from its head on the last feature). At every second or fourth position inside the model's own messages: the drafter's acceptance Σ min(p, q) per draft, then training on positions already seen (KL(p‖q), Adam, batches of 8). Frozen DSpark on `errors`: 3.21 tokens per cycle at depth 3 (these prompts' earlier model turns are predictable, so this runs above live numbers).
  - Online, every setting was at best even: the Markov head's projection (3.9M parameters) 3.21 / 3.19 / 3.10 at learning rates 1e-5 / 3e-5 / 1e-4; rank-8 adapters on `o_proj` and `down_proj` of the 3 layers 3.14 / 2.49 / 1.20 at 1e-4 / 1e-3 / 3e-3.
  - Upper bound, scored on the positions it trained on (300 positions, several passes): the Markov head took the loss from 1.19 to 0.85 and acceptance from 3.27 to 3.31; the adapters, loss to 0.42 and acceptance to 3.41 (+4%) after 4 passes. Memorizing the text barely helps: the loss is mostly the target's own uncertainty, which acceptance can't beat, and where the target is sure the drafter already agrees.
  - So the session-specific gain is small even in hindsight, and online updates cost more than they bring. Copying (an LZ77/PPM drafter, 1.19× alone in replay) is the cheaper way to use a session's own text. Scripts: `replay.py`, `oracle.py` (not in the repository).
- **Draft length from confidence** (inkspren: +6.7%, 10 of 10 runs). In the projection above it is worth about 3% over the best fixed depth for DFlash2. DSpark's costs are constants (`COST` in `src/serve.rs`), measured on this M5 Max before the split count changed; its adaptive mode (95.1 tok/s) is not better than always depth 3 (96.2) here. Costs timed at run time would break "a seed always gives the same reply"; remeasured fixed costs would not.
- **Split count on other GPUs.** 24 is the best on an M5 Max (*ours*: +4% / +12% / +27% at 5K / 19K / 54K); every other GPU still uses 8. Only for others who run this: sweep `INK_SPLITS`.
- **4-bit K/V cache** (inky, erisinky; `--kv4`). inky: 72.9 against 43.0 tok/s for its 8-bit cache at 42K, one stream, M5 Max; mean KL 0.007–0.017. Lossy. In our server benchmark inky's default 4-bit mode was 3–6% slower than its exact mode (*ours*, ~17K). Needs a drift check like `kv8`.
- **Fuse small decode kernels** (inky `23ca8b2`, chrispatil). *Ours*: mixes, combine, router and controllers take ~2.4 of 11.3 ms per step at 2K. `k_mix` already runs 768 threads at 3 elements each, close to where chrispatil's +4.6% and +2.3% ended. Expect 1–2% per fusion. chrispatil's other gain: score saved states one barrier group earlier (+2.7%). *Measured since* (2026-12-01): a dispatch with its barrier costs ~0.1 µs here, so fusing saves little; see TODO.md item 2.
- **8-row MoE tile in prefill** (chrispatil): +3.0%, M3 Max. Not checked against our tile sizes.
- **Interior fast path in prefill attention** (chrispatil, inkspren): skip relative-bias, window and causal checks for blocks fully inside: +0.6% and, at 32K, ~3%.
- **Split submission** (chrispatil): commit the first dispatches while encoding the rest, +2.5–3.3% there. Probably less here: the GPU-chained loop already keeps a step queued.

## Serving

- **Batched decode of 2–8 conversations.** *Ours*, against inky's server at ~17K: we finish first up to 8 agents with 250-token replies and are even at 4 with 1,000-token ones; inky wins from 8 with long replies (1.3× at 8, 1.6× at 16). Porting its lanes isn't attractive (src is ~98,000 lines larger, other attention arithmetic). The verify pass's small-batch kernels are our start. Until then: run inky beside this for swarms of 8 or more with long replies. Lanes (`Engine::swap_kv`) give it the separate contexts; the kernels would need a position, rings, K/V and convolution state per row. Replies would no longer be bit-identical to running alone. The ceiling, *ours* (2026-11-30, timing only, GPU time, no sampling or host time): the verify pass, with each row given the experts recorded from a different conversation (16 texts: 8 coding prompts, 8 other) and its own K/V buffers, attended with the decode kernel. Total speed against plain decode steps, all 16 texts:

  | Context | one step | 2 rows | 3 | 4 | 6 | 8 |
  |---|---|---|---|---|---|---|
  | 2K | 11.0 ms | 1.29× | 1.52× | 1.65× | 1.69× | 1.75× |
  | 19K | 12.1 ms | 1.25× (104 tok/s) | 1.45× | 1.56× (129) | 1.60× | 1.65× (137) |
  | 45K | 13.6 ms | 1.22× | 1.37× | 1.46× | 1.49× | 1.54× |

  - Coding prompts only: 0–0.07× more. Unrelated rows read 14.8 / 26 / 44 distinct experts per layer for 2 / 4 / 8 rows; consecutive tokens of one text 12.5 / 19 / 29.
  - Attention costs each row as much as it costs a plain step, so the gain shrinks as contexts grow.
  - Reserve: reading experts at a plain step's rate would give roughly 1.7× at 4 rows and 19K (*estimate*). The grouping `k_moe_routeT` did on one thread (0.8 ms per pass at 4 rows, 1.9 at 8) is parallel since 2026-12-01 (0.2–0.3 ms with the top-k); the table above predates that.
  - Decoding is 97–98% of the server's work in the logs of four sequential runs (2026-11-22/23: 18,869 s decode, 567 s prefill, 86–94% of prompt tokens cached), so agents that always decode together would finish their GPU work at most ~35% sooner with four, ~19% with two (19K column). Real agents overlap less, and those runs had one request at a time, so they say nothing about overlap. Worth it only if several really decode at once: check real traffic first.
- **Finish equal work in order.** Lanes make agents with equal work finish each turn 8–12% later. Letting a request run longer once it has started (fewer, longer turns, or shortest first) would give some of that back.
- **Better eviction than LRU.** Agents taking turns is LRU's worst case: 16 agents at 8 GB reuse 32% of their prompts, at 16 GB 73% (*ours*). Evict by what is cheapest to rebuild, or keep shared openings longest.
- **Smaller parked state.** K/V in 8 bits while parked would halve it, but is not exact.
- **Regenerate with no prefill** (inkling-server): keep the last logits with a point. Today the last two tokens run again.
- **A point before the last user message,** for retries and edits (inkling-server's open issue).
- **Finish a long prompt when the client leaves** (inkling-server). A request stopped in its prefill keeps what it has computed, and a retry goes on from there; it doesn't finish the rest.
- **Stream tool-call arguments piece by piece** (inkling-server). Today a call arrives whole.
- **Keep-alives for non-streaming requests:** leading whitespace in the JSON would work, but fixes the status at 200.
- **inkserve restarts a failed engine itself** instead of exiting.
- **Prepare expected file reads while idle** (inkspren): precompute the state after a likely tool result.
- **GPU top-k candidates for the CPU sampler** (inky `9414320`, inkspren): the exact draw from a short list, so top-k / top-p requests chain. inky's commit wasn't fully tested.
- **An Anthropic Messages API** (inky, inkspren), for clients that speak only that.
- **Position-free document cartridges** (inkling-ikv). Digest a file once, paste it at any offset. Approximate: 16–17 of 25 tasks, against 21–25 at full precision; inky and Eris recompute 1,000–2,500 tokens around a paste. 46K tokens in 1.8 s there; a plain prefill is ~13 s here (estimate). Only for large documents read again and again. Its authors' agent runs (one task, one run per setup, effort 0.1) show no gain with a dense cache: 552 s with cartridges against 402 s without, after four files pasted together confused the model. With the sparse cache 366 s and 488 s against 468 s, the faster one with the worse patch. Less time to first token, more turns.
- **Sparse paging** (erisinky, inky, inky-lambda). Dense wins below ~70K by Eris's own table. Only for far longer contexts than agents use here.
- **Images and PDFs** (inkling-server: the mmproj encoder, 8.4e-3 from llama.cpp's embeddings).
- **Attention LoRA adapters** (inkling-server): 10–13% slower on an M1 Pro.

## Quality

- **Loop escape** (inkspren; GPL-3, as here). Two detectors, one action: 16 attention heads (layers 15–17 and 20–23) are zeroed for about 16 tokens. One watches 64 expert channels, the other (`CycleEscape`, new) compares the last 512 output tokens on the CPU and fires only on exact repeats (6 of a period up to 8 tokens, 4 up to 32, 3 up to 128).
  - *Their evidence:* 6 of 9 selected hard problems against 4 without. With the second detector, AIME 2026 went from 26 to 29 of 30 and 23% fewer tokens (their result files, read here; one run, one seed, IQ3 weights): 25 of the 26 earlier solves unchanged to the token. But the token cap doubled (65K to 131K) and one of the three rescues needed 95K tokens, and that problem's loop was one of those the detector was built on. So two clean rescues.
  - *Ours:* in four runs' logs (2026-11-22/23), 32 of 794 requests hit the 8,192-token thinking budget, and 21% of all generated tokens were in those replies' thinking. Whether they were loops isn't known: no text is logged.
  - *Measured, not worth building* (*ours*, 2026-11-30: `o6`, T = 1, no thinking budget, 16,384-token cap; 60 AIME 2025/2026 problems at effort 0.7 and 24 coding prompts at 0.9 and 0.7, one run each). In 44 of 84 runs the thinking passed 8,192 tokens and 30 runs hit the cap. No run was repeating when it ended. The detector fired in 3, and all 3 repeats ended by themselves. No fuzzy loops either: at most 6% of a capped run's 16-token sequences had occurred before in it. The model runs long rather than stuck. Not covered: loops past 16K tokens (inkspren's come late; our default budget ends thinking at 8,192 anyway), long agent contexts.
  - *What the same runs say about the budget:* of 23 AIME runs past 8,192 thinking tokens, 11 went on to finish with the right answer, 1 with a wrong one and 11 hit the cap. Rerun with the budget (same prompts and seeds, token for token the same up to the cut): 10 of the 11 stayed right, the wrong one stayed wrong, and 2 of the 11 capped ones became right (both already had that answer in their thinking before the cut). 12 right against 11 finished right, so on all 60 problems 47 against 46: no loss seen, with 37% fewer tokens on these 23 and 28% on all 60 (the unlimited runs stopped at 16,384, so against no cap it saves more). One seed, math only: coding isn't graded.
  - A real exact loop: a system prompt that speaks of a repository, with no tools declared, makes the model write broken tool calls (207 of 209 malformed with `o6`, 279 of 350 with Q4_K_M, 40 short runs each), and one such run repeated to its 16,384-token cap, outside thinking, where the budget doesn't apply. With a tool declared all 81 calls were well formed. Both weight files do it.
  - *A wider detector is worse* (*ours*, 2026-11-30: djkz's guard, ported, over recorded thinking, AIME 2025 and 2026 at effort 0.7). Its low-novelty rule (few new token pairs per 64) fires in 29 of the 46 solved runs, usually well before their ends, and in all 11 that hit the cap: it finds length, not loops. Its exact-repeat and 4-gram rules fire in none of the solved and 2 of the capped, and those repeats ended by themselves. Not run live: a reply cut short might still be right.
  - Their Metal sensor kernel adds the excess without the (1 − decay) factor the ROCm one has, so it would trip about 10 times as easily: copy the ROCm formula.
- **Extra passes and dropped experts** (djkz). Running the loop a fourth time while decoding scores 0–1 of 10. Dropping the top expert from the last pass on keeps 9 of 10 (the flag also drops it in the six layers after the loop, which the README doesn't say). Using either as an uncertainty signal costs half the speed, and the plain logit margin does better (0.82 against 0.69–0.72, 20 cases). No result files in the repository. Nothing to take.
- **More loop passes, gated on uncertainty, and blends of the pass outputs** (*ours*, 2026-12-02; `o6`; dev probe not kept). The looped core (layers 6–17, 3 passes) restarts from the prelude every pass and reads the previous pass's output as messages, so pass outputs o₁, o₂, o₃ form an iteration. Measured as next-token NLL, bucketed by the plain step's entropy, on two AIME traces of the model's own (one solved, one failed), an agent transcript and a doc it didn't write. Each variant changed only the current token, from the plain 3-pass history and conv state:
  - *A 4th pass everywhere* (prefill too) more than doubles NLL on model text (0.22 → 1.16), worse in every entropy bucket. It also needs the loop controllers' `tanh` argument clamped: the 4th pass drives the gain/forget pre-activations past where Metal's fast `tanh` returns NaN (±15 is exact in f32). 5 passes failed for another reason: the per-execution expert log (`sel_log`) has room for 64 executions (see the varloop entry below).
  - *A 4th pass for the current token only*: 0.28 → 0.39 (solved trace). Half and quarter steps toward it: 0.30, 0.285.
  - *Extrapolation* o₃ + β(o₃ − o₂) ("dloop"): β = ¼ ties, β = 1 is 0.30, and on the H ≥ 2 tokens 2.00 → 2.38. A quadratic through o₁..o₃ is worse: 2.00 → 3.26 there at "pass 4", 2.45 at "pass 3.5".
  - *Damped messages* (pass 3 reads ½ or ¼ of pass 1's output mixed into pass 2's), and 4 passes damped at ¾: ties at best (0.281–0.285; doc 2.114 against 2.115).
  - *Gating* on entropy doesn't help: the high-entropy tokens are where every variant hurts most.
  - The passes don't converge (|o_p − o_(p−1)| / |o_p| ≈ 0.4, 1.2, 0.6), so o₃ is a trained readout point, not a limit to extrapolate to. More loops would need training with a variable pass count.
  - *One real gain, on reading:* ½ a step toward a 4th pass cut NLL 7% on a stretch of agent transcript that was all tool and system text (0.98 → 0.92). All of it is on tokens whose bigram occurred earlier in the context, i.e. copying: 0.559 → 0.447 there (942 tokens), none on the rest (1.70 → 1.71). It isn't smoothing: a higher temperature makes those copy tokens worse (0.494 → 0.509 at T = 1.2 on a 599-token part where the half step gives 0.393) and helps only the novel ones. On text the model writes, copy tokens don't gain (AIME: 0.131 → 0.135, 0.280 → 0.299). Applied only to tokens the model reads ("deep-read prefill", one step at a time: their step also runs a 4th pass and the coda reads half of it; the model's own tokens stay plain and are the ones scored), it changes nothing the model writes afterwards. With only the coda's K/V changed: +0.000 to +0.003 NLL (± 0.001–0.003) on three agent transcripts (1.2K–2.5K model tokens each), copy and novel tokens alike, and nothing on two AIME traces with the problem read deeper. Also keeping the 4th pass's K/V in the last core pass's slots hurts (+0.009 to +0.058, mostly on novel tokens). The model's copies of tool text were already near-certain there (NLL 0.005–0.10), so there was little to gain.
  - *Jittered ensembles* (K = 4 antithetic Gaussian copies of the embedding or the prelude output, 0.1–1× RMS, probabilities averaged; 599 tokens per set): no better than raising the temperature of the plain step, at K times the cost. The model barely reacts below ~1× RMS: the RMSNorms absorb it.
- **Confidence-weighted voting** (*ours*, 2026-12-02; `o6`, T = 1, min-p 0.05, effort 0.7, 16K cap; the 18 AIME 2025/2026 problems missed in at least one of two earlier runs, 8 samples each). Confidence of a trace = minus its mean entropy over the last 256 tokens (scored afterwards by replaying the trace; the decode step has the numbers already). It separates right from wrong answers with AUC 0.76 (the whole last 2,048 tokens: 0.72; the least confident 256-token window: 0.66). Voting weighted by exp(10 · confidence) gets 12.0 of 18, against 10.1 for a plain majority and 7.1 for one sample. Over random subsets of the 8: +0.5 at 2 samples, +0.3 at 4, +0.9 at 6. Weight scales 3–20 and windows 64–1,024 tokens all give about the same. Trusting the single most confident trace is worse than a majority (as in Kang et al. 2025); keeping the more confident half before voting gains nothing at these counts. This matches DeepConf (Fu et al. 2025, arXiv:2508.15260: tail or local confidence works, whole-trace confidence doesn't), here at 2–8 samples rather than 512.
  - *It doesn't carry over to fresh problems* (24 original AIME-style problems written for this, answers checked by brute force, 6 samples each): AUC 0.43, and the wrong answers often end the most confident (computation slips stated with certainty; AIME's wrong answers look like muddled reasoning instead). Majority voting: 18.0 → 19.0 of 24 (single sample → vote); gentle weighting (scale ≤ 3) ties the majority, scale 10 loses 2. Voting helps only where the model is sometimes right: 4 of the 24 are wrong in every sample. Over both sets, majority voting gains about 4–5 points at 6–8 samples; weight by confidence gently or not at all.
  - *Stopping early on these hard problems doesn't pay:* stopping at a confident trace or when two answers agree gives 10.4 of 18 at 5.0 samples, against 10.8 for 6 fixed. Wrong answers agree too. Not measured yet: how often the easy problems would stop after one sample.
- **Mixing two models' probabilities** (*ours*, 2026-12-02): Inkling 2 Mini (`o6`) and TML-d24-varloop-research (Q8_0 from ggml-org; the same tokenizer), 50/50 per token, each with its own history. NLL −17% on tool output (with varloop at 1 pass, its cheapest) and −2.7% on a document (at 3 passes), more than any temperature gives. Switching to varloop on uncertain tokens instead of mixing is worse than Inkling alone. On Inkling's own AIME text mixing costs a little (0.222 against 0.220, gated). Not measured on generated answers; SAFE (Yun et al., arXiv:2510.15346) finds mixing at every token often hurts long generations and mixing at under 1% of chosen tokens helps.
- **TML-d24-varloop-research at 1–5 passes** (*ours*, 2026-12-02; Q8_0; our engine runs it unchanged, the pass count set at build time). NLL improves from 1 to 3 passes and is flat at 4 and 5 (doc text 1.897 / 1.820 / 1.751 / 1.739 / 1.741). On tool output 1 pass is best (1.03 against 1.21 at 3). Re-running low-margin tokens at 4 or 5 passes over a 3-pass history (djkz's `emargin`) changes nothing at any threshold. More than 4 passes also needs the decode arena's per-execution expert log (`sel_log`, room for 64 executions) enlarged: 5 passes write 72 and overwrite the expert activations after it.
- **LoopCD** (paper; in inky `--loopcd`, off by default; on by default in inkspren as LoopCD-Hidden). loopcd-ots found no significant change even on Ouro, a model trained to loop (−0.3 and +0.5 points). inkspren's own runs (greedy, 16K limit): LoopCD-Hidden 26 of 30 on AIME 2024 against 27 without, 2 of 10 on new problems against 4. A small set, no sign of a gain. Costs ~15% decode in inky-lambda (119.6 to 101.8 tok/s). Needs an accuracy test first.
- **Check long context against llama.cpp:** logits beyond ~16K, see TODO.

## Safety and tests

- **Last-threadgroup reductions** (erisinky pull request 4, inkling-server). Wrong on M1; correct on M5 in practice. The barrier is in; on GPUs before Apple10 the fused paths should be off (`k_topk`, `k_norm`), as both do. Needed only if someone runs this on an older Mac.
- **Clamp expert ids** (inkling-server), so a NaN can't read outside the weights.
- **Apple7–9 prefill** (erisinky pull request 3): 1.2× on an M4 Max. Same condition.
- **Rust tests that run in CI.** The fork has no CI; `cargo test` covers only `src/prefix.rs`.
- **An end-to-end case for shared state pages** in `prefix_test.py`: the same tokens once generated and once prefilled. Today only the unit test catches sharing without comparing.
- **Uncommitted changes in the old checkouts** (`src`, `tune`) that predate this repository: check that all of it is here before deleting them.

## Ruled out

| What | Why |
|---|---|
| Vectorized Q6_K unpack in prefill (erisinky) | *Ours*: identical bits, no gain on `o6` or Q4_K_M. 8% slower for one kernel on M1 (inkling-server) |
| Decode lookup tables and other FP4 unpacking (chrispatil) | A dozen variants, all flat or slower (up to −10%), M3 Max |
| Tensor-core attention in decode (inky) | About a third of the normal rate at 32–64 lanes; they turned it off |
| 32-bit loads of NV4 codes | *Ours*: 6% faster prefill, wrong bytes: a block is 18 bytes, so its codes are only 2-byte aligned. An "exact" check that used the same load agreed with it |
| inky's prefill | *Ours* is 1.4× to 2.4× faster at 2K to 54K, same weights |
| inky's float64 Q8_0 rounding in inkconvert | Could change the drafter's bytes |
| Scaling the Gumbel noise instead of dividing the logits (inky) | Can change which tokens a seed gives, for no gain |
| Returning −1 for invalid logits (inky) | The next step, already queued, would embed token −1 |
| Parallel GPU queues (inkspren) | 5–14% slower |
| Lanes for 2–3 conversations (inky) | By its own table two lanes total less than one (66 against 73 tok/s) |
| Erisinky's one-token fix `9378e01` | Covers less than pull request 2, which is merged here |
| `reasoning_effort: none` turning thinking off in the server | The prompt is exactly the template's, and the model thinks at level 0, as its card says. *Ours* (2026-11-30): 21 of 21 short replies thought on Q4_K_M and on `o6`, 126 and 136 tokens on average (103 and 110 at `low`). Clients that want none send `thinking_budget: 1`: at `low`, 15 of 15 right on both (a tiny sample), at `none` 12 and 13; tool calls valid in 24 of 24. Reconsider for clients that can set only effort |

## Done

2026-11-29/30, all in `inkserve`: the window scratch is zeroed, invalid logits and failed GPU commands stop the reply, control tokens in text stay text, 24 splits on an M5 Max, inkconvert checks, parked conversations, cartridges, shared pages, keep-alives, lanes (requests interleaved; inkserve/ARCHITECTURE.md → Lanes).
