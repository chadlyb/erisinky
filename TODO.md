# TODO

Engine work. The server's list is [inkserve/TODO.md](inkserve/TODO.md). Ideas not chosen yet, and what was ruled out, are in [IDEAS.md](IDEAS.md).

## Current

Exact speed work (replies stay bit-identical), in order:

1. ~~**A cheaper verify pass: expert grouping.**~~ Done (2026-12-01): `k_moe_routeT` grouped a verify pass's tokens by expert on one GPU thread (1.9 ms per pass at 8 tokens). It now uses 64 threads and also does the top-k: verify −4.5% at 8 tokens, DSpark +1.9% on agent turns, replies unchanged (DSPARK.md → Left on the verify path).
2. ~~**Fuse the small decode kernels.**~~ Measured, not worth it on an M5 Max (2026-12-01, 2K context, 11.0 ms step). The idea was that each dispatch costs a fixed ~4 µs. Here it doesn't: four empty dispatches with barriers per layer (192 per step) add 0.015 ms, ~0.1 µs each. The small kernels cost their own latency instead: one more decode mix adds 6.2 µs. Merging one into its neighbour keeps most of that, and the neighbours (matvecs over all of E) can't absorb a global reduction without reading far more. Also measured: the router's top-k as a separate kernel (`INK_SEP_TOPK`) is even with the fused one, and the attention combine fused into the attention kernel (`INK_FUSE_COMB`) is 5% slower. A cheaper reduction inside `k_mix` took the mixes from 0.79 to 0.66 ms but the step only from 11.02 to 10.98 ms, within noise. Per step, by class: mixes 0.79 ms, loop controllers 0.97, router with top-k 0.45, attention combine 0.36.
3. ~~**Attention at long context.**~~ Measured, already at the memory's rate (2026-12-01, `o6`). Decode step / attention: 11.0 / 0.80 ms at 2K, 11.8 / 1.62 at 16K, 12.7 / 2.42 at 30K, 14.0 / 3.79 at 54K. Of the 48 layer runs per token, 8 use full attention (physical layers 5, 11, 17, 23, the middle two in all three loop passes), reading 4 KiB of K/V per token each. From 2K to 54K that is 1.70 GB more for 2.99 ms more: ~570 GB/s, above the weights' best (~490 GB/s, NATIVE.md). The TODO's earlier "~5 of 15 ms at 30K" and "~210 GB/s" were older numbers and inky's hardware. So:
   - an exact kernel rewrite has almost nothing to take at long context.
   - the 8-bit cache (`--kv8`, not exact) gives only +1.9% at 30K and +3.1% at 54K: its kernel is limited by the dequantizing arithmetic (~320 GB/s of 8-bit data), not memory. Worth it only if that kernel reached the memory's rate (up to ~1.5 ms at 54K), and then it still needs a drift check.
   - at 2K, 24 splits is still the best (attention + combine 1.16 ms; 12 splits 1.32, 32 splits 1.14 but the step is slower, 48 splits 1.19).
4. ~~**DSpark's cost table.**~~ Measured, not adopted (2026-12-01). Whole cycles timed with `spectest` (draft + verify + the wait, over a GPU-chained plain step), 400 tokens at T = 1, depths 1–7:

   | Context | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
   |---|---|---|---|---|---|---|---|
   | 2K | 1.75 | 2.02 | 2.31 | 2.74 | 3.09 | 3.71 | 3.79 |
   | 8K | 1.81 | 2.06 | 2.36 | 2.73 | 3.10 | 3.67 | 3.80 |
   | 16K | 1.85 | 2.08 | 2.34 | 2.69 | 3.02 | 3.51 | 3.62 |
   | 30K | 1.96 | 2.15 | 2.42 | 2.73 | 3.05 | 3.49 | 3.60 |
   | `COST` in `src/serve.rs` | 1.64 | 1.88 | 2.22 | 2.6 | 3.0 | 3.4 | 3.8 |

   Context barely matters. Used in the server (interpolated by position), the table was slower on the 59 agent turns: 96.6 against 100.5 tok/s (half the replies differ, so noisy; `review`, the same length, went from 96.3 to 82.5). Higher costs at short depths push it to deep drafts and plain stretches. The old constants stay. `spectest` past ~32K tokens stops at a K/V capacity assert in `encode_prefill` (not investigated).

## Next

- **Optional: `attn-q6-out-q6`:** +6.4% decode, with drift at omlx oQ4e's level. Worth it if that speed matters more than the drift (NATIVE.md).
- **More decode speed for the 8-bit file.** The decode kernels are tuned (NATIVE.md → Decode layout): `native-q8rest-o6` decodes 6–8% below Q4_K_M. Beyond the fusions above:
  - the NV4 down projection reaches only ~370 GB/s
  - try a 32-lanes-per-superblock `dot_q4k` (it has the same ragged tail at K = 2304). Lookup tables for FP4 lost elsewhere (IDEAS.md → Ruled out)
- **Prefill ideas from chrispatil's tuning patches** (IDEAS.md; prefill only, so decode tok/s doesn't change):
  1. An 8-row MoE tile for experts with 1–8 tokens, so they don't run half-empty 16-row tiles (their patches 0020, 0035/0036: +3–4%). Here that's `k_moe_sg` in `src/prefill.metal`, about 1–2 days. First measure how many rows we actually waste.
  2. Cheaper dequant via lookup tables (their patches 0028/0030): about +1%.
- **Drift past 3K tokens** for `native-q8rest-o6`. It needs a reference tool with a larger context; erisinky's README tests only to ~16K.

## Later

- **DSpark** is in, opt-in (DSPARK.md): 1.28× on agent replies (1.13–1.44×) since its global layer was fixed (2026-12-01). Left:
  - deploy it and check real turns, with lanes, in the request log
  - a cheaper verify pass beyond the grouping above (it reads the union of the tokens' experts)
  - copying drafts on top of it, for text that repeats the context (an LZ77/PPM drafter replayed at 1.19× alone on agent transcripts; not measured together with DSpark)
- **Batched decode of several conversations.** inky has this; see the comparison and the measured ceiling in IDEAS.md → Serving. Interleaving (one at a time on the GPU) is done: inkserve/ARCHITECTURE.md → Lanes.
