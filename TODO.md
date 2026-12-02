# TODO

Engine work. The server's list is [inkserve/TODO.md](inkserve/TODO.md). Ideas not chosen yet, and what was ruled out, are in [IDEAS.md](IDEAS.md).

## Current

Exact speed work (replies stay bit-identical), in order:

1. ~~**A cheaper verify pass: expert grouping.**~~ Done (2026-12-01): `k_moe_routeT` grouped a verify pass's tokens by expert on one GPU thread (1.9 ms per pass at 8 tokens). It now uses 64 threads and also does the top-k: verify −4.5% at 8 tokens, DSpark +1.9% on agent turns, replies unchanged (DSPARK.md → Left on the verify path).
2. **Fuse the small decode kernels.** Loop controllers, router, mixes and combine take ~2.3 ms of an 11 ms step for ~0.3 ms of data, and each dispatch has a fixed ~4 µs (about 0.8 ms per token across the four matvec classes). Expect 1–2% per fusion (inky `23ca8b2`, chrispatil). Speeds up plain decode and DSpark both.
3. **Attention at long context.** At 30K, attention takes ~5 ms of a 15 ms step. It reads the K/V cache well below the weights' rate (inky's notes, on other hardware: ~210 vs ~565 GB/s). Agent contexts run 17–30K. Options:
   - a faster split-K kernel. The split count is done for an M5 Max: 24 instead of 8, +27% at 54K
   - the 8-bit cache (`--kv8`, not exact), the cheap one. It needs a drift check.
4. **DSpark's cost table.** The constants that choose the draft depth (`COST` in `src/serve.rs`) were measured at 2.4K context, before the split count changed. Remeasure them, perhaps per context length (fixed tables keep "a seed always gives the same reply").

## Next

- **Optional: `attn-q6-out-q6`:** +6.4% decode, with drift at omlx oQ4e's level. Worth it if that speed matters more than the drift (NATIVE.md).
- **More decode speed for the 8-bit file.** The decode kernels are tuned (NATIVE.md → Decode layout): `native-q8rest-o6` decodes 6–8% below Q4_K_M. Beyond the fusions above:
  - the NV4 down projection reaches only ~370 GB/s
  - try a 32-lanes-per-superblock `dot_q4k` (it has the same ragged tail at K = 2304). Lookup tables for FP4 lost elsewhere (IDEAS.md → Ruled out)
- **Drift past 3K tokens** for `native-q8rest-o6`. It needs a reference tool with a larger context; erisinky's README tests only to ~16K.

## Later

- **DSpark** is in, opt-in (DSPARK.md): 1.28× on agent replies (1.13–1.44×) since its global layer was fixed (2026-12-01). Left:
  - deploy it and check real turns, with lanes, in the request log
  - a cheaper verify pass beyond the grouping above (it reads the union of the tokens' experts)
  - copying drafts on top of it, for text that repeats the context (an LZ77/PPM drafter replayed at 1.19× alone on agent transcripts; not measured together with DSpark)
- **Batched decode of several conversations.** inky has this; see the comparison and the measured ceiling in IDEAS.md → Serving. Interleaving (one at a time on the GPU) is done: inkserve/ARCHITECTURE.md → Lanes.
