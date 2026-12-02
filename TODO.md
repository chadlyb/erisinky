# TODO

Engine work. The server's list is [inkserve/TODO.md](inkserve/TODO.md). Ideas not chosen yet, and what was ruled out, are in [IDEAS.md](IDEAS.md).

## Next

- **Optional: `attn-q6-out-q6`:** +6.4% decode, with drift at omlx oQ4e's level. Worth it if that speed matters more than the drift (NATIVE.md).
- **Attention at long context.** At 30K, attention takes ~5 ms of a 15 ms step. It reads the K/V cache well below the weights' rate (inky's notes, on other hardware: ~210 vs ~565 GB/s). Options:
  - a faster split-K kernel. The split count is done for an M5 Max: 24 instead of 8, +27% at 54K
  - the 8-bit cache (`--kv8`, not exact), the cheap one. It needs a drift check.
- **More decode speed for the 8-bit file.** The decode kernels are tuned (NATIVE.md → Decode layout): `native-q8rest-o6` decodes 6–8% below Q4_K_M. What's left:
  - the small, latency-bound kernels (loop controllers, router, mixes, combine): ~2.3 ms per step for ~0.3 ms of data. Fuse them.
  - the fixed ~4 µs per dispatch (about 0.8 ms per token across the four matvec classes): fuse or overlap dispatches
  - the NV4 down projection reaches only ~370 GB/s
  - try a 32-lanes-per-superblock `dot_q4k` (it has the same ragged tail at K = 2304). Lookup tables for FP4 lost elsewhere (IDEAS.md → Ruled out)
- **Drift past 3K tokens** for `native-q8rest-o6`. It needs a reference tool with a larger context; erisinky's README tests only to ~16K.

## Later

- **DSpark** is in, opt-in (DSPARK.md): 1.28× on agent replies (1.13–1.44×) since its global layer was fixed (2026-12-01). Left:
  - deploy it and check real turns, with lanes, in the request log
  - a cheaper verify pass (it reads the union of the tokens' experts)
  - copying drafts on top of it, for text that repeats the context (an LZ77/PPM drafter replayed at 1.19× alone on agent transcripts; not measured together with DSpark)
- **Batched decode of several conversations.** inky has this; see the comparison and the measured ceiling in IDEAS.md → Serving. Interleaving (one at a time on the GPU) is done: inkserve/ARCHITECTURE.md → Lanes.
