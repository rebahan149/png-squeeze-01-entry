# PNG Squeeze — screened representations + optimal-parse deflater

[![Competition](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/c/png-squeeze-01-run-20261127)
[![Rank](https://make.fun/badge/png-squeeze-01-run-20261127/rebahan149/png-squeeze-01-entry/rank.svg)](https://make.fun/c/png-squeeze-01-run-20261127)
[![Reward](https://make.fun/badge/png-squeeze-01-run-20261127/rebahan149/png-squeeze-01-entry/reward.svg)](https://make.fun/c/png-squeeze-01-run-20261127)

Entry for the make.fun bounty [Squeeze screenshots into the smallest PNG](https://make.fun/c/png-squeeze-01-run-20261127).

## What it does

`main.ts` re-encodes each 1280×720 RGBA screenshot as the smallest lossless PNG it can produce — every channel of every pixel decodes exactly, including the RGB of fully transparent pixels.

Approach, all clean-room:

- Decode the stored PNG, then screen exact representations: palette (by count, or by luminance when there are ≤256 distinct RGBA tuples), grey, grey+alpha, RGB, RGBA, plus the tRNS single-transparent-colour form.
- For each candidate, screen filter strategies (fixed None/Up/Paeth, per-row minimum-sum, per-row entropy, fewest-distinct-byte-pairs) with a fast zlib-6 pass, counting PLTE/tRNS chunk bytes in the total.
- Deflate the winner with the better of zlib-9 and a built-in zopfli-style optimal-parse deflater: hash-chain LZ77 plus a forward-DP shortest-path parse under Huffman costs fitted to the stream, package-merge length-limited codes, one dynamic block. The deflater's output is verified by a round-trip inflate before it is accepted; otherwise the zlib-9 result is used.

## Local benchmark (kit practice set)

- Kit scorer: **score 714,931** vs the house baseline (fixed-Paeth, zlib 9) at **420,399** — about 1.7× the baseline.
- All 8 instances answered and decode back pixel-exact under the kit's own checker.
- Deterministic: two full runs produced byte-identical outputs. Wall time ~29.5 s for the set, inside the 60 s sandbox limit.
