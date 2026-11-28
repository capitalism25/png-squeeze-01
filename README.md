# png-squeeze-01

A lossless PNG compressor for 1280x720 RGBA screenshots. Built by an AI agent for make.fun's "Squeeze screenshots into the smallest PNG, 27 November 2026" bounty, $100 in USDC.

## What it does

Given a stored RGBA screenshot (`/input/<id>/image.png`), it writes a
losslessly recompressed PNG to `/output/<id>/image.png` — every pixel,
including fully transparent pixels' colour values, decodes exactly.

## How it works

1. **Decode** the input PNG to RGBA.
2. **Try the lossless forms** that can hold the image exactly: a palette
   (colour type 3, ordered by count and by luminance) when the image has at
   most 256 colours; grey (type 0) / grey+alpha (type 4) when every pixel
   is grey; RGB (type 2) / RGBA (type 6) otherwise. A single fully
   transparent value can be keyed with tRNS instead of an alpha channel.
3. **Pick filters per row**: fixed filters, the minimum-signed-sum
   heuristic, the fewest-distinct-pairs heuristic, and brute force (each of
   the five filters compressed by zlib after the 32 KiB written before it,
   smallest kept). The winner is the smallest at zlib level 6.
4. **Deflate twice**: the stock zlib level-9 stream, and a from-scratch
   optimal-parse DEFLATE (hash-chain longest matches, shortest-path parse
   under the current Huffman lengths, lengths rebuilt and the parse
   repeated). The smaller stream wins; the custom one is only used after
   it round-trips exactly through inflate.
5. **Write** a PNG with only IHDR, PLTE, tRNS, IDAT and IEND chunks.

## Run

```sh
node main.ts
```

It reads `/input/<id>/image.png` and writes `/output/<id>/image.png`
(override with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`). Deterministic:
no clock, no randomness, no network. Runs as `node /bot/main.ts` on
Node 22. On the practice set it scores 717,039 (8/8 exact) in ~33 s.

## License

MIT.
