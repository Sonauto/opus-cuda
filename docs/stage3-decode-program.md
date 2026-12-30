# Stage 3 as a decode program: a design note

Status: implemented (`opg_stage_bands_prog` in `src/opg_stages.h`, the program writer in `src/opg_celt.h`), with these
differences from the proposal below:

- The parse resolves everything the reconstruction needs, including what depends on the reconstruction's integer side:
  the collapse masks (for a partition with pulses split in blocks, from its pulse positions, without storing them),
  which partitions without pulses are left empty, noise-filled or folded, and the position of every noise draw in the
  frame's sequence. Stage 3 has no tree to walk: it reads one record per partition.
- The program is written into the frame's own coefficient region of the sample buffer instead of memory of its own. A
  stereo 20 ms frame has room for 480 records of 16 bytes; frames at 96 kb/s take about 100 and at 256 kb/s up to about
  440. A frame whose program does not fit is parsed again in stage 3.
- The fused IMDCT was built and measured, then removed: on an RTX 4090 it was slower than the separate cooperative
  IMDCT (286 against 284 ms), because a warp then ran both channels' transforms of its frame in turn.
- Stage 3 is latency-bound: its time is in proportion to 1 / (blocks per SM) (measured from 3 to 7 blocks of one warp).
  So shared memory is kept small: the folding buffer, written as each band is finished and read only where a band folds,
  lives in device memory (a slot per block), with a band's folding source (when it has to be transformed from the
  folding buffer) and the (de)interleave scratch; and a 20 ms frame's bands are reconstructed in two groups (bands 0-18,
  then 19-20), each written out before the next, so the workspace holds 480 coefficients per channel instead of 800.
  Such a frame's program is laid out in two arrays, the second group's in the part of each channel's region that the
  first group's output does not cover. Shared memory is 4.0 KB per frame: 20 blocks per SM, and the registers (91)
  would allow 21. Blocks of several frames, to share the 1 KB each block reserves, need the registers held to 80, which
  spills and is slower.

Measured on 128 songs from an internal test set (1,364,889 frames, one batch, RTX 4090), best of 3:

| stage (ms) | before (re-parse) | decode program |
|---|---:|---:|
| 1 parse | 34.6 | 54.5 (now 21.7: the parse's state in registers, the energy symbols as 16-byte records) |
| 3 bands | 244.5 | 50.2 |
| all stages | 381.7 | 191.5 |

Stage 1's added time is the program writer's bookkeeping; the collapse-mask pulse decode costs about 0.2 ms. In stage 3
the pulse decode (`cwrsi`) and the spreading rotation still run one lane per partition and are its largest parts.

The proposal as it was written:

## Where stage 3's time goes

Stage 3 re-parses each frame and reconstructs its bands (PVQ decode, spreading rotation, Haar and Hadamard steps,
folding, stereo merge, denormalisation). It is the largest stage: on 128 test songs (1,364,889 frames, one batch,
RTX 4090) it takes 244 ms of a 382 ms decode.

Ablations, each a build that skips one piece (output wrong, timing only), before the register-carried rotation landed:

| variant | stage 3 (ms) |
|---|---:|
| as is | 263.0 |
| parse only (no reconstruction) | 31.5 |
| without the spreading rotation | 214.0 |
| without Haar / Hadamard | 239.5 |
| without the PVQ index decode (`cwrsi`) | 247.5 |
| without denormalisation | 252.8 |
| without renormalisation | 262.7 |

The reconstruction is 88% of the stage, and no single function dominates: about 133 ms is spread over everything else.
The kernel runs one thread per frame with about 8 KB of private arrays (three 176-float band workspaces and a
1,248-float folding buffer). At full occupancy that is megabytes per SM of local memory, far beyond L1 and L2, and with
32 different frames in a warp the accesses and the control flow diverge.

## Why not one warp per frame with lane 0 parsing

That shape would keep the workspace in shared memory, but lane 0 would run the range decoder and the bit allocation for
one frame while the other 31 lanes wait. Today the parse runs on 32 frames per warp at once and costs 31.5 ms in stage 3;
on one lane per frame it would cost several times that. And the largest float pieces stay sequential under
bit-exactness: the rotation's stride-1 pass is a dependent chain, the inner products have a fixed four-partial-sum
order, and `cwrsi` decodes an index digit by digit.

## The proposal: parse once, reconstruct from a program

Stage 1 already runs the whole parse (it has to, for the final range). It would also write a compact program: what
stage 3 needs to rebuild the bands, without the bitstream. Stage 3 then runs no range decoder at all.

### Program format (per frame, variable length, offsets from a prefix sum)

- Frame header: channels, LM, end band, short blocks, spread, intensity, dual stereo, anti-collapse on, the frame's noise
  seed (the previous frame's final range, known after stage 1), silence.
- Per band: N, B after the time-frequency changes, tf_change, recombine and time-divide counts, the fill and collapse
  masks, and for stereo bands inv, itheta and the mid/side gains.
- Per partition split: itheta (the mid and side gains follow from it with libopus's integer formulas).
- Per leaf, in decode order: offset in the band, N, B, K (pulses, 0 for a folded or noise-filled leaf), the PVQ index
  (32 bits), the leaf gain, and for K = 0 the fill mask and the folding source offset.
- Per leaf: the number of noise draws before it in the frame (a running count), for the seed below.

Size: a few bytes per leaf plus a small header. A typical 20 ms stereo frame has some tens of leaves, so roughly 0.5 KB
per frame on average: about 0.7 GB for the 1.36 M frames of the test batch, less with a narrower encoding of the index
and gain fields.

### The noise seed in closed form

The noise fill and the dithered folding draw from libopus's LCG, x' = 1664525 x + 1013904223 mod 2^32, in decode order,
so the leaves of a frame are chained through the seed. But n steps of an affine map are an affine map:
x_n = A_n x + C_n with A_n = a^n and C_n = c (a^(n-1) + ... + 1), both mod 2^32, computed by repeated squaring of the
pair (A, C) in O(log n). With the running draw count in the program, each leaf computes its own starting seed and the
leaves no longer depend on each other through the seed. Anti-collapse starts from the seed left after the last band,
which is the same computation with the frame's total count.

### Folding dependencies

A leaf without pulses folds from the normalised output of an earlier band of the same frame (libopus's `norm` buffer). So
bands are reconstructed in order wherever a later band folds from an earlier one, and everything else is independent:
the leaves of a band, and the bands that do not fold. Whether a band folds and from where is in the program, so the
reconstruction can schedule independent bands together.

### The reconstruction kernel

One warp per frame. The frame's two channels of band workspace and its folding buffer sit in shared memory (one copy per
frame, not per thread; about 8 KB per warp). The warp walks the bands in order:

- the leaves of a band in parallel across lanes: `cwrsi` and the rotation chains on one lane per leaf (they are
  sequential), the scaling, collapse masks and renormalisation spread over the lanes;
- Haar, Hadamard (de)interleave, stereo merge, the lowband copy and denormalisation spread over the lanes, element by
  element;
- the band written to the output once, coalesced.

Every element gets libopus's operations in libopus's order, so the output stays bit-exact. Only the order across
independent elements changes, as in the cooperative IMDCT and de-emphasis kernels.

### IMDCT fusion

At the end of the reconstruction the frame's coefficients are already in shared memory, where the cooperative IMDCT
(stage 4) wants them. The same block can run the IMDCT and write samples instead of coefficients, saving a write and a
read of every coefficient and a kernel launch.

## Expected effect

- Stage 3 loses the 31.5 ms re-parse. Stage 1 gains the program writes, estimated 10–20 ms.
- The reconstruction moves from divergent, local-memory-bound threads to coalesced shared-memory work, estimated 3–4×
  faster: stage 3 from 244 ms to about 60–120 ms.
- With the IMDCT fused, the decode of the test batch would go from 382 ms to roughly 230–300 ms (about 1.3–1.7×).

## Cost and risks

- About 1–2 days of work: program writer in stage 1, the warp reconstruction, the closed-form seed, the fused IMDCT,
  and the gates (bit-exact on the synthetic configs and on the test songs, final range on every packet, NaN-poisoned
  buffers).
- Device memory for the program, per batch.
- Stage 1 gets slower. The estimate above includes that, but it is an estimate.
- The ordering details of folding, dual stereo and anti-collapse have to match libopus exactly. They are where a first
  version is most likely to be wrong, and the gates catch them.
