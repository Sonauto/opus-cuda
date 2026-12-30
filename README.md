# opus-cuda

## 187,000× real time on one RTX 4090
### bit-exact with libopus · 14× libopus on 32 CPU threads (13,000×)

<sub>1,024 songs (64 hours of audio) decoded end to end through the torch binding in 1.2 s, default (exact) mode.
Fast mode, within 5 × 10⁻⁷ of libopus: 209,000×. libopus 1.6.1 on a 16-core / 32-thread Ryzen 9 9950X3D, one song
per thread: 13,000×.</sub>

> **Note:** everything in this repository was written by AI coding agents (Claude), including this README; a
> person directed the work but did not write the code. The README is dense and written for completeness, not for
> easy reading: rather than reading it front to back, consider giving the repository to an AI agent and asking it your
> questions.

Batch decoding of Opus (CELT) audio on NVIDIA GPUs.

A CPU decodes one Opus stream at a time, packet after packet. This decoder takes a whole batch of Ogg Opus files and
decodes every packet of every file at once, in stages, on a CUDA GPU. Its output is the output of libopus 1.6.1: the
parse is bit-exact (every packet's final range matches), and the samples are bit-identical to an x86-64 libopus build
or differ from it only in floating-point rounding, depending on the build options below.

Status: research prototype. It decodes what music encoders produce (CELT-only streams) and refuses the rest.

## How it works

A libopus decoder carries state from one frame to the next, which is why decoding is normally sequential. Reading the
libopus source shows that none of that state is needed to *parse* a frame; it only enters the reconstruction:

| State libopus carries | Used for | Here |
|---|---|---|
| band energies of the previous frame | energy prediction | a recurrence over frames, one band at a time |
| final range of the previous frame | seed of the noise fill | read from the parse of the previous frame |
| energies of the previous two frames | anti-collapse | the same recurrence |
| last 60 raw IMDCT samples | overlap-add | read from the neighbouring frame |
| its own past output, up to 1,024 samples back | pitch post-filter (a recursive comb) | filtered in order inside each run of post-filtered frames; runs are independent |
| one sample of memory | de-emphasis | two passes: filter memory per frame, then the filter |

So the decode is split into stages, and inside a stage every unit of work is independent:

| # | Stage | Unit of work |
|---|---|---|
| 1 | parse: range decoder, bit allocation, PVQ indices → final range, flags, post-filter parameters, energy symbols, decode program | frame |
| 2 | band-energy recurrence; each song's frame records are copied into shared memory a few chunks ahead of it | stream (a lane per band) |
| 3 | reconstruct the bands from the decode program → MDCT coefficients, one warp per frame, in shared memory; then, in the same warp, each channel's inverse MDCT and the window mix with the previous block (a warp takes 16 consecutive frames in turn) | (16 frames) |
| 4 | the same inverse MDCT and window mix as a kernel of its own, for a run of 16 frames with a frame whose decode program did not fit (or with the re-parse forms of stage 3) | (16 frames, channel) |
| 5 | the window mix at the head of each such run of 16 frames | (16 frames, channel) |
| 6 | pitch post-filter, a wavefront of up to 32 samples per step, the run's recent samples in shared memory | run of frames |
| 7, 8 | de-emphasis: 8 filters 4 consecutive frames in turn and computes each next frame's filter memory on the way; 7 computes the memories 8 cannot (before a run of 4, after a frame shorter than 256 samples) | (4 frames, channel) |

The noise seed of frame *t* is the range decoder's state at the end of frame *t − 1*, which is known only once that frame
has been parsed in full, so the parse cannot reconstruct the bands itself. Instead it writes each frame's decode
program: every decision of the band decode already taken (the partition tree, each partition's pulses as its PVQ index,
which partitions are left empty, filled with noise or folded from a lower band, the collapse masks), and for every noise
value the position in the frame's sequence of draws at which it is drawn. Stage 3 runs no range decoder. One warp
decodes a frame with the frame's bands in shared memory: first every partition with pulses, a lane each (the pulse
decode and the spreading rotation are sequential inside a partition, and partitions are independent), then the bands in
order (folding reads lower bands), each step spread over the lanes element by element, and the coefficients leave in
one coalesced write. The noise generator is a linear congruential generator, so its value *n* draws after the seed is
an affine function of the seed, read from a table; nothing waits on the previous draw.

The program is written where the frame's coefficients will go (its own samples in the sample buffer, unused until stage
3 fills them), so it takes no memory of its own. A frame whose program does not fit there (a mono 2.5 ms frame) is
parsed again in stage 3, the original way (`opg_bench --bands-reparse` decodes every frame that way).

The same stage functions compile for the host and run on CPU threads (`--cpu`), which is how the tests run without a GPU.
The warp steps of stage 3 run lane by lane there.

## What it decodes

- Ogg Opus, mono or stereo (channel mapping family 0), CELT-only packets of 2.5, 5, 10 or 20 ms, any bandwidth,
  one or several frames per packet.
- Not decoded: SILK and hybrid packets, frames of 0 or 1 bytes (DTX, which libopus conceals), more than two channels.
  A stream that contains any of these is reported as unsupported with the reason; it is never decoded partially or
  silently skipped.
- Lost packets cannot be concealed: the input is files, not a network stream.

## Exactness

- Every decision that steers the parse is integer arithmetic taken from libopus, so the parse is bit-exact. The harness
  checks each packet's final range against `OPUS_GET_FINAL_RANGE`.
- The float code performs libopus's operations in libopus's order, including the two places where an x86-64 libopus
  build uses SSE (the inner product's four partial sums, and the comb filter's grouping). Built with contraction off
  (`--fmad=false` for nvcc, `-ffp-contract=off` for the host), the GPU output is bit-identical to an x86-64 libopus
  build up to the de-emphasis filter.
- The de-emphasis filter is run per frame from a filter memory computed from the 256 samples before the frame (reaching
  into earlier frames when frames are shorter). The filter forgets its past by a factor of 0.85 per sample, so this
  equals the sequential filter except in digital silence, where the two can settle a few units in the last place apart
  (differences around 1e-40). `--serial-deemph` runs the sequential filter instead, for a bit-exact comparison.
- Before a stream's first sample, libopus's history is zeros: the post-filter of the first frames reads up to 1,026
  samples back, and the first window mix reads 60 samples no inverse MDCT writes. The decoder reads those as zeros
  instead of touching memory outside the stream's lane, so its output does not depend on what the sample buffer held
  (`opg_bench --poison` fills the buffer with NaN before decoding to check this).
- With contraction on, or against a libopus built for another architecture, the difference is rounding only
  (SNR above 130 dB).
- nvcc (CUDA 12.2 and 12.6, `-O3`) has built parse kernels whose last pass over the energies, after the band decode,
  worked from a stale bit count of the range decoder (wrong fine energies while every final range still matched),
  depending only on how the band decode was inlined; the CPU builds, also under UBSan and ASan, were exact. The decoder's
  state is passed through `volatile` copies at that point in device code (`opg_ec_settle`), which made all three
  triggers seen exact. The tests compare exactly, which is what catches such a build, and after a large change the PTX
  should show no `.func` entries (device code is kept free of out-of-line calls and of double-precision math).
- The band rotation's cosine and sine are taken in double precision by libopus. They depend on three small integers, so
  the host fills a table with its own `cos()` and the device reads the table.
- Stage 3 changes only the order in which independent elements are computed; every coefficient gets libopus's
  operations on the same values in the same order (inner products keep the x86 build's four partial sums). Its output
  is bit-identical to parsing every frame again (`--bands-reparse`).

## Fast mode

`opg_bench --fast`, `opus_cuda_batch_mode(b, 1)` or `Batch.decode(fast=True)` select output that equals libopus's up to
float rounding instead of bit for bit. Some recurrences that the default evaluates one sample after another are
evaluated in parallel, and that rounds differently. So far there are two:
- The de-emphasis of the frames the post-filter touches. They are de-emphasised inside the post-filter's walk, 32
  samples a step: each sample's map m → 0.85 (x + 10⁻³⁰ + m) is composed across the warp by a scan, so every lane has
  its sample's filter memory. Stages 7 and 8 then skip those frames.
- The band-energy recurrence (stage 2). It runs in segments of 1,024 frames at once, each started 256 frames early from
  the song's initial state. The prediction scales the previous energy by at most 0.9 per frame, so by a segment's first
  frame the start's influence is below 10⁻¹¹. The stage then no longer waits on the batch's longest song.

On 128 test songs (one batch, RTX 4090) the stages take 119.8 ms against 135.7 in the default mode. Against
libopus every song's SNR is at least 137.9 dB and every sample is within 4.8 × 10⁻⁷ of full scale. Fast mode needs the
default forms of stages 6 to 8 and the GPU; with any other form it refuses to run.

## Where the time goes

128 songs from an internal test set (7.6 hours, 1,364,889 frames of 20 ms, stereo, fullband) in one batch on an
RTX 4090, default mode, best of 3 passes (`opg_bench TAR --songs 128 --passes 3 --pcm-gb 14`):

| stage | ms |
|---|---:|
| 1 parse and decode programs | 21.7 |
| 2 band-energy recurrence | 4.9 |
| 3 bands, inverse MDCT and window mix | 64.3 |
| 4, 5 inverse MDCT of the runs stage 3 left, window mix at run heads | 0.4 |
| 6 post-filter | 14.5 |
| 7, 8 de-emphasis | 29.6 |
| all | 135.7 (943 songs/s) |

- Stages 6 and 8 read and write the samples at close to the memory bandwidth (stage 8 moves about 21 GB here), so they
  only get faster by touching the samples fewer times.
- Stages 1 and 3 are bound by latency, not by issue: each thread (stage 1) or warp (stage 3) runs a long chain of
  dependent steps, and stage 3 slows down by 13% with 16 warps per SM instead of 20 (registers allow no more).
- Stage 2 takes as long as the batch's longest song, which it walks frame by frame (fast mode cuts it into segments).
  With `opg_bench`'s default `--pcm-gb 10` these songs take two batches, and stage 2 then waits on each batch's longest.

## Build and test

Requirements: a C++17 compiler; libopus 1.6.1 as the reference decoder (the harness links it); for the GPU build the
CUDA toolkit (nvcc); for the tests `ffmpeg` with the libopus encoder and `python3`.

```
tools/build_libopus.sh                         # downloads and verifies opus-1.6.1.tar.gz, builds third_party/libopus
make test OPUS_PREFIX=third_party/libopus      # CPU build, checked against libopus on synthetic files
make test-cuda OPUS_PREFIX=third_party/libopus CUDA_ARCH=-arch=sm_89
```

A system libopus 1.6.1 found by `pkg-config opus` works too (omit `OPUS_PREFIX`). The tests encode synthetic audio at
test time; no audio is stored in the repository. Every test decode starts from a NaN-filled sample buffer (`--poison`).
On x86-64, `OPG_TEST_EXACT=1 tests/run_tests.sh build/opg_bench --serial-deemph` also requires zero differing samples.

The harness decodes Ogg Opus files, or the Ogg members of a tar, and prints JSON lines: a survey of the packets, the
time of each stage, and the comparison with libopus.

```
build/opg_bench files.tar --songs 128          # GPU
build/opg_bench_cpu a.opus b.opus --cpu        # CPU threads
```

## Use from PyTorch

`make lib` builds `build/libopuscuda.so` (C interface in `src/opus_cuda.h`); `python/opus_cuda.py` loads it with ctypes.

```python
import opus_cuda

out = opus_cuda.decode([open(p, "rb").read() for p in paths])
out.audio      # float32 [files, 2, samples] on the GPU, 48 kHz, zero past each file's length
out.lengths    # samples per channel of each file
out.status     # 0, or why a file was not decoded (with strict=False; by default such a file raises)
```

The audio tensor is a view of one torch allocation that the decoder fills in place, so nothing is copied between the
decoder and torch; the decoder's inputs and scratch are torch allocations too: torch's allocator owns all the device
memory. A batch that would not fit in the free device memory raises `MemoryError` instead of spilling into system memory.
A mono file fills both channels. Lengths are those of a decode through FFmpeg or PyAV: the stream's pre-skip is removed
and the end is trimmed to the final granule position, the way FFmpeg's Ogg demuxer computes it.
Rows are padded to the longest file of the batch, so batch files of similar length together.
`opus_cuda.Batch(files, ragged=True)` packs the files' channels one after another instead (device memory is the sum of
their lengths): `decode()` then returns the flat buffer as `audio` and each channel's first output sample in `offsets`
([files, 2]; a mono file's two offsets are equal, -1 for a file not decoded). Only each channel's `lengths[i]` samples
from its offset are output; the buffer outside them is not zeroed.

A stream of batches keeps the device busy when each batch's host work runs beside the previous batch's decode:

```python
def produce(groups, q):                      # on a thread: demux, pack, upload
    for files in groups:
        b = opus_cuda.Batch(files, pin=True, ragged=True)
        b.upload()                           # on opus_cuda.copy_stream(), not waited for
        q.put(b)
    q.put(None)

# main thread: decode on one compute stream, each output consumed and let go before the next decode
while (b := q.get()) is not None:
    out = b.decode()                         # enqueued on torch's current stream after b's upload; returns at once
    consume(out)
    del out
    b.close()
```

`Batch(files)` demuxes on the CPU's threads and releases the GIL; `pin=True` packs the inputs into page-locked memory
from a pool the library keeps; `upload()` copies them on a copy stream of their own; `decode()` makes torch's current
stream wait for that copy, enqueues the stages and returns without waiting (with no `upload()` it copies on the current
stream first). On an RTX 4090 the host side of a 128-song batch takes about 65 ms (demux 45, packing 13, the rest the
calls), against about 140 ms of decode, so a stream runs at the decode's pace: 1,024 test songs in batches of 128
decode at 830 songs/s end to end (fast mode: 927), within 6% of the kernels' own time, the rest being the first batch's
demux and upload. A second compute stream does not help any more (two 64-song batches at once: 759 songs/s against 814
on one stream): the stages of one batch already fill the device, and the upload no longer needs hiding.

Free each batch's output as soon as it is consumed. On drivers that let device memory spill into system memory (WDDM,
as under WSL), cap torch's allocator, e.g. `torch.cuda.set_per_process_memory_fraction(0.9)`: when a batch needs a
larger block than the cached ones, the allocator then frees its cache and retries instead of growing past the device,
which those drivers would allow, at tens of times the cost per access. Device buffers are allocated in coarse units (at
most a sixteenth over) so that batches of similar size reuse the same blocks.

`tests/test_torch.py` compares the binding with PyAV's libopus decode, file by file: equal lengths, and equal samples
up to the de-emphasis note above.

## Layout

| Path | Contents |
|---|---|
| `src/opg_celt.h` | range decoder, bit allocation, PVQ and band decode: one stateless `opg_decode_frame()` |
| `src/opg_stages.h` | the stages: energy recurrence, IMDCT, window mix, post-filter, de-emphasis |
| `src/opg_pipeline.h` | the stages as CUDA kernels, and a runner for GPU or CPU threads |
| `src/opus_cuda.h`, `src/opus_cuda.cu` | the shared library: demux a batch, decode it into caller-provided device memory |
| `python/opus_cuda.py` | torch binding |
| `src/opg_host.h` | tar and Ogg demux, Opus packet framing |
| `src/opg_tables.h` | libopus's constant tables, generated by `tools/gen_tables.py` |
| `bench/opg_bench.cu` | benchmark and check harness |
| `tests/` | synthetic test encodes and the test runner |

## Provenance and licence

The decoder is a port of the decoder paths of libopus 1.6.1 (`opus-1.6.1.tar.gz`, sha256
`6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1`). The derived files name the libopus files they
derive from and keep their copyright notices; libopus's licence is in `COPYING.libopus`.

This project is released under the BSD 3-Clause licence (`LICENSE`). The files derived from libopus also remain
under libopus's BSD licence and copyright notices (`COPYING.libopus`).
