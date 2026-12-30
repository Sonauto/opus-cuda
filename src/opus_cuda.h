/* opus-cuda: C interface of the shared library.

   A batch is a set of Ogg Opus files held in host memory. Creating it demuxes the files and says, per file, whether it
   can be decoded and how long its output is; uploading it copies its inputs to the device; decoding it fills a
   caller-provided array of device memory. The upload can go on a stream of its own, so that a stream of batches copies
   the next batch while the device decodes the current one.

   The output is 48 kHz float32 in a [files][2][row_samples] array: file i's left and right channels are rows 2i and
   2i + 1, a mono file fills both, and a row is zero past its file's length. Lengths are those of a decode through
   FFmpeg (pre-skip removed at the start, the end trimmed to the final granule position). */
#ifndef OPUS_CUDA_H
#define OPUS_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct opus_cuda_batch opus_cuda_batch;

/* Why a file is not decoded (opus_cuda_batch_status); 0 means it is. */
#define OPUS_CUDA_NOT_OGG_OPUS 1
#define OPUS_CUDA_CHANNELS 2        /* more than 2 channels, or a channel mapping family other than 0 */
#define OPUS_CUDA_NOT_CELT 4        /* a SILK or hybrid packet */
#define OPUS_CUDA_DTX 8             /* a frame of 0 or 1 bytes */
#define OPUS_CUDA_BAD_PACKET 16
#define OPUS_CUDA_OGG 32            /* damaged or multiplexed Ogg stream */
#define OPUS_CUDA_EMPTY 64
#define OPUS_CUDA_STEREO_IN_MONO 128

/* Demux n files, on the host's threads. data[i] points to size[i] bytes, which only need to stay valid during this call.
   Returns 0 on failure (opus_cuda_last_error). */
opus_cuda_batch *opus_cuda_batch_create(const uint8_t *const *data, const uint64_t *size, int n);
/* After the layout: pack the batch's inputs into one page-locked buffer (from a pool the library keeps for reuse), so
   that opus_cuda_batch_upload is one fully asynchronous copy. Optional; without it the upload copies from pageable
   memory, which blocks the calling thread for the copy. Returns 0, or -1 on failure (opus_cuda_last_error). */
int opus_cuda_batch_pin(opus_cuda_batch *b);
/* Before the pin and the upload: ragged != 0 packs the songs' channel lanes one after another (opus_cuda_batch_floats()
   is then the sum of the songs' lengths, not songs x 2 x the longest), else rows (the default). Returns 0, or -1. */
int opus_cuda_batch_layout(opus_cuda_batch *b, int ragged);
/* Before the decode: fast != 0 selects fast mode, whose output equals libopus's up to float rounding (some recurrences are
   evaluated in parallel; on test material every file's SNR against libopus is above 130 dB) instead of bit for bit, the
   default. Returns 0, or -1. */
int opus_cuda_batch_mode(opus_cuda_batch *b, int fast);
/* The output buffer offset (floats) of file i's first output sample in channel ch (0 or 1; a mono file's channel 1 is its
   channel 0 in the ragged layout, a copy of it in rows), -1 for a file that is not decoded. Valid after the layout. */
int64_t opus_cuda_batch_output_offset(const opus_cuda_batch *b, int i, int ch);
/* Waits for the batch's upload, if one is in flight, then frees it. */
void opus_cuda_batch_free(opus_cuda_batch *b);

int opus_cuda_batch_files(const opus_cuda_batch *b);
int opus_cuda_batch_status(const opus_cuda_batch *b, int i);
int opus_cuda_batch_channels(const opus_cuda_batch *b, int i);     /* channels in the stream header */
int64_t opus_cuda_batch_length(const opus_cuda_batch *b, int i);   /* output samples per channel; 0 if not decoded */
int64_t opus_cuda_batch_frames(const opus_cuda_batch *b);          /* Opus frames in the batch */

/* The output array: opus_cuda_batch_floats() floats of device memory, of which the [2 * files][row_samples] array starts
   opus_cuda_batch_offset() floats in. The floats before and after it are scratch. */
int64_t opus_cuda_batch_row_samples(const opus_cuda_batch *b);
int64_t opus_cuda_batch_offset(const opus_cuda_batch *b);
int64_t opus_cuda_batch_floats(const opus_cuda_batch *b);

/* Device memory for the batch's inputs (the packets, the frame table, the song table) and for the decode's work buffers
   (the per-frame state of the stages), besides the output. */
int64_t opus_cuda_batch_input_bytes(const opus_cuda_batch *b);
int64_t opus_cuda_batch_scratch_bytes(const opus_cuda_batch *b);

/* Enqueue the copy of the batch's inputs to `inputs` (device memory of opus_cuda_batch_input_bytes() bytes on CUDA device
   `device`) on `stream` (a cudaStream_t), and return. The next opus_cuda_batch_decode makes its own stream wait for this
   copy; `inputs` must stay allocated until that decode's work has run. Returns 0, or -1 on failure. */
int opus_cuda_batch_upload(opus_cuda_batch *b, int device, void *inputs, void *stream);

/* Decode the uploaded batch on CUDA device `device` into `out` (device memory, opus_cuda_batch_floats() floats), every
   kernel on `stream` (a cudaStream_t; 0 for the legacy default stream), after the upload. The call only enqueues the
   work and returns: `out` is ready when the stream reaches this point, and `scratch` (device memory of
   opus_cuda_batch_scratch_bytes() bytes, or 0 for the library to allocate its own with cudaMalloc) may be reused by
   later work on the same stream. A decode uses up the upload: decoding the batch again needs another. Errors in the
   kernels surface at the caller's next synchronisation. stage_seconds is 0 or points to 10 doubles: the wait for the
   upload, the eight stages, and the final clearing of the rows; with it the stream is synchronised after every stage.
   Returns 0, or -1 on failure (opus_cuda_last_error). */
int opus_cuda_batch_decode(opus_cuda_batch *b, int device, float *out, void *scratch, void *stream, double *stage_seconds);

const char *opus_cuda_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
