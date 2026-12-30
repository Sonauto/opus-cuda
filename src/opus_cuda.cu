/* opus-cuda: the shared library (see opus_cuda.h). BSD 3-Clause (LICENSE). */
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "opus_cuda.h"
#include "opg_pipeline.h"

struct opus_cuda_batch {
   Batch B;
   bool ragged = false;                              /* layout(): songs packed one after another; else rows */
   bool fast = false;                                /* opus_cuda_batch_mode: fast mode */
   void *staging = nullptr;                          /* opus_cuda_batch_pin: the inputs, packed, in page-locked memory */
   size_t staging_cap = 0;
   const uint8_t *inputs = nullptr;                  /* opus_cuda_batch_upload: their device copy, until a decode uses it */
   int inputs_device = -1;
   cudaEvent_t uploaded = nullptr;                   /* recorded after the upload; the host buffers live until it is done */
   int event_device = -1;
};

static thread_local std::string g_error;

static double now_s() {
   return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* fn(i) for every i in [0, n), on the host's threads; the first exception any call throws is rethrown here */
template <class F> static void host_parallel(size_t n, F fn) {
   const size_t threads = std::min<size_t>(n, std::max(1u, std::thread::hardware_concurrency()));
   std::atomic<size_t> next(0);
   std::exception_ptr error;
   std::mutex error_mutex;
   auto work = [&]() {
      for (size_t i; (i = next.fetch_add(1)) < n;) {
         try {
            fn(i);
         } catch (...) {
            std::lock_guard<std::mutex> g(error_mutex);
            if (!error) error = std::current_exception();
         }
      }
   };
   std::vector<std::thread> pool;
   for (size_t t = 1; t < threads; t++) pool.emplace_back(work);
   work();
   for (auto &th : pool) th.join();
   if (error) std::rethrow_exception(error);
}

/* opg_add_song for every file, the files spread over the host's threads, each into a batch of its own, then joined in
   order: the same batch as adding them one after another. */
static void demux(OpgBatch &b, const uint8_t *const *data, const uint64_t *size, int n) {
   std::vector<OpgBatch> part(n);
   host_parallel((size_t)n, [&](size_t i) {
      part[i].bytes.reserve(size[i]);
      opg_add_song(part[i], data[i], size[i], std::string(), 0);
   });
   std::vector<uint64_t> ob(n + 1, 0), of(n + 1, 0), op(n + 1, 0);
   for (int i = 0; i < n; i++) {
      ob[i + 1] = ob[i] + part[i].bytes.size();
      of[i + 1] = of[i] + part[i].frames.size();
      op[i + 1] = op[i] + part[i].packets.size();
   }
   if (ob[n] > 0xFFFFFFFFull) throw std::length_error("a batch holds at most 4 GB of Opus packets; use smaller batches");
   b.bytes.resize(ob[n]);       /* uninitialised (opg_uninit_alloc): the threads below write it, and fault it in, in parts */
   b.frames.resize(of[n]);
   b.packets.resize(op[n]);
   b.songs.resize(n);
   host_parallel((size_t)n, [&](size_t i) {
      OpgBatch &q = part[i];
      if (!q.bytes.empty()) memcpy(b.bytes.data() + ob[i], q.bytes.data(), q.bytes.size());
      for (size_t k = 0; k < q.frames.size(); k++) {
         opg_frame f = q.frames[k];
         f.off += (uint32_t)ob[i];
         f.song = (uint32_t)i;
         b.frames[of[i] + k] = f;
      }
      for (size_t k = 0; k < q.packets.size(); k++) {
         OpgPacket pk = q.packets[k];
         pk.off += (uint32_t)ob[i];
         pk.song = (uint32_t)i;
         pk.first_frame += (uint32_t)of[i];
         b.packets[op[i] + k] = pk;
      }
      OpgSong s = q.songs[0];
      s.first_packet += (uint32_t)op[i];
      s.first_frame += (uint32_t)of[i];
      b.songs[i] = s;
      decltype(q.bytes)().swap(q.bytes);
   });
   for (int i = 0; i < n; i++) {
      for (int k = 0; k < 256; k++) b.toc_hist[k] += part[i].toc_hist[k];
      for (int k = 0; k < 49; k++) b.frames_per_packet_hist[k] += part[i].frames_per_packet_hist[k];
   }
}

/* Page-locked staging buffers, kept for reuse: locking pages is slow (under WSL about 1 GB/s) and freeing them
   synchronises the device, so a stream of batches takes its buffers from here instead of locking new ones. Up to
   POOL_KEEP free buffers are kept: enough for a few batches demuxed and uploaded ahead of the one decoding. */
static std::mutex g_pool_mutex;
static std::vector<std::pair<void *, size_t>> g_pool;     /* free buffers */
static const size_t POOL_KEEP = 8, POOL_UNIT = (size_t)64 << 20;

static void *pool_take(size_t n, size_t *cap) {
   {
      std::lock_guard<std::mutex> g(g_pool_mutex);
      int best = -1;
      for (size_t k = 0; k < g_pool.size(); k++)
         if (g_pool[k].second >= n && (best < 0 || g_pool[k].second < g_pool[best].second)) best = (int)k;
      if (best >= 0) {
         void *p = g_pool[best].first;
         *cap = g_pool[best].second;
         g_pool.erase(g_pool.begin() + best);
         return p;
      }
   }
   *cap = (n + POOL_UNIT - 1) / POOL_UNIT * POOL_UNIT;
   void *p = nullptr;
   CU(cudaHostAlloc(&p, *cap, cudaHostAllocPortable));
   return p;
}

static void pool_give(void *p, size_t cap) {
   std::lock_guard<std::mutex> g(g_pool_mutex);
   if (g_pool.size() < POOL_KEEP) {
      g_pool.emplace_back(p, cap);
      return;
   }
   cudaFreeHost(p);
}

extern "C" {

const char *opus_cuda_last_error(void) { return g_error.c_str(); }

opus_cuda_batch *opus_cuda_batch_create(const uint8_t *const *data, const uint64_t *size, int n) {
   opus_cuda_batch *b = nullptr;
   try {
      b = new opus_cuda_batch;
      demux(b->B.b, data, size, n);
      for (const OpgSong &s : b->B.b.songs)
         if (s.unsupported)
            for (uint32_t k = 0; k < s.n_frames; k++) b->B.b.frames[s.first_frame + k].len = 0;
      layout_rows(b->B);
      return b;
   } catch (const std::exception &e) {
      g_error = e.what();
      delete b;
      return nullptr;
   }
}

int opus_cuda_batch_pin(opus_cuda_batch *b) {
   try {
      if (b->staging) return 0;
      const Batch &B = b->B;
      size_t of, os;
      Runner::input_offsets(B, &of, &os);
      b->staging = pool_take(Runner::input_bytes(B), &b->staging_cap);
      uint8_t *d = (uint8_t *)b->staging;
      const size_t nb = B.b.bytes.size(), piece = (size_t)8 << 20;
      host_parallel((nb + piece - 1) / piece, [&](size_t k) {
         const size_t at = k * piece;
         memcpy(d + at, B.b.bytes.data() + at, std::min(piece, nb - at));
      });
      memcpy(d + of, B.b.frames.data(), sizeof(opg_frame) * B.b.frames.size());
      memcpy(d + os, B.songs.data(), sizeof(opg_song_dev) * B.songs.size());
      return 0;
   } catch (const std::exception &e) {
      g_error = e.what();
      return -1;
   }
}

void opus_cuda_batch_free(opus_cuda_batch *b) {
   if (!b) return;
   if (b->uploaded) {
      cudaEventSynchronize(b->uploaded);       /* an upload still in flight reads the host buffers */
      cudaEventDestroy(b->uploaded);
   }
   if (b->staging) pool_give(b->staging, b->staging_cap);
   delete b;
}

int opus_cuda_batch_files(const opus_cuda_batch *b) { return (int)b->B.b.songs.size(); }
int opus_cuda_batch_status(const opus_cuda_batch *b, int i) { return b->B.b.songs[i].unsupported; }
int opus_cuda_batch_channels(const opus_cuda_batch *b, int i) { return b->B.b.songs[i].channels; }
int64_t opus_cuda_batch_length(const opus_cuda_batch *b, int i) {
   const OpgSong &s = b->B.b.songs[i];
   return s.unsupported ? 0 : s.out_samples;
}
int64_t opus_cuda_batch_frames(const opus_cuda_batch *b) { return (int64_t)b->B.b.frames.size(); }
int64_t opus_cuda_batch_row_samples(const opus_cuda_batch *b) { return (int64_t)b->B.row_samples; }
int64_t opus_cuda_batch_offset(const opus_cuda_batch *b) { return (int64_t)b->B.margin; }

int opus_cuda_batch_layout(opus_cuda_batch *b, int ragged) {
   if (b->uploaded || b->staging) {
      g_error = "opus_cuda_batch_layout: the batch has already been pinned or uploaded";
      return -1;
   }
   if (ragged) {
      layout(b->B);
      b->B.margin = 0;
      b->B.row_samples = 0;
   } else {
      layout_rows(b->B);
   }
   b->ragged = ragged != 0;
   return 0;
}

int opus_cuda_batch_mode(opus_cuda_batch *b, int fast) {
   b->fast = fast != 0;
   return 0;
}

int64_t opus_cuda_batch_output_offset(const opus_cuda_batch *b, int i, int ch) {
   const OpgSong &s = b->B.b.songs[i];
   if (s.unsupported) return -1;
   if (!b->ragged) return (int64_t)(b->B.margin + (2 * (size_t)i + (size_t)ch) * b->B.row_samples);
   const int c = ch < s.channels ? ch : 0;              /* a mono song's one lane serves as both channels */
   return (int64_t)b->B.songs[i].lane[c] + std::min<int64_t>(s.pre_skip, s.decoded_samples);
}
int64_t opus_cuda_batch_floats(const opus_cuda_batch *b) { return (int64_t)b->B.pcm_floats; }
int64_t opus_cuda_batch_input_bytes(const opus_cuda_batch *b) { return (int64_t)Runner::input_bytes(b->B); }
int64_t opus_cuda_batch_scratch_bytes(const opus_cuda_batch *b) { return (int64_t)Runner::scratch_bytes(b->B, true); }

int opus_cuda_batch_upload(opus_cuda_batch *b, int device, void *inputs, void *stream) {
   int previous = -1;
   try {
      CU(cudaGetDevice(&previous));
      CU(cudaSetDevice(device));
      const cudaStream_t st = (cudaStream_t)stream;
      const Batch &B = b->B;
      uint8_t *d = (uint8_t *)inputs;
      if (b->staging) {
         CU(cudaMemcpyAsync(d, b->staging, Runner::input_bytes(B), cudaMemcpyHostToDevice, st));
      } else {
         size_t of, os;
         Runner::input_offsets(B, &of, &os);
         CU(cudaMemcpyAsync(d, B.b.bytes.data(), B.b.bytes.size(), cudaMemcpyHostToDevice, st));
         CU(cudaMemcpyAsync(d + of, B.b.frames.data(), sizeof(opg_frame) * B.b.frames.size(), cudaMemcpyHostToDevice, st));
         CU(cudaMemcpyAsync(d + os, B.songs.data(), sizeof(opg_song_dev) * B.songs.size(), cudaMemcpyHostToDevice, st));
      }
      if (b->uploaded && b->event_device != device) {
         CU(cudaEventSynchronize(b->uploaded));
         CU(cudaEventDestroy(b->uploaded));
         b->uploaded = nullptr;
      }
      if (!b->uploaded) {
         CU(cudaEventCreateWithFlags(&b->uploaded, cudaEventDisableTiming));
         b->event_device = device;
      }
      CU(cudaEventRecord(b->uploaded, st));
      b->inputs = d;
      b->inputs_device = device;
      CU(cudaSetDevice(previous));
      return 0;
   } catch (const std::exception &e) {
      g_error = e.what();
      if (previous >= 0) cudaSetDevice(previous);
      return -1;
   }
}

int opus_cuda_batch_decode(opus_cuda_batch *b, int device, float *out, void *scratch, void *stream, double *stage_seconds) {
   int previous = -1;
   bool allocated = false;
   Runner R;
   try {
      if (!b->inputs || b->inputs_device != device)
         throw std::runtime_error("opus_cuda_batch_decode: upload the batch to this device first (opus_cuda_batch_upload)");
      CU(cudaGetDevice(&previous));
      CU(cudaSetDevice(device));
      R.gpu = true;
      R.stream = stream;
      R.external_pcm = out;
      R.external_scratch = (uint8_t *)scratch;
      R.external_inputs = b->inputs;
      R.fast = b->fast;
      const bool timed = stage_seconds != nullptr;
      double t = now_s();
      CU(cudaStreamWaitEvent((cudaStream_t)stream, b->uploaded, 0));
      if (timed) {
         CU(cudaEventSynchronize(b->uploaded));
         stage_seconds[0] = now_s() - t;
      }
      R.alloc(b->B);
      allocated = true;
      for (int k = 0; k < NSTAGES; k++) {
         t = now_s();
         R.stage(k, timed);
         if (timed) stage_seconds[1 + k] = now_s() - t;
      }
      t = now_s();
      if (!b->ragged) R.finish_rows(b->B);
      if (timed) {
         CU(cudaStreamSynchronize((cudaStream_t)stream));
         stage_seconds[1 + NSTAGES] = now_s() - t;
      }
      R.release();
      allocated = false;
      b->inputs = nullptr;       /* used: a later decode needs another upload */
      CU(cudaSetDevice(previous));
      return 0;
   } catch (const std::exception &e) {
      g_error = e.what();
      try {
         if (allocated) R.release();
      } catch (const std::exception &) {
      }
      if (previous >= 0) cudaSetDevice(previous);
      return -1;
   }
}

}
