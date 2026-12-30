/* opus-cuda: the stages of opg_stages.h as CUDA kernels, and a runner that executes them on the GPU or on CPU threads.
   Include from a .cu file (nvcc) for the GPU path; any C++17 compiler gives the CPU path alone.
   BSD 3-Clause (LICENSE); the code it runs from opg_stages.h is derived from libopus (COPYING.libopus). */
#ifndef OPG_PIPELINE_H
#define OPG_PIPELINE_H

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <map>
#include <mutex>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "opg_stages.h"
#include "opg_host.h"

#ifdef __CUDACC__
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#define OPG_HAVE_CUDA 1
#else
#define OPG_HAVE_CUDA 0
#endif

template <class F> static void parallel_for(size_t n, int threads, F fn) {
   std::atomic<size_t> next(0);
   std::vector<std::thread> pool;
   for (int t = 0; t < threads; t++)
      pool.emplace_back([&, t]() {
         for (;;) {
            size_t i = next.fetch_add(1);
            if (i >= n) return;
            fn(i, t);
         }
      });
   for (auto &th : pool) th.join();
}

/* parallel_for over [0, n) in chunks, for cheap bodies */
template <class F> static void parallel_range(size_t n, int threads, size_t chunk, F fn) {
   size_t nchunks = (n + chunk - 1) / chunk;
   parallel_for(nchunks, threads, [&](size_t ci, int) {
      size_t lo = ci * chunk, hi = std::min(n, lo + chunk);
      for (size_t i = lo; i < hi; i++) fn(i);
   });
}

#define NSTAGES 8
static const char *STAGE_NAME[NSTAGES] = {"parse", "energy", "bands", "imdct", "tdac", "comb", "deemph_state", "deemph"};

/* ---------------------------------------------------------------------------------------------------------------------- */
#if OPG_HAVE_CUDA

/* A failed CUDA call throws; the harness reports it and the library turns it into an error code. */
#define CU(x)                                                                                                                 \
   do {                                                                                                                       \
      cudaError_t e_ = (x);                                                                                                   \
      if (e_ != cudaSuccess)                                                                                                  \
         throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " (" + #x + ")");                   \
   } while (0)

#define KIDX (blockIdx.x * blockDim.x + threadIdx.x)

/* The parse runs OPG_PARSE_BLOCK threads per block, compiled for 4 such blocks per SM: 128 registers, 16 warps per SM.
   Uncapped, ptxas gives it 154 registers (12 warps per SM), which is slower than the few values it spills at 128. */
#define OPG_PARSE_BLOCK 128
__global__ void __launch_bounds__(OPG_PARSE_BLOCK, 4) k_parse(opg_ctx c) {
   int i = KIDX;
   if (i < c.n_frames) opg_stage_parse(&c, i);
}
/* 2 (opg_stage_energy): a warp per song, a lane per band. The recurrence waits on nothing but its own chain once a chunk's
   inputs are in shared memory, so the warp copies each chunk's frame records (energy records, the frames' LM and
   configuration, meta words) there with asynchronous copies OPG_ENER_STAGES - 1 chunks ahead of the one it runs, in
   chunks of OPG_ENER_PIPE_AHEAD frames (twice the other forms' chunk: a little less loop overhead per frame). */
#define OPG_ENER_STAGES 3
#define OPG_ENER_PIPE_AHEAD 16
static_assert(sizeof(opg_frame) == 16 && offsetof(opg_frame, LM) == 6 && offsetof(opg_frame, cfg) == 7,
              "k_energy copies bytes 4-7 of each frame");
static_assert(sizeof(opg_erec) % 16 == 0, "k_energy copies the energy records in 16-byte pieces");
__global__ void __launch_bounds__(32) k_energy(opg_ctx c) {
   __shared__ opg_erec er[OPG_ENER_STAGES][OPG_ENER_PIPE_AHEAD];
   __shared__ uint32_t fw[OPG_ENER_STAGES][OPG_ENER_PIPE_AHEAD], meta[OPG_ENER_STAGES][OPG_ENER_PIPE_AHEAD];
   const int lane = threadIdx.x;
   const opg_song_dev *s = &c.songs[blockIdx.x];
   if (s->channels == 0) return;
   const uint32_t nf = s->n_frames, chunks = (nf + OPG_ENER_PIPE_AHEAD - 1) / OPG_ENER_PIPE_AHEAD;
   auto issue = [&](uint32_t j) {        /* chunk j's copies, then a commit (an empty group past the last chunk) */
      if (j < chunks) {
         const int st = (int)(j % OPG_ENER_STAGES);
         const uint32_t k0 = j * OPG_ENER_PIPE_AHEAD, n = OPG_IMIN(OPG_ENER_PIPE_AHEAD, nf - k0), f0 = s->first_frame + k0;
         const char *src = (const char *)&c.erec[f0];
         char *dst = (char *)er[st];
         for (uint32_t p = lane; p < n * (sizeof(opg_erec) / 16); p += 32) __pipeline_memcpy_async(dst + 16 * p, src + 16 * p, 16);
         if ((uint32_t)lane < n) {
            /* bytes 4-7 of the frame: len, LM, cfg */
            __pipeline_memcpy_async(&fw[st][lane], (const char *)&c.frames[f0 + lane] + 4, 4);
            __pipeline_memcpy_async(&meta[st][lane], &c.meta[f0 + lane], 4);
         }
      }
      __pipeline_commit();
   };
   float E[2] = {0, 0}, L1[2] = {-28.f, -28.f}, L2[2] = {-28.f, -28.f};
   for (uint32_t j = 0; j + 1 < OPG_ENER_STAGES; j++) issue(j);
   for (uint32_t j = 0; j < chunks; j++) {
      issue(j + OPG_ENER_STAGES - 1);
      __pipeline_wait_prior(OPG_ENER_STAGES - 1);
      __syncwarp();
      if (lane < OPG_NBANDS) {
         const int st = (int)(j % OPG_ENER_STAGES);
         const uint32_t k0 = j * OPG_ENER_PIPE_AHEAD;
         opg_ener_in in[OPG_ENER_PIPE_AHEAD];
         OPG_UNROLL
         for (int u = 0; u < OPG_ENER_PIPE_AHEAD; u++)
            if (k0 + u < nf) {
               opg_frame f;
               f.LM = (uint8_t)(fw[st][u] >> 16);
               f.cfg = (uint8_t)(fw[st][u] >> 24);
               in[u].lm = f.LM;
               in[u].nc = opg_frame_channels(&f);
               in[u].nb = opg_frame_end_band(&f);
               in[u].fl = OPG_META_FLAGS(meta[st][u]);
               OPG_UNROLL
               for (int ch = 0; ch < 2; ch++) {
                  const opg_erec4 r = er[st][u].v[lane][ch];
                  in[u].q[ch] = r.q;
                  in[u].pv[ch] = r.prev;
                  in[u].fine[ch] = r.fine;
                  in[u].fin[ch] = r.fin;
               }
            }
         opg_ener_run<false, OPG_ENER_PIPE_AHEAD>(&c, s, lane, k0, 0, 0, in, E, L1, L2);
      }
      __syncwarp();
   }
}
/* fast mode: a thread per (song, segment, band), bands of a segment on neighbouring threads */
__global__ void k_energy_seg(opg_ctx c, int segs) {
   const long i = KIDX;
   if (i >= (long)c.n_songs * segs * OPG_NBANDS) return;
   const int band = (int)(i % OPG_NBANDS), seg = (int)((i / OPG_NBANDS) % segs), song = (int)(i / ((long)OPG_NBANDS * segs));
   opg_stage_energy_seg(&c, song, band, (uint32_t)seg);
}
__global__ void k_bands(opg_ctx c) {
   int i = KIDX;
   if (i < c.n_frames) opg_stage_bands(&c, i);
}

/* Runs of consecutive frames that one block takes in turn in stage 3 (with the inverse MDCT) and stage 4 */
#define OPG_IMDCT_RUN 16

/* One channel of frame i through the inverse MDCT and the window mix, by one warp, in buf (OPG_MAXN floats): k_imdct_coop's
   steps on the frame's coefficients in the sample buffer. cont: the 60 samples before the frame are the previous frame's
   last ones, written raw by this warp, and the window mix of the frame's head with them is done here (with zeros at a
   song's first frame; otherwise it is left to k_tdac_run_starts). All N samples go out, the last 60 raw for the next
   frame's mix.
   KLM >= 0: compiled for frames of LM KLM, transient (KT 1) or not (KT 0), the caller having checked; then the transform's
   sizes and the FFT's stages are constants, so the index arithmetic folds and the butterflies' points are known apart.
   KLM < 0: any frame. */
template <int KLM, int KT>
__device__ void warp_imdct(const opg_ctx &c, int i, const opg_frame &f, const opg_song_dev *s, int ch, float *buf, bool cont,
                           int t) {
   const float *window = OPG_WINDOW120;
   float *x = c.pcm + s->lane[ch] + f.pos;    /* the frame's first sample; its coefficients start 60 later */
   const int LM = KLM >= 0 ? KLM : f.LM, N = 120 << LM;
   int B, NB, shift;
   if (KLM >= 0 ? KT != 0 : (OPG_META_FLAGS(c.meta[i]) & OPG_F_TRANSIENT) != 0) {
      B = 1 << LM;
      NB = 120;
      shift = 3;
   } else {
      B = 1;
      NB = N;
      shift = 3 - LM;
   }
   const int N4 = NB >> 1, L = opg_fft_stages(shift), half = (N4 + 1) >> 1;
   for (int w = t; w < B * N4; w += 32) {
      const int b = w / N4, q = w - b * N4;
      opg_imdct_pre_item(x + 60 + b, B, buf + NB * b, shift, q);
   }
   __syncwarp();
   auto fft_stage = [&](int k) {
      const opg_fft_stage st = opg_fft_stage_of(shift, k);
      for (int w = t; w < B * st.items; w += 32) {
         const int b = w / st.items, q = w - b * st.items;
         opg_fft_item((opg_cpx *)(buf + NB * b), &st, q);
      }
      __syncwarp();
   };
   if constexpr (KLM >= 0) {
#pragma unroll
      for (int k = 0; k < 5; k++)
         if (k < L) fft_stage(k);
   } else {
      for (int k = 0; k < L; k++) fft_stage(k);
   }
   for (int w = t; w < B * half; w += 32) {
      const int b = w / half, q = w - b * half;
      opg_imdct_post_item(buf + NB * b, shift, q);
   }
   __syncwarp();
   for (int p = t; p < (B - 1) * 60; p += 32) {   /* the heads of the short blocks after the first */
      const int b = 1 + p / 60, k = p - (b - 1) * 60;
      float *o = buf + NB * b - 60;
      const float x1 = o[119 - k], x2 = o[k];
      o[k] = x2 * window[119 - k] - x1 * window[k];
      o[119 - k] = x2 * window[k] + x1 * window[119 - k];
   }
   if (cont || (uint32_t)i == s->first_frame)
      for (int k = t; k < 60; k += 32) {
         const float x1 = buf[59 - k], x2 = cont ? x[k] : 0.f;
         x[k] = x2 * window[119 - k] - x1 * window[k];
         buf[59 - k] = x2 * window[k] + x1 * window[119 - k];
      }
   __syncwarp();
   for (int j = t; j < N; j += 32) x[60 + j] = buf[j];
   __syncwarp();                                   /* before buf is reused */
}

/* Stage 3 from the decode programs: one warp per frame. As many blocks as fit on the device at once, each walking runs of
   OPG_IMDCT_RUN consecutive frames with the grid's stride, and each with its own slot of norm_slots (OPG_NORM_FLOATS) for
   the folding buffer and a band's scratch. With imdct, each frame then goes through stage 4 in the same warp: channel by
   channel in the band workspace (X and Y together hold a 20 ms channel), from the coefficients just written, which the
   L2 cache still holds and the samples then replace, so they make no round trip through device memory. A run with a
   frame whose program overflowed is left to k_imdct_coop. 20 ms frames take transforms compiled for their shape. The
   kernel is compiled for 20 blocks per SM (96 registers, a few spilled): uncapped, ptxas gives it 118 and 16 warps per SM,
   which is slower. */
static_assert(offsetof(opg_bws, Y) == offsetof(opg_bws, X) + sizeof(float) * OPG_MAXCOEF && 2 * OPG_MAXCOEF >= OPG_MAXN,
              "warp_imdct takes X and Y as one buffer");

__global__ void __launch_bounds__(32, 20) k_bands_prog(opg_ctx c, float *norm_slots, int imdct) {
   __shared__ opg_bws w;
   float *norm = norm_slots + (size_t)blockIdx.x * OPG_NORM_FLOATS;
   const int t = threadIdx.x & 31;
   const long runs = (c.n_frames + OPG_IMDCT_RUN - 1) / OPG_IMDCT_RUN;
   for (long run = blockIdx.x; run < runs; run += gridDim.x) {
      const long i0 = run * OPG_IMDCT_RUN, i1 = OPG_IMIN(i0 + OPG_IMDCT_RUN, (long)c.n_frames);
      bool fused = imdct != 0;
      for (long i = i0; i < i1 && fused; i++) fused = !opg_prog_overflow(&c, (int)i);
      for (long i = i0; i < i1; i++) {
         opg_stage_bands_prog(&c, (int)i, &w, norm);
         if (!fused) continue;
         const opg_frame f = c.frames[i];
         if (f.len < 2) continue;
         const opg_song_dev *s = &c.songs[f.song];
         const bool cont = i > i0 && (uint32_t)i != s->first_frame;
         const bool tr = (OPG_META_FLAGS(c.meta[i]) & OPG_F_TRANSIENT) != 0;
         for (int ch = 0; ch < s->channels; ch++) {
            if (f.LM == 3 && !tr)
               warp_imdct<3, 0>(c, (int)i, f, s, ch, w.X, cont, t);
            else if (f.LM == 3)
               warp_imdct<3, 1>(c, (int)i, f, s, ch, w.X, cont, t);
            else
               warp_imdct<-1, 0>(c, (int)i, f, s, ch, w.X, cont, t);
         }
      }
   }
}

/* The frames whose program did not fit their slot, decoded from their bytes. */
__global__ void k_bands_overflow(opg_ctx c) {
   for (long i = KIDX; i < c.n_frames; i += (long)gridDim.x * blockDim.x)
      if (opg_prog_overflow(&c, (int)i)) opg_stage_bands(&c, (int)i);
}

/* Stage 3 with the band workspace in shared memory. A block is OPG_BANDS_LANES threads, and the three workspace arrays are
   interleaved so that each thread's elements sit in its own shared-memory bank: the reconstruction of a band then runs on
   fast memory, and each coefficient goes to device memory once. Every thread decodes per_lane frames in turn. */
#define OPG_BANDS_LANES 32
#define OPG_BANDS_SHARED (3 * 176 * OPG_BANDS_LANES * sizeof(float))

__global__ void k_bands_ws(opg_ctx c, int per_lane) {
   extern __shared__ float sh[];
   const int t = threadIdx.x;
   float *Xw = sh + t, *Yw = sh + 176 * OPG_BANDS_LANES + t, *Sw = sh + 2 * 176 * OPG_BANDS_LANES + t;
   for (int k = 0; k < per_lane; k++) {
      long i = ((long)blockIdx.x * per_lane + k) * OPG_BANDS_LANES + t;
      if (i < c.n_frames) opg_stage_bands_ws(&c, (int)i, Xw, Yw, Sw, OPG_BANDS_LANES);
   }
}
__global__ void k_imdct(opg_ctx c) {
   int i = KIDX;
   if (i < 2 * c.n_frames) opg_stage_imdct(&c, i >> 1, i & 1);
}
__global__ void k_tdac(opg_ctx c) {
   int i = KIDX;
   if (i < 2 * c.n_frames) opg_stage_tdac(&c, i >> 1, i & 1);
}
__global__ void k_comb(opg_ctx c) {
   int i = KIDX;
   if (i < 2 * c.n_frames) opg_stage_comb(&c, i >> 1, i & 1);
}
__global__ void k_deemph_state(opg_ctx c) {
   int i = KIDX;
   if (i < 2 * c.n_frames) opg_stage_deemph_state(&c, i >> 1, i & 1);
}
__global__ void k_deemph(opg_ctx c) {
   int i = KIDX;
   if (i < 2 * c.n_frames) opg_stage_deemph(&c, i >> 1, i & 1);
}
/* Stage 8, coalesced form. A warp takes 32 (run of OPG_DEEMPH_RUN consecutive frames, channel) units and walks the runs'
   frames in step. For each 32-sample chunk of a frame it loads every unit's chunk with one coalesced access per unit into
   a 32 x 33 shared tile, each thread then filters its own unit's 32 samples from the tile in order (opg_stage_deemph's
   arithmetic, sample for sample), and the warp stores the tile back the same way. Device memory sees whole lines instead
   of one sample per thread. A frame starts from the de-emphasis memory after the previous frame as
   opg_stage_deemph_state computes it, from the previous frame's last OPG_DEEMPH_WARM samples. Inside a run the thread
   computes that on its way through those samples, before it overwrites them, when the previous frame is at least that
   long. Stage 7 computes the other frames' memories (opg_deemph_state_needed). */
#define OPG_DEEMPH_RUN 4

/* whether k_deemph_coop takes the memory after frame i from stage 7 */
OPG_FN int opg_deemph_state_needed(long i, int N) { return i % OPG_DEEMPH_RUN == OPG_DEEMPH_RUN - 1 || N < OPG_DEEMPH_WARM; }

__global__ void k_deemph_coop(opg_ctx c) {
   __shared__ float tile[32][33];
   const int lane = threadIdx.x;
   const long unit = (long)blockIdx.x * 32 + lane, run = unit >> 1;
   const int ch = (int)(unit & 1);
   float m = 0.f, mw = 0.f;    /* the filter memory; the memory after the frame, as stage 7 would compute it */
   bool chain = false;         /* mw is the memory after the previous frame */
   for (int k = 0; k < OPG_DEEMPH_RUN; k++) {
      const long i = run * OPG_DEEMPH_RUN + k;
      long base = 0;
      int N = 0, w0 = 0x7fffffff;    /* the first sample of the memory computation, if any */
      float gain = 1.f;
      bool on = false, use_gain = false;
      if (i < c.n_frames) {
         const opg_frame f = c.frames[i];
         if (f.len >= 2) {
            const opg_song_dev *s = &c.songs[f.song];
            if (ch < s->channels && !(c.fast && c.dflag[i])) {
               on = true;
               base = (long)(s->lane[ch] + f.pos);
               N = 120 << f.LM;
               m = ((uint32_t)i == s->first_frame) ? 0.f : chain ? mw : c.dstate[2 * (size_t)(i - 1) + ch];
               if (!opg_deemph_state_needed(i, N)) w0 = N - OPG_DEEMPH_WARM;
               if (s->gain_q8) {
                  use_gain = true;
                  gain = opg_exp2(6.48814081e-4f * s->gain_q8);
               }
            }
         }
      }
      mw = 0.f;
      int maxN = N;
      for (int o = 16; o; o >>= 1) maxN = max(maxN, __shfl_xor_sync(0xffffffffu, maxN, o));
      for (int c0 = 0; c0 < maxN; c0 += 32) {
         for (int u = 0; u < 32; u++) {
            const long bu = __shfl_sync(0xffffffffu, base, u);
            const int nu = __shfl_sync(0xffffffffu, on ? N : 0, u);
            if (c0 + lane < nu) tile[lane][u] = c.pcm[bu + c0 + lane];
         }
         __syncwarp();
         if (on)
            for (int q = 0; q < 32 && c0 + q < N; q++) {
               const float xv = tile[q][lane];
               float tmp = xv + 1e-30f + m;
               m = OPG_PREEMPH * tmp;
               float y = (1 / 32768.f) * tmp;
               if (use_gain) y = y * gain;
               tile[q][lane] = y;
               if (c0 + q >= w0) {
                  const float tw = xv + 1e-30f + mw;
                  mw = OPG_PREEMPH * tw;
               }
            }
         __syncwarp();
         for (int u = 0; u < 32; u++) {
            const long bu = __shfl_sync(0xffffffffu, base, u);
            const int nu = __shfl_sync(0xffffffffu, on ? N : 0, u);
            if (c0 + lane < nu) c.pcm[bu + c0 + lane] = tile[lane][u];
         }
         __syncwarp();
      }
      chain = on && w0 != 0x7fffffff;
   }
}

/* Stage 5, cooperative form. One warp per (frame, channel): its lanes take the window pairs (k, 119 - k) of every block in
   turn, so each block's 120-sample overlap is read and written with whole-line accesses instead of one thread walking
   it. Each pair gets opg_stage_tdac's arithmetic; the pairs of a block are disjoint, so their order does not matter. */
__global__ void k_tdac_coop(opg_ctx c) {
   const long unit = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
   const int lane = threadIdx.x & 31, H = OPG_OVERLAP / 2;
   if (unit >= 2L * c.n_frames) return;
   const int i = (int)(unit >> 1), ch = (int)(unit & 1);
   const opg_frame f = c.frames[i];
   if (f.len < 2) return;
   const opg_song_dev *s = &c.songs[f.song];
   if (ch >= s->channels) return;
   float *x = c.pcm + s->lane[ch] + f.pos;
   const float *window = OPG_WINDOW120;
   int B, NB;
   if (OPG_META_FLAGS(c.meta[i]) & OPG_F_TRANSIENT) {
      B = 1 << f.LM;
      NB = 120;
   } else {
      B = 1;
      NB = 120 << f.LM;
   }
   for (int p = lane; p < B * H; p += 32) {
      const int b = p / H, k = p - b * H;
      float *o = x + NB * b;
      float x1 = o[OPG_OVERLAP - 1 - k];
      float x2 = o[k];
      o[k] = x2 * window[OPG_OVERLAP - 1 - k] - x1 * window[k];
      o[OPG_OVERLAP - 1 - k] = x2 * window[k] + x1 * window[OPG_OVERLAP - 1 - k];
   }
}

/* Stage 7, coalesced form: k_deemph_coop's tile walk over each unit's opg_stage_deemph_state range (its last
   OPG_DEEMPH_WARM samples, or from the song's start), with that function's arithmetic, keeping only the filter memory.
   Every frame's memory with `every`, else only those k_deemph_coop takes from here (opg_deemph_state_needed). */
__global__ void k_deemph_state_coop(opg_ctx c, int every) {
   __shared__ float tile[32][33];
   const int lane = threadIdx.x;
   const long unit = (long)blockIdx.x * 32 + lane;
   long base = 0;
   int n = 0;
   float m = 0.f;
   bool on = false;
   if (unit < 2L * c.n_frames) {
      const int i = (int)(unit >> 1), ch = (int)(unit & 1);
      const opg_frame f = c.frames[i];
      if (f.len >= 2) {
         const opg_song_dev *s = &c.songs[f.song];
         if (ch < s->channels) {
            const int N = 120 << f.LM, j0 = OPG_IMAX(N - OPG_DEEMPH_WARM, -(int)f.pos);
            on = (every || opg_deemph_state_needed(i, N)) && !(c.fast && c.dflag[i]);
            base = (long)(s->lane[ch] + f.pos) + j0;
            n = on ? N - j0 : 0;
         }
      }
   }
   int maxn = n;
   for (int o = 16; o; o >>= 1) maxn = max(maxn, __shfl_xor_sync(0xffffffffu, maxn, o));
   for (int c0 = 0; c0 < maxn; c0 += 32) {
      for (int u = 0; u < 32; u++) {
         const long bu = __shfl_sync(0xffffffffu, base, u);
         const int nu = __shfl_sync(0xffffffffu, on ? n : 0, u);
         if (c0 + lane < nu) tile[lane][u] = c.pcm[bu + c0 + lane];
      }
      __syncwarp();
      if (on)
         for (int k = 0; k < 32 && c0 + k < n; k++) {
            float tmp = tile[k][lane] + 1e-30f + m;
            m = OPG_PREEMPH * tmp;
         }
      __syncwarp();
   }
   if (on) c.dstate[unit] = m;
}

__global__ void k_deemph_serial(opg_ctx c) {
   int i = KIDX;
   if (i < 2 * c.n_songs) opg_stage_deemph_serial(&c, i >> 1, i & 1);
}

/* Stage 4, cooperative form, with most of stage 5. One block of 64 threads per OPG_IMDCT_RUN consecutive frames, one warp
   per channel. The transform sits in shared memory and each step (pre-rotation, every FFT stage, post-rotation) is spread
   over the warp: the items of a step are independent, so the arithmetic is the sequential form's, item for item. The
   window mix (opg_stage_tdac's arithmetic) is done before the samples leave: between the frame's short blocks, and
   between the frame and the previous one, whose last 60 samples the block holds back for it (before a song's first frame,
   zeros: libopus's history). Each sample is written once; only the head of a run's first frame, when the previous frame
   belongs to the run before, is left for k_tdac_run_starts. With only_overflow, only the runs that k_bands_prog left (a
   frame's program overflowed); it has done the others. */
__global__ void k_imdct_coop(opg_ctx c, int only_overflow) {
   __shared__ float sh[2 * OPG_MAXN];
   __shared__ float held[2][60];        /* each channel's last 60 samples of the previous frame, not yet written */
   const int ch = threadIdx.x >> 5, t = threadIdx.x & 31, W = 32;
   const float *window = OPG_WINDOW120;
   const long i0 = (long)blockIdx.x * OPG_IMDCT_RUN, i1 = OPG_IMIN(i0 + OPG_IMDCT_RUN, (long)c.n_frames);
   if (only_overflow) {
      bool any = false;
      for (long ii = i0; ii < i1; ii++) any = any || opg_prog_overflow(&c, (int)ii);
      if (!any) return;
   }
   float *hold = 0;                     /* where held[ch] belongs: the 60 samples after the previous frame */
   long hold_next = -1;                 /* the frame that follows them */
   for (long ii = i0; ii < i1; ii++) {
      const int i = (int)ii;
      opg_frame f = c.frames[i];
      if (f.len < 2) continue;
      const opg_song_dev *s = &c.songs[f.song];
      const bool on = ch < s->channels;
      float *buf = sh + ch * OPG_MAXN;
      float *x = on ? c.pcm + s->lane[ch] + f.pos : 0;    /* the frame's first sample; its coefficients start 60 later */
      const int N = 120 << f.LM;
      int B, NB, shift;
      if (OPG_META_FLAGS(c.meta[i]) & OPG_F_TRANSIENT) {
         B = 1 << f.LM;
         NB = 120;
         shift = 3;
      } else {
         B = 1;
         NB = N;
         shift = 3 - f.LM;
      }
      const int N4 = NB >> 1, L = opg_fft_stages(shift), half = (N4 + 1) >> 1;
      if (on)
         for (int w = t; w < B * N4; w += W) {
            int b = w / N4, q = w - b * N4;
            opg_imdct_pre_item(x + 60 + b, B, buf + NB * b, shift, q);
         }
      __syncthreads();
      for (int k = 0; k < L; k++) {
         opg_fft_stage st = opg_fft_stage_of(shift, k);
         if (on)
            for (int w = t; w < B * st.items; w += W) {
               int b = w / st.items, q = w - b * st.items;
               opg_fft_item((opg_cpx *)(buf + NB * b), &st, q);
            }
         __syncthreads();
      }
      if (on)
         for (int w = t; w < B * half; w += W) {
            int b = w / half, q = w - b * half;
            opg_imdct_post_item(buf + NB * b, shift, q);
         }
      __syncthreads();
      const bool first = (uint32_t)i == s->first_frame, cont = hold && hold_next == ii && !first;
      if (on) {
         /* the window mix at the head of every short block after the first (pairs k, 119 - k; disjoint, any order) */
         for (int p = t; p < (B - 1) * 60; p += W) {
            const int b = 1 + p / 60, k = p - (b - 1) * 60;
            float *o = buf + NB * b - 60;
            const float x1 = o[119 - k], x2 = o[k];
            o[k] = x2 * window[119 - k] - x1 * window[k];
            o[119 - k] = x2 * window[k] + x1 * window[119 - k];
         }
         /* the previous frame's held samples go out raw when this frame does not continue them */
         if (hold && !cont)
            for (int k = t; k < 60; k += W) hold[k] = held[ch][k];
         /* the window mix at the frame's head, with the held samples or the song's zeroed history */
         if (cont || first)
            for (int k = t; k < 60; k += W) {
               const float x1 = buf[59 - k], x2 = cont ? held[ch][k] : 0.f;
               x[k] = x2 * window[119 - k] - x1 * window[k];
               buf[59 - k] = x2 * window[k] + x1 * window[119 - k];
            }
      }
      __syncwarp();
      if (on) {
         for (int j = t; j < N - 60; j += W) x[60 + j] = buf[j];
         for (int k = t; k < 60; k += W) held[ch][k] = buf[N - 60 + k];
      }
      hold = on ? x + N : 0;
      hold_next = ii + 1;
      __syncthreads();                     /* before the next frame's transform reuses sh */
   }
   if (hold)
      for (int k = t; k < 60; k += W) hold[k] = held[ch][k];
}

/* Stage 5 after k_imdct_coop: the window mix at the head of each run's first frame, between the previous run's last
   samples and the frame's first (opg_stage_tdac's arithmetic for block 0). A song's first frame was mixed with zeros
   in the transform's block. One warp per (run, channel). */
__global__ void k_tdac_run_starts(opg_ctx c) {
   const long unit = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
   const int lane = threadIdx.x & 31;
   const long i = (unit >> 1) * OPG_IMDCT_RUN;
   const int ch = (int)(unit & 1);
   if (i >= c.n_frames) return;
   const opg_frame f = c.frames[i];
   if (f.len < 2) return;
   const opg_song_dev *s = &c.songs[f.song];
   if (ch >= s->channels || (uint32_t)i == s->first_frame) return;
   float *o = c.pcm + s->lane[ch] + f.pos;
   const float *window = OPG_WINDOW120;
   for (int k = lane; k < OPG_OVERLAP / 2; k += 32) {
      float x1 = o[OPG_OVERLAP - 1 - k];
      float x2 = o[k];
      o[k] = x2 * window[OPG_OVERLAP - 1 - k] - x1 * window[k];
      o[OPG_OVERLAP - 1 - k] = x2 * window[k] + x1 * window[OPG_OVERLAP - 1 - k];
   }
}

/* Stage 6 as a wavefront. The post-filter is recursive on its own output, but sample j reads it no closer than T - 2
   samples back (T the pitch period, at least 15), so min(T - 2, 32) consecutive samples have no dependency on each other
   and one warp computes them in a single step. One warp per channel walks a post-filter run in order, with the channel's
   samples from OPG_COMB_HIST before the frame being filtered (the filter's longest look back) to the frame's end in a ring
   in shared memory: loaded from the sample buffer as the walk reaches them (positions before the song as 0, libopus's
   history), filtered there, and written back a frame at a time. (Filtered in the sample buffer itself, each step waits on
   reading what the previous one wrote.) The stage then moves each filtered sample through device memory once each way,
   which is most of its time. One block per OPG_COMB_CHUNK frames walks the runs that start among them. */
#define OPG_COMB_RING 2048    /* a power of two, at least OPG_COMB_HIST plus a 20 ms frame */
#define OPG_COMB_HIST 1026
#define OPG_COMB_CHUNK 64

/* the ring, indexed by position relative to base */
struct opg_ring_at {
   const float *r;
   int base;
   OPG_FN float operator[](int j) const { return r[(base + j) & (OPG_COMB_RING - 1)]; }
};

/* lane positions [from, to) into the ring, 32 loads per thread in flight */
__device__ __forceinline__ void ring_load(float *r, const float *lane, int from, int to, int t) {
   for (int q0 = from + t; q0 < to; q0 += 32 * 32) {
      float v[32];
      OPG_UNROLL
      for (int u = 0; u < 32; u++) {
         const int q = q0 + 32 * u;
         v[u] = q < to && q >= 0 ? lane[q] : 0.f;
      }
      OPG_UNROLL
      for (int u = 0; u < 32; u++)
         if (q0 + 32 * u < to) r[(q0 + 32 * u) & (OPG_COMB_RING - 1)] = v[u];
   }
   __syncwarp();
}

/* one comb_filter call (opg_comb_filter) on ring positions p .. p + N - 1 */
__device__ void ring_comb(float *r, int p, int N, const opg_comb *s, int t) {
   if (!s->active) return;
   const opg_ring_at x = {r, p};
   if (s->overlap) {
      const int W = OPG_IMIN(32, OPG_IMIN(s->T0, s->T1) - 2);
      for (int i0 = 0; i0 < s->overlap; i0 += W) {
         const int j = i0 + t;
         if (t < W && j < s->overlap) r[(p + j) & (OPG_COMB_RING - 1)] = opg_comb_fade_sample(x, j, s);
         __syncwarp();
      }
   }
   if (!s->tail) return;
   const int W = OPG_IMIN(32, s->T1 - 2);
   for (int i0 = s->overlap; i0 < N; i0 += W) {
      const int j = i0 + t;
      if (t < W && j < N) r[(p + j) & (OPG_COMB_RING - 1)] = opg_comb_tail_sample(x, j, s);
      __syncwarp();
   }
}

/* Fast mode: the walk also de-emphasises (stage 8) the frames it can finish and writes that instead of the post-filter's
   output; stages 7 and 8 skip them (c.dflag). A frame qualifies when nothing reads its post-filter output afterwards: the
   output of its own filter reaches its end, so the frame lies below the run's write end, which no other run reads; and
   the next frame is at least OPG_DEEMPH_WARM samples long, so stage 7 finds that frame's memory in its own samples. A
   frame starts from the memory after the previous one: carried along when the walk de-emphasised that frame, or else
   computed from the OPG_DEEMPH_WARM samples before the frame in the ring (final there: the run's own, or before the
   run samples no other run writes, which is checked for the run's first frame). The de-emphasis goes 32 samples a step:
   each sample's map m -> 0.85 (x + 1e-30 + m) is composed across the warp by a scan, so every lane has its sample's
   memory, and the 32 results are stored with one coalesced access. The composition rounds differently from libopus's
   sequential filter, which is what fast mode allows. */

/* the de-emphasis of ring positions p .. p + N - 1 from memory m (32 samples a step, as above), into out[p ..] if out;
   returns the memory after them */
__device__ float ring_deemph_scan(const float *r, float *out, int p, int N, float m, bool use_gain, float gain, int t) {
   for (int c0 = 0; c0 < N; c0 += 32) {
      const bool in = c0 + t < N;
      const float x = in ? r[(p + c0 + t) & (OPG_COMB_RING - 1)] : 0.f;
      float a = in ? OPG_PREEMPH : 1.f, b = in ? OPG_PREEMPH * (x + 1e-30f) : 0.f;   /* this sample's map */
      OPG_UNROLL
      for (int d = 1; d < 32; d <<= 1) {               /* inclusive scan: the maps of lanes 0 .. t composed */
         const float a2 = __shfl_up_sync(0xffffffffu, a, d), b2 = __shfl_up_sync(0xffffffffu, b, d);
         if (t >= d) {
            b = a * b2 + b;
            a = a * a2;
         }
      }
      float ap = __shfl_up_sync(0xffffffffu, a, 1), bp = __shfl_up_sync(0xffffffffu, b, 1);
      if (t == 0) {
         ap = 1.f;
         bp = 0.f;
      }
      if (in && out) {
         float y = (1 / 32768.f) * (x + 1e-30f + (ap * m + bp));    /* the memory before this lane's sample */
         if (use_gain) y = y * gain;
         out[p + c0 + t] = y;
      }
      m = __shfl_sync(0xffffffffu, a * m + b, 31);      /* after the 32 samples */
   }
   return m;
}

__global__ void __launch_bounds__(64) k_comb_wave(opg_ctx c) {
   __shared__ float ring[2][OPG_COMB_RING];
   __shared__ int starts[OPG_COMB_CHUNK];
   const int ch = threadIdx.x >> 5, t = threadIdx.x & 31;
   const long c0 = (long)blockIdx.x * OPG_COMB_CHUNK;
   for (int u = threadIdx.x; u < OPG_COMB_CHUNK; u += 64)
      starts[u] = c0 + u < c.n_frames && opg_comb_run_start(&c, (int)(c0 + u), 0);
   __syncthreads();
   float *r = ring[ch];
   for (int u = 0; u < OPG_COMB_CHUNK; u++) {
      if (!starts[u]) continue;
      const long i = c0 + u;
      const opg_song_dev *s = &c.songs[c.frames[i].song];
      if (ch >= s->channels) continue;
      float *lane = c.pcm + s->lane[ch];
      const long last = (long)s->first_frame + s->n_frames;
      const float gain = s->gain_q8 ? opg_exp2(6.48814081e-4f * s->gain_q8) : 1.f;
      int loaded = (int)c.frames[i].pos - OPG_COMB_HIST;    /* the ring holds the lane's samples up to here */
      uint32_t wend = 0;
      float m_after = 0.f;      /* fast mode: the de-emphasis memory after the previous frame, if the walk took it */
      bool have_m = false;
      for (long k = i; k < last; k++) {
         const opg_frame fk = c.frames[k];
         const int step = opg_comb_run_step(&c, s, i, k, wend);
         if (step < 0) break;
         if (step == 0) {
            have_m = false;
            continue;
         }
         const int p = (int)fk.pos, N = 120 << fk.LM;
         opg_pf old, cur, nw;
         opg_pf_state(&c, s, k, &old, &cur);
         nw = opg_pf_of(&c, s, k);
         /* the run's first frame loads what its filters read (its longest period + 2 back) and what the run's later
            frames read (no more than OPG_COMB_HIST before their own start, so from its end minus that) */
         int from = k == i ? OPG_IMIN(p - OPG_IMAX(OPG_IMAX(old.T, cur.T), OPG_IMAX(nw.T, 15)) - 2, p + N - OPG_COMB_HIST)
                           : OPG_IMAX(loaded, p - OPG_COMB_HIST);
         if (k == i && c.fast) from = OPG_IMIN(from, p - OPG_DEEMPH_WARM);   /* the samples a start memory comes from */
         ring_load(r, lane, from, p + N, t);
         loaded = p + N;
         opg_comb a = opg_comb_setup(old.T, cur.T, opg_pf_gain(old), opg_pf_gain(cur), old.tapset, cur.tapset);
         a.lo = -p;
         ring_comb(r, p, 120, &a, t);
         if (fk.LM != 0) {
            opg_comb b = opg_comb_setup(cur.T, nw.T, opg_pf_gain(cur), opg_pf_gain(nw), cur.tapset, nw.tapset);
            b.lo = -p - 120;
            ring_comb(r, p + 120, N - 120, &b, t);
         }
         wend = opg_comb_write_end(&c, s, k);
         const bool first = (uint32_t)k == s->first_frame;
         bool take = c.fast && wend >= (uint32_t)(p + N) && (k + 1 >= last || (120 << c.frames[k + 1].LM) >= OPG_DEEMPH_WARM);
         if (take && k == i && !first && opg_pf_active(&c, s, k - 1)
             && opg_comb_write_end(&c, s, k - 1) + OPG_DEEMPH_WARM > (uint32_t)p)
            take = false;           /* the samples before the run may still change while the previous run is walked */
         if (take) {
            float m = 0.f;
            if (!first)
               m = have_m ? m_after
                          : ring_deemph_scan(r, nullptr, OPG_IMAX(p - OPG_DEEMPH_WARM, 0), OPG_IMIN(p, OPG_DEEMPH_WARM), 0.f, false, 1.f, t);
            m_after = ring_deemph_scan(r, lane, p, N, m, s->gain_q8 != 0, gain, t);
            have_m = true;
            if (t == 0) {
               c.dstate[2 * (size_t)k + ch] = m_after;
               if (ch == 0) c.dflag[k] = 1;
            }
         } else {
            for (int j = t; j < (int)(wend - (uint32_t)p); j += 32) lane[p + j] = r[(p + j) & (OPG_COMB_RING - 1)];   /* the rest is unchanged */
            have_m = false;
         }
         __syncwarp();    /* before the next load reuses the slots */
      }
   }
}

/* After the decode, in row layout: row 2i + 1 of a mono song becomes a copy of row 2i, and every row is zero past its
   song's output length (the whole row for a song not decoded). One block row per sample row. */
__global__ void k_finish_rows(opg_ctx c, size_t margin, size_t row) {
   const size_t r = blockIdx.y, i = r >> 1;
   const opg_song_dev s = c.songs[i];
   const size_t len = s.channels ? s.out_samples : 0;
   float *x = c.pcm + margin + r * row;
   const bool copy = (r & 1) && s.channels == 1;
   for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j < row; j += (size_t)gridDim.x * blockDim.x)
      x[j] = j < len ? (copy ? x[j - row] : x[j]) : 0.f;
}

#endif
/* ---------------------------------------------------------------------------------------------------------------------- */

/* One batch: host copies of the inputs and (after a run) of the results. */
struct Batch {
   OpgBatch b;
   std::vector<opg_song_dev> songs;
   size_t pcm_floats = 0;
   size_t row_samples = 0, margin = 0;   /* set by layout_rows() */
   std::vector<uint32_t> rng, meta;   /* results, host side */
   std::vector<float> pcm;
};

/* Lane layout for the batch's songs. */
static void layout(Batch &B) {
   B.songs.resize(B.b.songs.size());
   size_t off = 0;
   for (size_t i = 0; i < B.b.songs.size(); i++) {
      const OpgSong &s = B.b.songs[i];
      opg_song_dev d;
      memset(&d, 0, sizeof(d));
      d.first_frame = s.first_frame;
      d.n_frames = s.n_frames;
      if (!s.unsupported) {
         d.channels = (uint8_t)s.channels;
         d.n_samples = (uint32_t)s.decoded_samples;
         d.out_samples = (uint32_t)s.out_samples;
         d.gain_q8 = (int16_t)s.gain_q8;
         for (int ch = 0; ch < s.channels; ch++) {
            d.lane[ch] = off;
            off += (size_t)s.decoded_samples + 64;
         }
      }
      B.songs[i] = d;
   }
   B.pcm_floats = off;
}

/* Row layout: the sample buffer is a [2 * songs][row_samples] array after `margin` floats, song i's channels in rows 2i and
   2i + 1, and row r's first float is the first sample a player outputs (the sample after the stream's pre-skip). Each lane
   therefore starts pre-skip floats before its row, inside the tail of the previous row or the margin; rows are long
   enough that lanes do not meet. After the decode the caller clears every row past its song's length (finish_rows). */
static void layout_rows(Batch &B) {
   size_t longest = 0, max_pre = 0;
   for (const OpgSong &s : B.b.songs)
      if (!s.unsupported) {
         longest = std::max(longest, (size_t)(s.decoded_samples - std::min<int64_t>(s.pre_skip, s.decoded_samples)));
         max_pre = std::max(max_pre, (size_t)s.pre_skip);
      }
   B.margin = (max_pre + 15) / 16 * 16;
   B.row_samples = (longest + 64 + B.margin + 15) / 16 * 16;
   B.songs.resize(B.b.songs.size());
   for (size_t i = 0; i < B.b.songs.size(); i++) {
      const OpgSong &s = B.b.songs[i];
      opg_song_dev d;
      memset(&d, 0, sizeof(d));
      d.first_frame = s.first_frame;
      d.n_frames = s.n_frames;
      if (!s.unsupported) {
         d.channels = (uint8_t)s.channels;
         d.n_samples = (uint32_t)s.decoded_samples;
         d.out_samples = (uint32_t)s.out_samples;
         d.gain_q8 = (int16_t)s.gain_q8;
         size_t pre = (size_t)std::min<int64_t>(s.pre_skip, s.decoded_samples);
         for (int ch = 0; ch < s.channels; ch++) d.lane[ch] = B.margin + (2 * i + ch) * B.row_samples - pre;
      }
      B.songs[i] = d;
   }
   B.pcm_floats = B.margin + 2 * B.b.songs.size() * B.row_samples + B.margin;
}

struct Runner {
   bool gpu = false;
   float *external_pcm = nullptr;     /* sample buffer owned by the caller (device memory when gpu) instead of our own */
   uint8_t *external_scratch = nullptr; /* device memory of scratch_bytes() for the work buffers, owned by the caller */
   const uint8_t *external_inputs = nullptr; /* device memory of input_bytes() holding the batch's inputs, already copied
                                                there (see input_offsets) by the caller: upload() then copies nothing */
   int threads = 1, block = 128;
   bool serial_deemph = false;
   bool coop_imdct = true, wave_comb_on = true, use_rot = true;    /* GPU forms of stages 4 and 6; the rotation table */
   bool coop_deemph = true;   /* GPU form of stage 8: coalesced through a shared tile */
   bool fast = false;         /* fast mode: equal to libopus up to float rounding (GPU, default stage forms only) */
   uint32_t max_song_frames = 0;   /* the longest song's frames (alloc) */
   bool coop_tdac = true;     /* GPU form of stage 5 after the thread-form IMDCT: a warp per (frame, channel) */
   bool coop_dstate = true;   /* GPU form of stage 7: coalesced through a shared tile */
   bool bands_ws = false;     /* stage 3 with its workspace in shared memory (k_bands_ws) instead of thread-local arrays.
                                 Off: on a 100 KB-per-SM part one block of 32 fits per SM and the kernel is latency-bound. */
   int bands_per_lane = 8;    /* frames each k_bands_ws thread decodes */
   int bands_block = 128;     /* threads per block of the thread-local form */
   size_t bands_shm = 0;      /* thread-local form: shared memory reserved per block; unused, it only caps the blocks per SM */
   bool bands_prog = true;    /* stage 3 from the decode program stage 1 writes (k_bands_prog) instead of parsing again */
   int prog_cap = 0;          /* a test of the fallback: at most this many program records per region (0: no limit) */
   float *norm_slots = nullptr;   /* device: k_bands_prog's folding buffers, OPG_NORM_SLOTS of OPG_NORM_FLOATS */
   void *stream = nullptr;   /* cudaStream_t for every copy and kernel (the legacy default stream when null) */
   opg_ctx c;            /* device pointers when gpu, host pointers otherwise */
   size_t bytes_len = 0, pcm_floats = 0;
   /* host-side storage for the CPU path */
   std::vector<uint32_t> h_rng, h_meta;
   std::vector<opg_erec> h_erec;
   std::vector<float> h_ener, h_pcm, h_dstate;

   static size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }

   /* The rotation table, filled once and kept for the process: an asynchronous copy may read it at any later time. */
   static const std::vector<float> &rot_table() {
      static const std::vector<float> t = [] {
         std::vector<float> v(OPG_ROT_FLOATS, 0.f);
         opg_rot_fill(v.data());
         return v;
      }();
      return t;
   }

   /* the noise generator's table, filled once like the rotation table */
   static const std::vector<uint32_t> &lcg_table() {
      static const std::vector<uint32_t> t = [] {
         std::vector<uint32_t> v(2 * (OPG_LCG_N + 1), 0u);
         opg_lcg_fill(v.data());
         return v;
      }();
      return t;
   }

   /* The batch's inputs as one block of device memory: the packet bytes at 0, the frame table at *frames, the song table
      at *songs; input_bytes() in all. */
   static void input_offsets(const Batch &B, size_t *frames, size_t *songs) {
      *frames = align256(B.b.bytes.size() + 16);
      *songs = *frames + align256(sizeof(opg_frame) * B.b.frames.size());
   }
   static size_t input_bytes(const Batch &B) {
      size_t f, s;
      input_offsets(B, &f, &s);
      return s + align256(sizeof(opg_song_dev) * B.songs.size());
   }

   /* Device memory alloc() takes for the work buffers (besides the inputs and the sample buffer), in the order it carves
      it from external_scratch. */
   static size_t scratch_bytes(const Batch &B, bool prog) {
      size_t nf = B.b.frames.size();
      return 2 * align256(sizeof(uint32_t) * nf) + align256(sizeof(opg_erec) * nf) + align256(sizeof(float) * OPG_ENER_FLOATS * nf)
             + align256(sizeof(float) * 2 * nf) + align256(nf) + (prog ? align256(sizeof(float) * OPG_NORM_FLOATS * OPG_NORM_SLOTS) : 0);
   }

#if OPG_HAVE_CUDA
   /* The rotation and noise-generator tables on device dev: copied there once per process and kept, so no decode copies
      them (an asynchronous decode on any stream may read them at any later time). */
   struct dev_tables {
      const float *rot;
      const uint32_t *lcg;
   };
   static dev_tables device_tables(int dev) {
      static std::mutex m;
      static std::map<int, dev_tables> t;
      std::lock_guard<std::mutex> g(m);
      auto it = t.find(dev);
      if (it != t.end()) return it->second;
      float *rot;
      uint32_t *lcg;
      CU(cudaMalloc(&rot, sizeof(float) * OPG_ROT_FLOATS));
      CU(cudaMalloc(&lcg, sizeof(uint32_t) * 2 * (OPG_LCG_N + 1)));
      CU(cudaMemcpy(rot, rot_table().data(), sizeof(float) * OPG_ROT_FLOATS, cudaMemcpyHostToDevice));
      CU(cudaMemcpy(lcg, lcg_table().data(), sizeof(uint32_t) * 2 * (OPG_LCG_N + 1), cudaMemcpyHostToDevice));
      const dev_tables d = {rot, lcg};
      t[dev] = d;
      return d;
   }
#endif

   void alloc(const Batch &B) {
      size_t nf = B.b.frames.size(), ns = B.songs.size();
      memset(&c, 0, sizeof(c));
      c.n_frames = (int)nf;
      c.n_songs = (int)ns;
      max_song_frames = 0;
      for (const opg_song_dev &d : B.songs) max_song_frames = std::max(max_song_frames, d.n_frames);
      bytes_len = B.b.bytes.size();
      pcm_floats = B.pcm_floats;
      if (prog_cap < 0) throw std::runtime_error("prog_cap must be 0 (no limit) or a number of records");
      if (gpu && !use_rot) throw std::runtime_error("the GPU path needs the rotation table (use_rot)");
      if (fast && !gpu) throw std::runtime_error("fast mode is a GPU mode");
      if (gpu) {
#if OPG_HAVE_CUDA
         int dev = 0;
         CU(cudaGetDevice(&dev));
         const dev_tables tables = device_tables(dev);
         uint8_t *cursor = external_scratch;
         auto take = [&](size_t bytes) -> void * {        /* from the caller's scratch, or a cudaMalloc of our own */
            void *p;
            if (cursor) {
               p = cursor;
               cursor += align256(bytes);
            } else {
               CU(cudaMalloc(&p, bytes ? bytes : 1));
            }
            return p;
         };
         if (external_inputs) {
            size_t of, os;
            input_offsets(B, &of, &os);
            c.bytes = external_inputs;
            c.frames = (const opg_frame *)(external_inputs + of);
            c.songs = (const opg_song_dev *)(external_inputs + os);
         } else {
            c.bytes = (const uint8_t *)take(bytes_len + 16);
            c.frames = (const opg_frame *)take(sizeof(opg_frame) * nf);
            c.songs = (const opg_song_dev *)take(sizeof(opg_song_dev) * ns);
         }
         c.rng = (uint32_t *)take(sizeof(uint32_t) * nf);
         c.meta = (uint32_t *)take(sizeof(uint32_t) * nf);
         c.erec = (opg_erec *)take(sizeof(opg_erec) * nf);
         c.ener = (float *)take(sizeof(float) * OPG_ENER_FLOATS * nf);
         c.dstate = (float *)take(sizeof(float) * 2 * nf);
         c.dflag = (uint8_t *)take(nf);
         if (use_rot) c.rot = tables.rot;
         if (bands_prog) {
            c.lcg = tables.lcg;
            c.prog = 1;
            c.prog_cap = prog_cap;
            norm_slots = (float *)take(sizeof(float) * OPG_NORM_FLOATS * OPG_NORM_SLOTS);
         }
         if (external_pcm) c.pcm = external_pcm;
         else CU(cudaMalloc(&c.pcm, sizeof(float) * (pcm_floats + 64)));
#endif
      } else {
         h_rng.resize(nf);
         h_meta.resize(nf);
         h_erec.resize(nf);
         h_ener.resize(OPG_ENER_FLOATS * nf);
         if (!external_pcm) h_pcm.resize(pcm_floats + 64);
         h_dstate.resize(2 * nf);
         if (bands_prog) {
            c.lcg = lcg_table().data();
            c.prog = 1;
            c.prog_cap = prog_cap;
         }
         if (use_rot) c.rot = rot_table().data();
         c.rng = h_rng.data();
         c.meta = h_meta.data();
         c.erec = h_erec.data();
         c.ener = h_ener.data();
         c.pcm = external_pcm ? external_pcm : h_pcm.data();
         c.dstate = h_dstate.data();
      }
   }

   /* the inputs: packet bytes, frame table, song table */
   /* sync false: the copies are only enqueued on the stream, and the batch's host buffers must stay valid until they are
      done (page-locked buffers make them truly asynchronous) */
   void upload(const Batch &B, bool sync = true) {
      if (gpu) {
#if OPG_HAVE_CUDA
         if (external_inputs) return;
         cudaStream_t st = (cudaStream_t)stream;
         CU(cudaMemcpyAsync((void *)c.bytes, B.b.bytes.data(), bytes_len, cudaMemcpyHostToDevice, st));
         CU(cudaMemcpyAsync((void *)c.frames, B.b.frames.data(), sizeof(opg_frame) * B.b.frames.size(), cudaMemcpyHostToDevice, st));
         CU(cudaMemcpyAsync((void *)c.songs, B.songs.data(), sizeof(opg_song_dev) * B.songs.size(), cudaMemcpyHostToDevice, st));
         if (sync) CU(cudaStreamSynchronize(st));
#endif
      } else {
         c.bytes = B.b.bytes.data();
         c.frames = B.b.frames.data();
         c.songs = B.songs.data();
      }
   }

   void release() {
      if (gpu) {
#if OPG_HAVE_CUDA
         if (!external_scratch) {
            if (!external_inputs) {
               CU(cudaFree((void *)c.bytes));
               CU(cudaFree((void *)c.frames));
               CU(cudaFree((void *)c.songs));
            }
            CU(cudaFree(c.rng));
            CU(cudaFree(c.meta));
            CU(cudaFree(c.erec));
            CU(cudaFree(c.ener));
            CU(cudaFree(c.dstate));
            CU(cudaFree(c.dflag));
            if (norm_slots) CU(cudaFree(norm_slots));
         }
         if (!external_pcm) CU(cudaFree(c.pcm));
#endif
      }
   }

   /* Run stage k. With sync, the device has finished it on return (needed to time a stage); without, the kernels are only
      queued, which is enough between stages because one stream runs them in order. */
   void stage(int k, bool sync = true) {
      size_t nf = (size_t)c.n_frames, ns = (size_t)c.n_songs;
      if (gpu) {
#if OPG_HAVE_CUDA
         auto grid = [&](size_t n) { return (unsigned)((n + block - 1) / block); };
         cudaStream_t st = (cudaStream_t)stream;
         if (fast && (serial_deemph || !coop_deemph || !coop_dstate || !wave_comb_on))
            throw std::runtime_error("fast mode takes the default forms of stages 6 to 8");
         c.fast = fast;
         if (k == 2) {
            if (bands_prog) {
               int dev = 0, sms = 0, per_sm = 0;
               CU(cudaFuncSetAttribute(k_bands_prog, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
               CU(cudaGetDevice(&dev));
               CU(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
               CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_bands_prog, 32, 0));
               const size_t runs = (nf + OPG_IMDCT_RUN - 1) / OPG_IMDCT_RUN;
               const size_t grid = std::min<size_t>(std::min<size_t>(runs, OPG_NORM_SLOTS), (size_t)std::max(1, sms * per_sm));
               k_bands_prog<<<(unsigned)std::max<size_t>(grid, 1), 32, 0, st>>>(c, norm_slots, coop_imdct ? 1 : 0);
               CU(cudaGetLastError());
               k_bands_overflow<<<512, 128, 0, st>>>(c);
            } else if (bands_ws) {
               const size_t per_block = (size_t)OPG_BANDS_LANES * bands_per_lane;
               CU(cudaFuncSetAttribute(k_bands_ws, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)OPG_BANDS_SHARED));
               k_bands_ws<<<(unsigned)((nf + per_block - 1) / per_block), OPG_BANDS_LANES, OPG_BANDS_SHARED, st>>>(c, bands_per_lane);
            } else {
               unsigned g2 = (unsigned)((nf + bands_block - 1) / bands_block);
               k_bands<<<g2, bands_block, bands_shm, st>>>(c);
            }
            CU(cudaGetLastError());
            if (sync) CU(cudaStreamSynchronize(st));
            return;
         }
         switch (k) {
         case 0: k_parse<<<(unsigned)((nf + OPG_PARSE_BLOCK - 1) / OPG_PARSE_BLOCK), OPG_PARSE_BLOCK, 0, st>>>(c); break;
         case 1:
            if (c.fast) {
               const int segs = (int)((max_song_frames + OPG_ENER_SEG - 1) / OPG_ENER_SEG);
               k_energy_seg<<<grid(ns * (size_t)segs * OPG_NBANDS), block, 0, st>>>(c, std::max(segs, 1));
            } else {
               k_energy<<<(unsigned)ns, 32, 0, st>>>(c);
            }
            break;
         case 2: break;
         case 3:
            if (coop_imdct) k_imdct_coop<<<(unsigned)((nf + OPG_IMDCT_RUN - 1) / OPG_IMDCT_RUN), 64, 0, st>>>(c, bands_prog ? 1 : 0);
            else k_imdct<<<grid(2 * nf), block, 0, st>>>(c);
            break;
         case 4:
            if (coop_imdct) k_tdac_run_starts<<<(unsigned)((2 * ((nf + OPG_IMDCT_RUN - 1) / OPG_IMDCT_RUN) + 3) / 4), 128, 0, st>>>(c);
            else if (coop_tdac) k_tdac_coop<<<(unsigned)((2 * nf + 3) / 4), 128, 0, st>>>(c);
            else k_tdac<<<grid(2 * nf), block, 0, st>>>(c);
            break;
         case 5:
            if (c.fast) CU(cudaMemsetAsync(c.dflag, 0, nf, st));
            if (wave_comb_on) k_comb_wave<<<(unsigned)((nf + OPG_COMB_CHUNK - 1) / OPG_COMB_CHUNK), 64, 0, st>>>(c);
            else k_comb<<<grid(2 * nf), block, 0, st>>>(c);
            break;
         case 6:
            if (serial_deemph) break;
            if (coop_dstate) k_deemph_state_coop<<<(unsigned)((2 * nf + 31) / 32), 32, 0, st>>>(c, !coop_deemph);
            else k_deemph_state<<<grid(2 * nf), block, 0, st>>>(c);
            break;
         case 7:
            if (serial_deemph) k_deemph_serial<<<grid(2 * ns), block, 0, st>>>(c);
            else if (coop_deemph) k_deemph_coop<<<(unsigned)((2 * ((nf + OPG_DEEMPH_RUN - 1) / OPG_DEEMPH_RUN) + 31) / 32), 32, 0, st>>>(c);
            else k_deemph<<<grid(2 * nf), block, 0, st>>>(c);
            break;
         }
         CU(cudaGetLastError());
         if (sync) CU(cudaStreamSynchronize(st));
#endif
      } else {
         const opg_ctx *cp = &c;
         switch (k) {
         case 0: parallel_range(nf, threads, 2048, [&](size_t i) { opg_stage_parse(cp, (int)i); }); break;
         case 1: parallel_range(ns * OPG_NBANDS, threads, 1, [&](size_t i) { opg_stage_energy(cp, (int)(i / OPG_NBANDS), (int)(i % OPG_NBANDS)); }); break;
         case 2:
            if (bands_prog)
               parallel_range(nf, threads, 64, [&](size_t i) {
                  opg_bws w;
                  float norm[OPG_NORM_FLOATS];
                  opg_stage_bands_prog(cp, (int)i, &w, norm);
                  if (opg_prog_overflow(cp, (int)i)) opg_stage_bands(cp, (int)i);
               });
            else
               parallel_range(nf, threads, 512, [&](size_t i) { opg_stage_bands(cp, (int)i); });
            break;
         case 3: parallel_range(2 * nf, threads, 512, [&](size_t i) { opg_stage_imdct(cp, (int)(i >> 1), (int)(i & 1)); }); break;
         case 4: parallel_range(2 * nf, threads, 4096, [&](size_t i) { opg_stage_tdac(cp, (int)(i >> 1), (int)(i & 1)); }); break;
         case 5: parallel_range(2 * nf, threads, 4096, [&](size_t i) { opg_stage_comb(cp, (int)(i >> 1), (int)(i & 1)); }); break;
         case 6: if (!serial_deemph) parallel_range(2 * nf, threads, 1024, [&](size_t i) { opg_stage_deemph_state(cp, (int)(i >> 1), (int)(i & 1)); }); break;
         case 7:
            if (serial_deemph) parallel_range(2 * ns, threads, 1, [&](size_t i) { opg_stage_deemph_serial(cp, (int)(i >> 1), (int)(i & 1)); });
            else parallel_range(2 * nf, threads, 1024, [&](size_t i) { opg_stage_deemph(cp, (int)(i >> 1), (int)(i & 1)); });
            break;
         }
      }
   }

   /* For the row layout, after the last stage: clear each row past its song's length (decoder padding, the IMDCT
      overhang and the next lane's pre-skip samples sit there), clear the rows of songs that were not decoded, and give
      a mono song its second row. */
   /* Row layout only: the second row of a mono song, and zeros past every song's length. On the GPU one kernel on the
      stream, not waited for. */
   void finish_rows(const Batch &B) {
      const size_t row = B.row_samples;
      if (gpu) {
#if OPG_HAVE_CUDA
         if (!B.b.songs.empty()) {
            dim3 g((unsigned)std::min<size_t>((row + 255) / 256, 64), (unsigned)(2 * B.b.songs.size()));
            k_finish_rows<<<g, 256, 0, (cudaStream_t)stream>>>(c, B.margin, row);
            CU(cudaGetLastError());
         }
#endif
         return;
      }
      for (size_t i = 0; i < B.b.songs.size(); i++) {
         const OpgSong &s = B.b.songs[i];
         float *r0 = c.pcm + B.margin + 2 * i * row, *r1 = r0 + row;
         size_t len = s.unsupported ? 0 : (size_t)s.out_samples;
         memset(r0 + len, 0, sizeof(float) * (row - len));
         if (!s.unsupported && s.channels == 1 && len) memcpy(r1, r0, sizeof(float) * len);
         memset(r1 + len, 0, sizeof(float) * (row - len));
      }
   }

   void fetch_parse(Batch &B) {
      size_t nf = (size_t)c.n_frames;
      B.rng.resize(nf);
      B.meta.resize(nf);
      if (gpu) {
#if OPG_HAVE_CUDA
         CU(cudaMemcpyAsync(B.rng.data(), c.rng, sizeof(uint32_t) * nf, cudaMemcpyDeviceToHost, (cudaStream_t)stream));
         CU(cudaMemcpyAsync(B.meta.data(), c.meta, sizeof(uint32_t) * nf, cudaMemcpyDeviceToHost, (cudaStream_t)stream));
         CU(cudaStreamSynchronize((cudaStream_t)stream));
#endif
      } else {
         B.rng = h_rng;
         B.meta = h_meta;
      }
   }

   void fetch_pcm(Batch &B) {
      if (gpu) {
#if OPG_HAVE_CUDA
         B.pcm.resize(pcm_floats);
         CU(cudaMemcpyAsync(B.pcm.data(), c.pcm, sizeof(float) * pcm_floats, cudaMemcpyDeviceToHost, (cudaStream_t)stream));
         CU(cudaStreamSynchronize((cudaStream_t)stream));
#endif
      } else {
         B.pcm.assign(h_pcm.begin(), h_pcm.begin() + pcm_floats);
      }
   }
};

#endif
