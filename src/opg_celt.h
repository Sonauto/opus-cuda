/* opus-cuda: CELT frame decoding

   CELT frame decoding for host and CUDA device code: a port of the decoder paths of libopus for the default float build
   (FLOAT_APPROX, no CUSTOM_MODES, no QEXT). Function names keep the libopus name they follow.

   One frame is decoded by opg_decode_frame() with no decoder state: everything a libopus decoder carries from frame to
   frame is an explicit argument (the noise seed, the band energies) or is produced as an explicit result (final range,
   meta word, energy record), so every frame of every stream can be decoded in parallel.
     resynth == 0  parse only: the range-coded symbols are read and nothing is reconstructed. Yields the final range, the
                   frame flags, the post-filter parameters and the energy symbols.
     resynth == 1  the same parse plus the reconstruction of the normalised bands and their denormalisation into MDCT
                   coefficients.

   This file is a derivative work of libopus 1.6.1 (https://opus-codec.org/; opus-1.6.1.tar.gz, sha256
   6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1). The libopus files it derives from carry these
   notices, and the derived portions are distributed under the same terms:

   celt/entdec.c
      Copyright (c) 2001-2011 Timothy B. Terriberry
      Copyright (c) 2008-2009 Xiph.Org Foundation
   celt/entcode.c
      Copyright (c) 2001-2011 Timothy B. Terriberry
   celt/entcode.h
      Copyright (c) 2001-2011 Timothy B. Terriberry
      Copyright (c) 2008-2009 Xiph.Org Foundation
   celt/laplace.c
      Copyright (c) 2007 CSIRO
      Copyright (c) 2007-2009 Xiph.Org Foundation
      Written by Jean-Marc Valin
   celt/cwrs.c
      Copyright (c) 2007-2008 CSIRO
      Copyright (c) 2007-2009 Xiph.Org Foundation
      Copyright (c) 2007-2009 Timothy B. Terriberry
      Written by Timothy B. Terriberry and Jean-Marc Valin
   celt/rate.c
      Copyright (c) 2007-2008 CSIRO
      Copyright (c) 2007-2009 Xiph.Org Foundation
      Written by Jean-Marc Valin
   celt/rate.h
      Copyright (c) 2007-2008 CSIRO
      Copyright (c) 2007-2009 Xiph.Org Foundation
      Written by Jean-Marc Valin
   celt/quant_bands.c
      Copyright (c) 2007-2008 CSIRO
      Copyright (c) 2007-2009 Xiph.Org Foundation
      Written by Jean-Marc Valin
   celt/vq.c
      Copyright (c) 2007-2008 CSIRO
      Copyright (c) 2007-2009 Xiph.Org Foundation
      Written by Jean-Marc Valin
   celt/bands.c
      Copyright (c) 2007-2008 CSIRO
      Copyright (c) 2007-2009 Xiph.Org Foundation
      Copyright (c) 2008-2009 Gregory Maxwell
      Written by Jean-Marc Valin and Gregory Maxwell
   celt/celt.c
      Copyright (c) 2007-2008 CSIRO
      Copyright (c) 2007-2010 Xiph.Org Foundation
      Copyright (c) 2008 Gregory Maxwell
      Written by Jean-Marc Valin and Gregory Maxwell
   celt/celt_decoder.c
      Copyright (c) 2007-2008 CSIRO
      Copyright (c) 2007-2010 Xiph.Org Foundation
      Copyright (c) 2008 Gregory Maxwell
      Written by Jean-Marc Valin and Gregory Maxwell
   celt/mathops.h
      Copyright (c) 2002-2008 Jean-Marc Valin
      Copyright (c) 2007-2008 CSIRO
      Copyright (c) 2007-2009 Xiph.Org Foundation
      Copyright (c) 2024 Arm Limited
      Written by Jean-Marc Valin, and Yunho Huh
   celt/mathops.c
      Copyright (c) 2002-2008 Jean-Marc Valin
      Copyright (c) 2007-2008 CSIRO
      Copyright (c) 2007-2009 Xiph.Org Foundation
      Copyright (c) 2024 Arm Limited
      Written by Jean-Marc Valin
   celt/x86/pitch_sse.c
      Copyright (c) 2014, Cisco Systems, INC
      Written by XiangMingZhu WeiZhou MinPeng YanWang

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
   OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
#ifndef OPG_CELT_H
#define OPG_CELT_H

#include <stdint.h>
#include <math.h>

#ifdef __CUDACC__
#define OPG_FN __host__ __device__ inline
/* Functions that take the range decoder by pointer and are called once: inlining them lets the compiler keep the decoder's
   state in registers instead of thread-local memory, and specialise each caller (parse only, reconstruction, decode
   program). Left to nvcc's heuristics, a large one can become a real call, which also costs registers. */
#define OPG_FN_INLINE __host__ __device__ __forceinline__
#define OPG_ALIGN16 __align__(16)
#else
#define OPG_FN static inline
#define OPG_FN_INLINE static inline
#define OPG_ALIGN16 alignas(16)
#endif

#include "opg_tables.h"

#define OPG_BITRES 3
#define OPG_NBANDS 21
#define OPG_MAXN 960               /* samples per channel in a 20 ms frame */
#define OPG_OVERLAP 120
#define OPG_SPREAD_NONE 0
#define OPG_SPREAD_NORMAL 2
#define OPG_SPREAD_AGGRESSIVE 3
#define OPG_MAX_FINE_BITS 8
#define OPG_FINE_OFFSET 21
#define OPG_QTHETA_OFFSET 4
#define OPG_QTHETA_OFFSET_TWOPHASE 16
#define OPG_ALLOC_STEPS 6
#define OPG_NB_ALLOC_VECTORS 11

#define OPG_IMIN(a, b) ((a) < (b) ? (a) : (b))
#define OPG_IMAX(a, b) ((a) > (b) ? (a) : (b))

/* Frame flags (bits 16-22 of the frame's meta word) */
#define OPG_F_SILENCE 1
#define OPG_F_TRANSIENT 2
#define OPG_F_INTRA 4
#define OPG_F_PF 8
#define OPG_F_ANTI_COLLAPSE 16
#define OPG_F_ERROR 32             /* the range decoder flagged an error, or the frame read past its end */
#define OPG_F_PROG_OVERFLOW 64     /* the frame's decode program did not fit: stage 3 parses the frame again */

/* The parse of one frame yields three things for the other stages:
     its final range (libopus OPUS_GET_FINAL_RANGE), which is the next frame's noise seed;
     a meta word: post-filter period (bits 0-9), gain index (10-12), tapset (13-14), flags (16-22), and the records of
     the frame's decode program (23-31) when one is written;
     an energy record. */
#define OPG_META_PITCH(m) ((int)((m) & 1023))
#define OPG_META_QG(m) ((int)(((m) >> 10) & 7))
#define OPG_META_TAPSET(m) ((int)(((m) >> 13) & 3))
#define OPG_META_FLAGS(m) ((int)(((m) >> 16) & 127))
#define OPG_META_PROG_RECORDS(m) ((int)((m) >> 23))

/* Energy symbols of one band and channel of a frame. The band energy is the recurrence
   E = ((coef * max(-9, E_prev) + prev) + q) + fine + fin  (see opg_stage_energy). */
struct OPG_ALIGN16 opg_erec4 {
   float q;       /* coarse energy symbol */
   float prev;    /* the within-frame prediction term (a function of the lower bands' q) */
   float fine;    /* fine energy offset (0 where none was coded) */
   float fin;     /* final-pass energy offset (0 where none was coded) */
};

/* A frame's energy symbols, [band][channel]. The parse writes a band's channels as 16-byte stores as it decodes their
   coarse symbols (fine and fin 0 until decoded), and stage 2, a thread per band, loads them the same way, neighbouring
   bands' threads at neighbouring addresses. Every entry is written: 0 for the bands from the frame's end band on and for
   the second channel of a mono frame. */
struct opg_erec {
   opg_erec4 v[OPG_NBANDS][2];
};

/* One CELT frame of a batch, as the kernels see it. */
struct opg_frame {
   uint32_t off;    /* first byte of the frame in the packet byte buffer */
   uint16_t len;    /* bytes; 0 marks a frame of a song that does not take the GPU path */
   uint8_t LM;      /* 0..3: 2.5, 5, 10, 20 ms */
   uint8_t cfg;     /* bit 0: channels coded - 1; bits 1-2: bandwidth (0 NB, 1 WB, 2 SWB, 3 FB) */
   uint32_t song;   /* index of the song in the batch */
   uint32_t pos;    /* first output sample of the frame within its song */
};

OPG_FN int opg_frame_channels(const opg_frame *f) { return (f->cfg & 1) + 1; }

/* The first band the frame does not code: 13, 17, 19 or 21 for NB, WB, SWB, FB (opus_decode_frame's endband). */
OPG_FN int opg_frame_end_band(const opg_frame *f) {
   int bw = (f->cfg >> 1) & 3;
   return bw == 0 ? 13 : (bw == 1 ? 17 : (bw == 2 ? 19 : 21));
}

/* ------------------------------------------------------------------------------------------------------------------------
   Range decoder (celt/entdec.c, celt/entcode.c)
   ------------------------------------------------------------------------------------------------------------------------ */

OPG_FN int opg_ilog(uint32_t v) {
#ifdef __CUDA_ARCH__
   return 32 - __clz((int)v);
#else
   return v ? 32 - __builtin_clz(v) : 0;
#endif
}

OPG_FN int opg_popc(uint32_t v) {
#ifdef __CUDA_ARCH__
   return __popc(v);
#else
   return __builtin_popcount(v);
#endif
}

OPG_FN uint32_t opg_f2u(float f) {
   union {
      float f;
      uint32_t u;
   } x;
   x.f = f;
   return x.u;
}

OPG_FN float opg_u2f(uint32_t u) {
   union {
      float f;
      uint32_t u;
   } x;
   x.u = u;
   return x.f;
}

struct opg_ec {
   const uint8_t *buf;
   uint32_t storage;
   uint32_t end_offs;
   uint32_t end_window;
   int nend_bits;
   int nbits_total;
   uint32_t offs;
   uint32_t rng;
   uint32_t val;
   uint32_t ext;
   int rem;
   int error;
};

OPG_FN int opg_ec_read_byte(opg_ec *d) { return d->offs < d->storage ? d->buf[d->offs++] : 0; }

OPG_FN int opg_ec_read_byte_from_end(opg_ec *d) { return d->end_offs < d->storage ? d->buf[d->storage - ++(d->end_offs)] : 0; }

OPG_FN void opg_ec_dec_normalize(opg_ec *d) {
   while (d->rng <= 0x800000u) {
      int sym;
      d->nbits_total += 8;
      d->rng <<= 8;
      sym = d->rem;
      d->rem = opg_ec_read_byte(d);
      sym = (sym << 8 | d->rem) >> 1;
      d->val = ((d->val << 8) + (0xFFu & ~(uint32_t)sym)) & 0x7FFFFFFFu;
   }
}

OPG_FN void opg_ec_dec_init(opg_ec *d, const uint8_t *buf, uint32_t storage) {
   d->buf = buf;
   d->storage = storage;
   d->end_offs = 0;
   d->end_window = 0;
   d->nend_bits = 0;
   d->nbits_total = 9;
   d->offs = 0;
   d->rng = 128;
   d->rem = opg_ec_read_byte(d);
   d->val = d->rng - 1 - (uint32_t)(d->rem >> 1);
   d->ext = 0;
   d->error = 0;
   opg_ec_dec_normalize(d);
}

OPG_FN unsigned opg_ec_decode(opg_ec *d, unsigned ft) {
   unsigned s;
   d->ext = d->rng / ft;
   s = (unsigned)(d->val / d->ext);
   return ft - OPG_IMIN(s + 1, ft);
}

OPG_FN unsigned opg_ec_decode_bin(opg_ec *d, unsigned bits) {
   unsigned s;
   d->ext = d->rng >> bits;
   s = (unsigned)(d->val / d->ext);
   return (1U << bits) - OPG_IMIN(s + 1U, 1U << bits);
}

OPG_FN void opg_ec_dec_update(opg_ec *d, unsigned fl, unsigned fh, unsigned ft) {
   uint32_t s = d->ext * (ft - fh);
   d->val -= s;
   d->rng = fl > 0 ? d->ext * (fh - fl) : d->rng - s;
   opg_ec_dec_normalize(d);
}

OPG_FN int opg_ec_dec_bit_logp(opg_ec *d, unsigned logp) {
   uint32_t r = d->rng, v = d->val, s = r >> logp;
   int ret = v < s;
   if (!ret) d->val = v - s;
   d->rng = ret ? s : r - s;
   opg_ec_dec_normalize(d);
   return ret;
}

OPG_FN int opg_ec_dec_icdf(opg_ec *d, const uint8_t *icdf, unsigned ftb) {
   uint32_t s = d->rng, v = d->val, r = s >> ftb, t;
   int ret = -1;
   do {
      t = s;
      s = r * icdf[++ret];
   } while (v < s);
   d->val = v - s;
   d->rng = t - s;
   opg_ec_dec_normalize(d);
   return ret;
}

OPG_FN uint32_t opg_ec_dec_bits(opg_ec *d, unsigned bits) {
   uint32_t window = d->end_window;
   int available = d->nend_bits;
   uint32_t ret;
   if ((unsigned)available < bits) {
      do {
         window |= (uint32_t)opg_ec_read_byte_from_end(d) << available;
         available += 8;
      } while (available <= 32 - 8);
   }
   ret = window & (((uint32_t)1 << bits) - 1U);
   window >>= bits;
   available -= bits;
   d->end_window = window;
   d->nend_bits = available;
   d->nbits_total += bits;
   return ret;
}

OPG_FN uint32_t opg_ec_dec_uint(opg_ec *d, uint32_t ft_) {
   unsigned ft, s;
   int ftb;
   ft_--;
   ftb = opg_ilog(ft_);
   if (ftb > 8) {
      uint32_t t;
      ftb -= 8;
      ft = (unsigned)(ft_ >> ftb) + 1;
      s = opg_ec_decode(d, ft);
      opg_ec_dec_update(d, s, s + 1, ft);
      t = (uint32_t)s << ftb | opg_ec_dec_bits(d, ftb);
      if (t <= ft_) return t;
      d->error = 1;
      return ft_;
   } else {
      ft_++;
      s = opg_ec_decode(d, (unsigned)ft_);
      opg_ec_dec_update(d, s, s + 1, (unsigned)ft_);
      return s;
   }
}

OPG_FN int opg_ec_tell(const opg_ec *d) { return d->nbits_total - opg_ilog(d->rng); }

/* Device code only: the decoder's state passed through volatile copies. nvcc (CUDA 12.2 and 12.6, -O3) has built parse
   kernels whose finalise pass, after the band decode, worked from a stale bit count (wrong final fine energies, the final
   range still right), depending on how the band decode was inlined: three unrelated changes did it (a band function left
   out of line, a double-precision cosine compiled in, the band-group program layout), and with this at the end of the
   band decode all three are exact. The CPU builds, also under UBSan and ASan, are exact either way. */
OPG_FN_INLINE void opg_ec_settle(opg_ec *d) {
#ifdef __CUDA_ARCH__
   volatile int nbits = d->nbits_total, nend = d->nend_bits, err = d->error;
   volatile uint32_t rng = d->rng, window = d->end_window, eoffs = d->end_offs;
   d->nbits_total = nbits;
   d->nend_bits = nend;
   d->error = err;
   d->rng = rng;
   d->end_window = window;
   d->end_offs = eoffs;
#else
   (void)d;
#endif
}

OPG_FN uint32_t opg_ec_tell_frac(const opg_ec *d) {
   static const unsigned correction[8] = {35733, 38967, 42495, 46340, 50535, 55109, 60097, 65535};
   uint32_t nbits = (uint32_t)d->nbits_total << OPG_BITRES;
   int l = opg_ilog(d->rng);
   uint32_t r = d->rng >> (l - 16);
   unsigned b = (r >> 12) - 8;
   b += r > correction[b];
   l = (l << 3) + b;
   return nbits - l;
}

/* celt/laplace.c */
OPG_FN int opg_ec_laplace_decode(opg_ec *d, unsigned fs, int decay) {
   int val = 0;
   unsigned fl, fm;
   fm = opg_ec_decode_bin(d, 15);
   fl = 0;
   if (fm >= fs) {
      val++;
      fl = fs;
      fs = ((32768 - 32 - fs) * (int32_t)(16384 - decay) >> 15) + 1;
      while (fs > 1 && fm >= fl + 2 * fs) {
         fs *= 2;
         fl += fs;
         fs = ((fs - 2) * (int32_t)decay) >> 15;
         fs += 1;
         val++;
      }
      if (fs <= 1) {
         int di = (fm - fl) >> 1;
         val += di;
         fl += 2 * di;
      }
      if (fm < fl + fs)
         val = -val;
      else
         fl += fs;
   }
   opg_ec_dec_update(d, fl, OPG_IMIN(fl + fs, 32768), 32768);
   return val;
}

/* ------------------------------------------------------------------------------------------------------------------------
   Integer helpers that steer the parse (celt/bands.c, celt/mathops.c, celt/rate.h)
   ------------------------------------------------------------------------------------------------------------------------ */

#define OPG_FRAC_MUL16(a, b) ((16384 + ((int32_t)(int16_t)(a) * (int16_t)(b))) >> 15)

OPG_FN uint32_t opg_lcg_rand(uint32_t seed) { return 1664525u * seed + 1013904223u; }

OPG_FN int16_t opg_bitexact_cos(int16_t x) {
   int32_t tmp;
   int16_t x2;
   tmp = (4096 + ((int32_t)(x) * (x))) >> 13;
   x2 = (int16_t)tmp;
   x2 = (int16_t)((32767 - x2) + OPG_FRAC_MUL16(x2, (-7651 + OPG_FRAC_MUL16(x2, (8277 + OPG_FRAC_MUL16(-626, x2))))));
   return (int16_t)(1 + x2);
}

OPG_FN int opg_bitexact_log2tan(int isin, int icos) {
   int lc = opg_ilog((uint32_t)icos);
   int ls = opg_ilog((uint32_t)isin);
   icos <<= 15 - lc;
   isin <<= 15 - ls;
   return (ls - lc) * (1 << 11) + OPG_FRAC_MUL16(isin, OPG_FRAC_MUL16(isin, -2597) + 7932)
          - OPG_FRAC_MUL16(icos, OPG_FRAC_MUL16(icos, -2597) + 7932);
}

OPG_FN unsigned opg_isqrt32(uint32_t val) {
   unsigned b, g = 0;
   int bshift = (opg_ilog(val) - 1) >> 1;
   b = 1U << bshift;
   do {
      uint32_t t = (((uint32_t)g << 1) + b) << bshift;
      if (t <= val) {
         g += b;
         val -= t;
      }
      b >>= 1;
      bshift--;
   } while (bshift >= 0);
   return g;
}

OPG_FN int opg_get_pulses(int i) { return i < 8 ? i : (8 + (i & 7)) << ((i >> 3) - 1); }

OPG_FN const uint8_t *opg_pulse_cache(int band, int LM) { return OPG_CACHE_BITS50 + OPG_CACHE_INDEX50[(LM + 1) * OPG_NBANDS + band]; }

OPG_FN int opg_bits2pulses(int band, int LM, int bits) {
   int i, lo, hi;
   const uint8_t *cache = opg_pulse_cache(band, LM);
   lo = 0;
   hi = cache[0];
   bits--;
   for (i = 0; i < 6; i++) {
      int mid = (lo + hi + 1) >> 1;
      if ((int)cache[mid] >= bits)
         hi = mid;
      else
         lo = mid;
   }
   if (bits - (lo == 0 ? -1 : (int)cache[lo]) <= (int)cache[hi] - bits)
      return lo;
   else
      return hi;
}

OPG_FN int opg_pulses2bits(int band, int LM, int pulses) {
   const uint8_t *cache = opg_pulse_cache(band, LM);
   return pulses == 0 ? 0 : cache[pulses] + 1;
}

/* celt/cwrs.c: U(N,K) row offsets of the default build's table */
OPG_FN const uint32_t *opg_pvq_u_row(int n) {
   static const int16_t off[15] = {0, 176, 351, 525, 698, 870, 1041, 1131, 1178, 1207, 1226, 1240, 1248, 1254, 1257};
   return OPG_PVQ_U_DATA + off[n];
}

#define OPG_PVQ_U(n, k) (opg_pvq_u_row(OPG_IMIN(n, k))[OPG_IMAX(n, k)])
#define OPG_PVQ_V(n, k) (OPG_PVQ_U(n, k) + OPG_PVQ_U(n, (k) + 1))

/* cwrsi: the pulse vector of PVQ index i, position by position, handed to a sink. Two sinks: opg_pulse_store writes the
   pulses as floats (they are small integers) to y[0], y[ws], y[2 ws], ... and sums their energy; opg_pulse_blocks only
   notes which blocks of N0 positions hold a pulse (the collapse mask). */
struct opg_pulse_store {
   float *y;
   int ws;
   float yy;
};

OPG_FN_INLINE void opg_pulse_put(opg_pulse_store *o, int16_t val) {
   *o->y = (float)val;
   o->y += o->ws;
   o->yy = o->yy + (float)val * (float)val;
}

OPG_FN_INLINE void opg_pulse_zero(opg_pulse_store *o) {
   *o->y = 0;
   o->y += o->ws;
}

OPG_FN_INLINE int opg_pulse_more(const opg_pulse_store *, int) { return 1; }

struct opg_pulse_blocks {
   int j, N0;
   unsigned mask, full;
};

OPG_FN_INLINE void opg_pulse_put(opg_pulse_blocks *o, int16_t val) {
   if (val) o->mask |= 1u << (o->j / o->N0);
   o->j++;
}

OPG_FN_INLINE void opg_pulse_zero(opg_pulse_blocks *o) { o->j++; }

/* the mask is known once no pulses are left (k == 0: the rest are zeros) or every block has one */
OPG_FN_INLINE int opg_pulse_more(const opg_pulse_blocks *o, int k) { return k > 0 && o->mask != o->full; }

template <class Sink> OPG_FN_INLINE void opg_cwrsi_run(int n, int k, uint32_t i, Sink *o) {
   uint32_t p;
   int s, k0;
   int16_t val;
   while (n > 2) {
      uint32_t q;
      if (!opg_pulse_more(o, k)) return;
      if (k >= n) {
         const uint32_t *row = opg_pvq_u_row(n);
         p = row[k + 1];
         s = -(i >= p);
         i -= p & s;
         k0 = k;
         q = row[n];
         if (q > i) {
            k = n;
            do p = opg_pvq_u_row(--k)[n];
            while (p > i);
         } else
            for (p = row[k]; p > i; p = row[k]) k--;
         i -= p;
         val = (int16_t)((k0 - k + s) ^ s);
         opg_pulse_put(o, val);
      } else {
         p = opg_pvq_u_row(k)[n];
         q = opg_pvq_u_row(k + 1)[n];
         if (p <= i && i < q) {
            i -= p;
            opg_pulse_zero(o);
         } else {
            s = -(i >= q);
            i -= q & s;
            k0 = k;
            do p = opg_pvq_u_row(--k)[n];
            while (p > i);
            i -= p;
            val = (int16_t)((k0 - k + s) ^ s);
            opg_pulse_put(o, val);
         }
      }
      n--;
   }
   p = 2 * k + 1;
   s = -(i >= p);
   i -= p & s;
   k0 = k;
   k = (i + 1) >> 1;
   if (k) i -= 2 * k - 1;
   val = (int16_t)((k0 - k + s) ^ s);
   opg_pulse_put(o, val);
   if (!opg_pulse_more(o, k)) return;
   s = -(int)i;
   val = (int16_t)((k + s) ^ s);
   opg_pulse_put(o, val);
}

/* The pulses written to y[0], y[ws], ...; returns their energy. */
OPG_FN float opg_cwrsi(int n, int k, uint32_t i, float *y, int ws) {
   opg_pulse_store o;
   o.y = y;
   o.ws = ws;
   o.yy = 0;
   opg_cwrsi_run(n, k, i, &o);
   return o.yy;
}

/* Bit b set when block b (positions b N0 .. b N0 + N0 - 1) holds a pulse. */
OPG_FN unsigned opg_cwrsi_blocks(int n, int k, uint32_t i, int N0) {
   opg_pulse_blocks o;
   o.j = 0;
   o.N0 = N0;
   o.mask = 0;
   o.full = (1u << (n / N0)) - 1;
   opg_cwrsi_run(n, k, i, &o);
   return o.mask;
}

/* ------------------------------------------------------------------------------------------------------------------------
   Float helpers (celt/mathops.h with FLOAT_APPROX, celt/vq.c, celt/bands.c)
   ------------------------------------------------------------------------------------------------------------------------ */

OPG_FN float opg_exp2(float x) {
   int32_t integer;
   float frac;
   union {
      float f;
      uint32_t i;
   } res;
   integer = (int32_t)floorf(x);
   if (integer < -50) return 0;
   frac = x - integer;
   res.f = 9.999999403953552246093750000000e-01f
           + frac * (6.931530833244323730468750000000e-01f
                     + frac * (2.401536107063293457031250000000e-01f
                               + frac * (5.582631751894950866699218750000e-02f
                                         + frac * (8.989339694380760192871093750000e-03f
                                                   + frac * (1.877576694823801517486572265625e-03f)))));
   res.i = (uint32_t)((int32_t)res.i + (int32_t)((uint32_t)integer << 23)) & 0x7fffffff;
   return res.f;
}

/* The band reconstruction works on a small per-thread workspace whose arrays may be interleaved with other threads'
   (CUDA shared memory, one bank per thread): element j of such an array is at [j * ws]. The helpers below take the stride
   of each array they touch; ws is 1 for an ordinary array. */

/* celt_inner_prod as the x86 reference build computes it (celt/x86/pitch_sse.c: four partial sums, then the tail). */
OPG_FN float opg_inner_prod(const float *x, int sx, const float *y, int sy, int N) {
   int i;
   float s0 = 0, s1 = 0, s2 = 0, s3 = 0, xy;
   for (i = 0; i < N - 3; i += 4) {
      s0 = s0 + x[i * sx] * y[i * sy];
      s1 = s1 + x[(i + 1) * sx] * y[(i + 1) * sy];
      s2 = s2 + x[(i + 2) * sx] * y[(i + 2) * sy];
      s3 = s3 + x[(i + 3) * sx] * y[(i + 3) * sy];
   }
   s0 = s0 + s2;
   s1 = s1 + s3;
   xy = s0 + s1;
   for (; i < N; i++) xy = xy + x[i * sx] * y[i * sy];
   return xy;
}

OPG_FN void opg_renormalise_vector(float *X, int ws, int N, float gain) {
   int i;
   float E = 1e-15f + opg_inner_prod(X, ws, X, ws, N);
   float g = (1.f / sqrtf(E)) * gain;
   for (i = 0; i < N; i++) X[i * ws] = g * X[i * ws];
}

/* exp_rotation1. Each sweep rotates the pairs (i, i + stride) in order, and a step reads the element the step stride before
   it wrote: the sweep is stride independent chains (i mod stride). Here each chain is walked on its own with that element
   carried in a register, instead of being stored and loaded back; every element gets the same operations on the same
   values in the same order as in libopus's loop. */
OPG_FN void opg_exp_rotation1(float *X, int ws, int len, int stride, float c, float s) {
   const float ms = -s;
   int r, i;
   for (r = 0; r < stride && r < len - stride; r++) {      /* forward: X[i + stride] is carried to the next step */
      float x1 = X[r * ws];
      for (i = r; i < len - stride; i += stride) {
         float x2 = X[(i + stride) * ws];
         X[i * ws] = c * x1 + ms * x2;
         x1 = c * x2 + s * x1;
      }
      X[i * ws] = x1;
   }
   const int top = len - 2 * stride - 1;
   for (r = 0; r < stride && r <= top; r++) {              /* backward: X[i] is carried to the step below */
      i = top - (top - r) % stride;
      float x2 = X[(i + stride) * ws];
      for (; i >= 0; i -= stride) {
         float x1 = X[i * ws];
         X[(i + stride) * ws] = c * x2 + s * x1;
         x2 = c * x1 + ms * x2;
      }
      X[(i + stride) * ws] = x2;
   }
}

/* The rotation angle of exp_rotation depends only on (spread, len, K), and libopus takes its cosine and sine in double
   precision. A table of all the pairs (filled on the host by opg_rot_fill, so with the host's libm, the one a reference
   libopus on the same machine uses) replaces ~150 double-precision cosines per frame. */
#define OPG_ROT_LEN 177
#define OPG_ROT_K 89
#define OPG_ROT_FLOATS (3 * OPG_ROT_LEN * OPG_ROT_K * 2)

OPG_FN void opg_rot_cs(int len, int K, int spread, float *c, float *s) {
   static const int SPREAD_FACTOR[3] = {15, 10, 5};
   int factor = SPREAD_FACTOR[spread - 1];
   float gain = (float)len / (float)(len + factor * K);
   float theta = .5f * (gain * gain);
   *c = (float)cos((.5f * 3.1415926535897931) * theta);
   *s = (float)cos((.5f * 3.1415926535897931) * (1.0f - theta));
}

OPG_FN void opg_rot_fill(float *rot) {
   int spread, len, K;
   for (spread = 1; spread <= 3; spread++)
      for (len = 1; len < OPG_ROT_LEN; len++)
         for (K = 0; K < OPG_ROT_K; K++) {
            float *e = rot + (((spread - 1) * OPG_ROT_LEN + len) * OPG_ROT_K + K) * 2;
            opg_rot_cs(len, K, spread, e, e + 1);
         }
}

/* exp_rotation with dir == -1 (the decoder's direction). rot is the table above, or 0 to compute the angle here. */
OPG_FN_INLINE void opg_exp_rotation(float *X, int ws, int len, int stride, int K, int spread, const float *rot) {
   int i, stride2 = 0;
   float c, s;
   if (2 * K >= len || spread == OPG_SPREAD_NONE) return;
#ifdef __CUDA_ARCH__
   /* Device code always has the table (Runner::alloc refuses to run without it), so no double-precision cosine is
      compiled for the device; a trap in place of the fallback costs stage 3 a third more registers. */
   {
      const float *e = rot + (((spread - 1) * OPG_ROT_LEN + len) * OPG_ROT_K + K) * 2;
      c = e[0];
      s = e[1];
   }
#else
   if (rot) {
      const float *e = rot + (((spread - 1) * OPG_ROT_LEN + len) * OPG_ROT_K + K) * 2;
      c = e[0];
      s = e[1];
   } else {
      opg_rot_cs(len, K, spread, &c, &s);
   }
#endif
   if (len >= 8 * stride) {
      stride2 = 1;
      while ((stride2 * stride2 + stride2) * stride + (stride >> 2) < len) stride2++;
   }
   len = len / stride;
   for (i = 0; i < stride; i++) {
      if (stride2) opg_exp_rotation1(X + i * len * ws, ws, len, stride2, s, c);
      opg_exp_rotation1(X + i * len * ws, ws, len, 1, c, s);
   }
}

OPG_FN void opg_haar1(float *X, int ws, int N0, int stride) {
   int i, j;
   N0 >>= 1;
   for (i = 0; i < stride; i++)
      for (j = 0; j < N0; j++) {
         float tmp1 = .70710678f * X[(stride * 2 * j + i) * ws];
         float tmp2 = .70710678f * X[(stride * (2 * j + 1) + i) * ws];
         X[(stride * 2 * j + i) * ws] = tmp1 + tmp2;
         X[(stride * (2 * j + 1) + i) * ws] = tmp1 - tmp2;
      }
}

OPG_FN const int *opg_ordery(int stride) {
   static const int ordery_table[30] = {
       1, 0, 3, 0, 2, 1, 7, 0, 4, 3, 6, 1, 5, 2, 15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5,
   };
   return ordery_table + stride - 2;
}

/* tmp is scratch of N0 * stride elements with its own stride tws */
OPG_FN void opg_deinterleave_hadamard(float *X, int ws, float *tmp, int tws, int N0, int stride, int hadamard) {
   int i, j, N = N0 * stride;
   if (hadamard) {
      const int *ordery = opg_ordery(stride);
      for (i = 0; i < stride; i++)
         for (j = 0; j < N0; j++) tmp[(ordery[i] * N0 + j) * tws] = X[(j * stride + i) * ws];
   } else {
      for (i = 0; i < stride; i++)
         for (j = 0; j < N0; j++) tmp[(i * N0 + j) * tws] = X[(j * stride + i) * ws];
   }
   for (i = 0; i < N; i++) X[i * ws] = tmp[i * tws];
}

OPG_FN void opg_interleave_hadamard(float *X, int ws, float *tmp, int tws, int N0, int stride, int hadamard) {
   int i, j, N = N0 * stride;
   if (hadamard) {
      const int *ordery = opg_ordery(stride);
      for (i = 0; i < stride; i++)
         for (j = 0; j < N0; j++) tmp[(j * stride + i) * tws] = X[(ordery[i] * N0 + j) * ws];
   } else {
      for (i = 0; i < stride; i++)
         for (j = 0; j < N0; j++) tmp[(j * stride + i) * tws] = X[(i * N0 + j) * ws];
   }
   for (i = 0; i < N; i++) X[i * ws] = tmp[i * tws];
}

OPG_FN void opg_stereo_merge(float *X, float *Y, int ws, float mid, int N) {
   int j;
   float xp, side, El, Er, lgain, rgain;
   xp = opg_inner_prod(Y, ws, X, ws, N);
   side = opg_inner_prod(Y, ws, Y, ws, N);
   xp = mid * xp;
   El = mid * mid + side - 2 * xp;
   Er = mid * mid + side + 2 * xp;
   if (Er < 6e-4f || El < 6e-4f) {
      for (j = 0; j < N; j++) Y[j * ws] = X[j * ws];
      return;
   }
   lgain = 1.f / sqrtf(El);
   rgain = 1.f / sqrtf(Er);
   for (j = 0; j < N; j++) {
      float l = mid * X[j * ws];
      float r = Y[j * ws];
      X[j * ws] = lgain * (l - r);
      Y[j * ws] = rgain * (l + r);
   }
}

/* ------------------------------------------------------------------------------------------------------------------------
   Decode program (written by the parse, run by stage 3: opg_stage_bands_prog in opg_stages.h)
   ------------------------------------------------------------------------------------------------------------------------ */

/* While it parses a frame, stage 1 can also write the frame's decode program: everything the reconstruction of the bands
   takes from the bitstream, with every decision of quant_all_bands already made (the partition tree, the pulses of every
   leaf as its PVQ index, which leaves are zero, noise or folded, the collapse masks, how many noise values each leaf draws
   before it). Stage 3 then reconstructs the bands without a range decoder.

   The program is kept where the frame's MDCT coefficients will go (its N samples in each channel's lane), which nothing
   uses between stage 1 and the end of the frame's stage 3, so it takes no memory of its own: 480 records for a stereo
   20 ms frame. The records of the first channel's region and then the second's (a mono stream has one) are numbered as
   one array:
     0                   the header
     1 .. end            one per band
     end + 1 ..          the leaves with pulses, in decode order
     .. last             the other leaves, in decode order downward from the last record
   A frame whose program does not fit is marked in its meta word (OPG_F_PROG_OVERFLOW) and stage 3 parses it again.

   Stage 3 reconstructs a 20 ms frame's bands in two groups, 0 .. OPG_GROUP_BAND - 1 and the rest, and writes each group
   out before the next (its workspace holds one group). The first group's output then covers records the second group
   still reads, so such a "split" frame has two arrays of records: one for the header and the first group, in the part of
   each channel's region that the first group's output covers, and one for the second group, in the rest. The second
   array holds the second group's band records (from 0) and leaves the same way. */
#define OPG_GROUP_BAND 19

OPG_FN int opg_prog_split(int LM, int end) { return LM == 3 && end > OPG_GROUP_BAND; }

struct OPG_ALIGN16 opg_rec4 {
   uint32_t a, b, c, d;
};

/* header: a = leaves with pulses | other leaves << 16 (the first group's for a split frame); b = end | C << 8 | LM << 16 |
           B << 24; c = spread | flags << 8; d = the second group's leaves with pulses | other leaves << 16 */
#define OPG_PROG_AC 1               /* anti-collapse is on */
#define OPG_PROG_SILENCE 2

/* band: a = effective lowband + 1 (0: none) | other leaves of the band's first quant_band call << 16 | of its second << 24;
         b = flags (below) | collapse mask of channel 0 << 16 | of channel 1 << 24; c = imid | iside << 16;
         d = anti-collapse depth | noise values drawn before the band's anti-collapse << 16 */
#define OPG_BAND_TF(b) ((int)((b) & 7) - 4)   /* tf_change + 4 in bits 0-2 */
#define OPG_BAND_DUAL 8             /* dual stereo: X and Y coded separately */
#define OPG_BAND_DUAL_AVG 16        /* dual stereo ends at this band: the two folding buffers are averaged first */
#define OPG_BAND_INV 32             /* stereo: the side is inverted */
#define OPG_BAND_N2C 64             /* stereo with N == 2: the mid is decoded into Y */
#define OPG_BAND_N2SIGN 128         /* stereo with N == 2: the side's sign bit */
#define OPG_BAND_N1SX 256           /* N == 1: X[0] is -1 */
#define OPG_BAND_N1SY 512           /* N == 1: Y[0] is -1 */
#define OPG_BAND_SIDE_FIRST 1024    /* stereo: the side was decoded before the mid */

/* leaf: a = offset in the band | N << 8 | B << 16 | kind << 24 | channel << 26 | band << 27 (B reaches 16: a transient
         20 ms frame's time-divided band);
         b = K for a leaf with pulses, else the noise values drawn in the frame before it; c = PVQ index; d = gain */
#define OPG_LEAF_ZERO 0
#define OPG_LEAF_NOISE 1
#define OPG_LEAF_FOLD 2
#define OPG_LEAF_PULSE 3

/* the program's two regions as one array of records */
struct opg_prog_at {
   opg_rec4 *lo, *hi;   /* hi is 0 for one region */
   int cap_lo, cap;     /* records in the first region, in both */
};

OPG_FN opg_rec4 *opg_prog_rec(const opg_prog_at *a, int k) { return k < a->cap_lo ? a->lo + k : a->hi + (k - a->cap_lo); }

struct opg_prog_w {
   int on;                 /* the frame's program is written; the rest is set only then */
   opg_prog_at at[2];      /* the record arrays (at[1] only for a split frame) */
   int split, end;
   int n_pulse, n_other;   /* leaves of each kind, both groups (counted on past an overflow) */
   int g_pulse0, g_pulse1, g_other0, g_other1;   /* each group's leaves of each kind (scalars: no indexed local memory) */
   int overflow;
   uint32_t draws;         /* noise values drawn so far in the frame */
};

/* where a group's leaves with pulses start: after the header and the band records in its array */
OPG_FN int opg_prog_first_leaf(int split, int end, int g) { return g ? end - OPG_GROUP_BAND : 1 + (split ? OPG_GROUP_BAND : end); }

OPG_FN opg_rec4 *opg_prog_band(const opg_prog_w *w, int band) {
   return w->split && band >= OPG_GROUP_BAND ? w->at[1].lo + (band - OPG_GROUP_BAND) : w->at[0].lo + 1 + band;
}

OPG_FN void opg_prog_leaf(opg_prog_w *w, int kind, int off, int N, int B, int ch, int band, uint32_t kd, uint32_t idx,
                          float gain) {
   opg_rec4 r;
   const int pulse = kind == OPG_LEAF_PULSE, g = w->split && band >= OPG_GROUP_BAND;
   const int first = opg_prog_first_leaf(w->split, w->end, g);
   const int gp = g ? w->g_pulse1 : w->g_pulse0, go = g ? w->g_other1 : w->g_other0;
   const opg_prog_at at = g ? w->at[1] : w->at[0];      /* by value: no indexing at run time */
   if (first + gp + go >= at.cap) w->overflow = 1;
   if (!w->overflow) {
      r.a = (uint32_t)off | (uint32_t)N << 8 | (uint32_t)B << 16 | (uint32_t)kind << 24 | (uint32_t)ch << 26 | (uint32_t)band << 27;
      r.b = kd;
      r.c = idx;
      r.d = opg_f2u(gain);
      *opg_prog_rec(&at, pulse ? first + gp : at.cap - 1 - go) = r;
   }
   if (pulse) {
      w->n_pulse++;
      if (g)
         w->g_pulse1++;
      else
         w->g_pulse0++;
   } else {
      w->n_other++;
      if (g)
         w->g_other1++;
      else
         w->g_other0++;
   }
}

/* ------------------------------------------------------------------------------------------------------------------------
   Band decode (celt/bands.c: compute_theta, quant_partition, quant_band, quant_band_stereo, quant_all_bands)
   ------------------------------------------------------------------------------------------------------------------------ */

struct opg_band_ctx {
   opg_ec *ec;
   int resynth;
   int i;
   int intensity;
   int spread;
   int tf_change;
   int disable_inv;
   int32_t remaining_bits;
   uint32_t seed;
   const float *rot;
   /* The workspace (resynth only). X and Y of the band being decoded are passed around as pointers into it; S is its third
      array: a partition's pulse vector, the folding source once a partition asks for it, and scratch. */
   int ws;                 /* stride of the workspace arrays */
   float *S;               /* 176 elements, stride ws */
   float *tmp1;            /* 176 contiguous floats of scratch */
   float *norm;            /* libopus's norm: the folding buffer, two halves (resynth only). Folding sources and the
                              scaled copies of decoded bands are passed around as offsets into it, -1 for none. */
   /* The folding source of the band being decoded: libopus transforms a copy of it on entry to quant_band; here the copy is
      made and transformed only when a partition without pulses needs it (opg_lowband_prepare). */
   const float *lb_src;    /* contiguous, or 0 when the band has none (resynth only) */
   int lb_on;              /* the current quant_band call has a folding source */
   int lb_ready, lb_N, lb_recombine, lb_B, lb_NB, lb_tf, lb_long;
   /* Writing the decode program */
   int prog;               /* the program is written (pw is the writer); else pw is not used */
   opg_prog_w *pw;
   int ch;                 /* the workspace the current quant_band call decodes into: 0 X, 1 Y */
   uint32_t rb_flags;      /* the band record being built */
   int rb_imid, rb_iside, rb_calls, rb_other0, rb_other1;   /* scalars: no indexed local memory */
};

struct opg_split_ctx {
   int inv, imid, iside, delta, itheta, qalloc;
};

OPG_FN int opg_compute_qn(int N, int b, int offset, int pulse_cap, int stereo) {
   static const int16_t exp2_table8[8] = {16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048};
   int qn, qb;
   int N2 = 2 * N - 1;
   if (stereo && N == 2) N2--;
   qb = (b + N2 * offset) / N2;
   qb = OPG_IMIN(b - pulse_cap - (4 << OPG_BITRES), qb);
   qb = OPG_IMIN(8 << OPG_BITRES, qb);
   if (qb < (1 << OPG_BITRES >> 1)) {
      qn = 1;
   } else {
      qn = exp2_table8[qb & 0x7] >> (14 - (qb >> OPG_BITRES));
      qn = (qn + 1) >> 1 << 1;
   }
   return qn;
}

OPG_FN void opg_compute_theta(opg_band_ctx *ctx, opg_split_ctx *sctx, int N, int *b, int B, int B0, int LM, int stereo,
                              int *fill) {
   int qn, itheta = 0, delta, imid, iside, qalloc, pulse_cap, offset, inv = 0;
   int32_t tell;
   opg_ec *ec = ctx->ec;
   int i = ctx->i;

   pulse_cap = OPG_LOGN400[i] + LM * (1 << OPG_BITRES);
   offset = (pulse_cap >> 1) - (stereo && N == 2 ? OPG_QTHETA_OFFSET_TWOPHASE : OPG_QTHETA_OFFSET);
   qn = opg_compute_qn(N, *b, offset, pulse_cap, stereo);
   if (stereo && i >= ctx->intensity) qn = 1;
   tell = (int32_t)opg_ec_tell_frac(ec);
   if (qn != 1) {
      if (stereo && N > 2) {
         int p0 = 3;
         int x;
         int x0 = qn / 2;
         int ft = p0 * (x0 + 1) + x0;
         int fs = (int)opg_ec_decode(ec, ft);
         if (fs < (x0 + 1) * p0)
            x = fs / p0;
         else
            x = x0 + 1 + (fs - (x0 + 1) * p0);
         opg_ec_dec_update(ec, x <= x0 ? p0 * x : (x - 1 - x0) + (x0 + 1) * p0, x <= x0 ? p0 * (x + 1) : (x - x0) + (x0 + 1) * p0,
                           ft);
         itheta = x;
      } else if (B0 > 1 || stereo) {
         itheta = (int)opg_ec_dec_uint(ec, qn + 1);
      } else {
         int fs = 1, ft, fl = 0, fm;
         ft = ((qn >> 1) + 1) * ((qn >> 1) + 1);
         fm = (int)opg_ec_decode(ec, ft);
         if (fm < ((qn >> 1) * ((qn >> 1) + 1) >> 1)) {
            itheta = (opg_isqrt32(8 * (uint32_t)fm + 1) - 1) >> 1;
            fs = itheta + 1;
            fl = itheta * (itheta + 1) >> 1;
         } else {
            itheta = (2 * (qn + 1) - opg_isqrt32(8 * (uint32_t)(ft - fm - 1) + 1)) >> 1;
            fs = qn + 1 - itheta;
            fl = ft - ((qn + 1 - itheta) * (qn + 2 - itheta) >> 1);
         }
         opg_ec_dec_update(ec, fl, fl + fs, ft);
      }
      itheta = (int)(((uint32_t)((int32_t)itheta * 16384)) / (uint32_t)qn);
   } else if (stereo) {
      if (*b > 2 << OPG_BITRES && ctx->remaining_bits > 2 << OPG_BITRES)
         inv = opg_ec_dec_bit_logp(ec, 2);
      else
         inv = 0;
      if (ctx->disable_inv) inv = 0;
      itheta = 0;
   }
   qalloc = (int32_t)opg_ec_tell_frac(ec) - tell;
   *b -= qalloc;

   if (itheta == 0) {
      imid = 32767;
      iside = 0;
      *fill &= (1 << B) - 1;
      delta = -16384;
   } else if (itheta == 16384) {
      imid = 0;
      iside = 32767;
      *fill &= ((1 << B) - 1) << B;
      delta = 16384;
   } else {
      imid = opg_bitexact_cos((int16_t)itheta);
      iside = opg_bitexact_cos((int16_t)(16384 - itheta));
      delta = OPG_FRAC_MUL16((N - 1) << 7, opg_bitexact_log2tan(iside, imid));
   }
   sctx->inv = inv;
   sctx->imid = imid;
   sctx->iside = iside;
   sctx->delta = delta;
   sctx->itheta = itheta;
   sctx->qalloc = qalloc;
}

OPG_FN unsigned opg_quant_band_n1(opg_band_ctx *ctx, float *X, float *Y, int stereo, int lbo) {
   int c;
   float *x = X;
   c = 0;
   do {
      int sign = 0;
      if (ctx->remaining_bits >= 1 << OPG_BITRES) {
         sign = (int)opg_ec_dec_bits(ctx->ec, 1);
         ctx->remaining_bits -= 1 << OPG_BITRES;
      }
      if (ctx->resynth) x[0] = sign ? -1.f : 1.f;
      if (ctx->prog && sign) ctx->rb_flags |= (stereo ? c : ctx->ch) ? OPG_BAND_N1SY : OPG_BAND_N1SX;
      x = Y;
   } while (++c < 1 + stereo);
   if (ctx->resynth && lbo >= 0) ctx->norm[lbo] = X[0];
   return 1;
}

/* The folding source of the current band, copied into S and given the time-frequency changes quant_band gives it. */
OPG_FN void opg_lowband_prepare(opg_band_ctx *ctx) {
   float *S = ctx->S;
   const int ws = ctx->ws, N = ctx->lb_N;
   int j, k, B = ctx->lb_B, N_B = ctx->lb_NB, tf = ctx->lb_tf;
   for (j = 0; j < N; j++) S[j * ws] = ctx->lb_src[j];
   for (k = 0; k < ctx->lb_recombine; k++) opg_haar1(S, ws, N >> k, 1 << k);
   while ((N_B & 1) == 0 && tf < 0) {
      opg_haar1(S, ws, N_B, B);
      B <<= 1;
      N_B >>= 1;
      tf++;
   }
   if (B > 1) opg_deinterleave_hadamard(S, ws, ctx->tmp1, 1, N_B >> ctx->lb_recombine, B << ctx->lb_recombine, ctx->lb_long);
   ctx->lb_ready = 1;
}

/* One leaf of quant_partition: the PVQ codeword of a partition, or its fill when it has no pulses. X is the partition
   (stride ws) and off its offset within the band. */
OPG_FN unsigned opg_partition_leaf(opg_band_ctx *ctx, float *X, int off, int N, int b, int B, int LM, float gain, int fill) {
   int q, curr_bits, j;
   unsigned cm = 0;
   int band = ctx->i;
   const int ws = ctx->ws;
   q = opg_bits2pulses(band, LM, b);
   curr_bits = opg_pulses2bits(band, LM, q);
   ctx->remaining_bits -= curr_bits;
   while (ctx->remaining_bits < 0 && q > 0) {
      ctx->remaining_bits += curr_bits;
      q--;
      curr_bits = opg_pulses2bits(band, LM, q);
      ctx->remaining_bits -= curr_bits;
   }
   if (q != 0) {
      int K = opg_get_pulses(q);
      uint32_t idx = opg_ec_dec_uint(ctx->ec, OPG_PVQ_V(N, K));
      if (ctx->resynth) {
         float *iy = ctx->S + off * ws;
         float Ryy = opg_cwrsi(N, K, idx, iy, ws);
         float g = (1.f / sqrtf(Ryy)) * gain;
         for (j = 0; j < N; j++) X[j * ws] = iy[j * ws] * g;
         opg_exp_rotation(X, ws, N, B, K, ctx->spread, ctx->rot);
         if (B <= 1) {
            cm = 1;
         } else {
            int N0 = N / B, i = 0;
            do {
               unsigned tmp = 0;
               j = 0;
               do {
                  tmp |= (unsigned)(iy[(i * N0 + j) * ws] != 0);
               } while (++j < N0);
               cm |= (unsigned)(tmp != 0) << i;
            } while (++i < B);
         }
      } else if (ctx->prog) {
         cm = B <= 1 ? 1 : opg_cwrsi_blocks(N, K, idx, N / B);
         opg_prog_leaf(ctx->pw, OPG_LEAF_PULSE, off, N, B, ctx->ch, band, (uint32_t)K, idx, gain);
      }
   } else if (ctx->prog) {
      /* the integer half of the branch below: which fill the leaf gets, and its collapse mask */
      unsigned cm_mask = (unsigned)(1UL << B) - 1;
      int kind;
      fill &= cm_mask;
      if (!fill) {
         kind = OPG_LEAF_ZERO;
      } else if (!ctx->lb_on) {
         kind = OPG_LEAF_NOISE;
         cm = cm_mask;
      } else {
         kind = OPG_LEAF_FOLD;
         cm = fill;
      }
      opg_prog_leaf(ctx->pw, kind, off, N, B, ctx->ch, band, kind == OPG_LEAF_ZERO ? 0 : ctx->pw->draws, 0, gain);
      if (kind != OPG_LEAF_ZERO) ctx->pw->draws += (uint32_t)N;
   } else if (ctx->resynth) {
      unsigned cm_mask = (unsigned)(1UL << B) - 1;
      fill &= cm_mask;
      if (!fill) {
         for (j = 0; j < N; j++) X[j * ws] = 0;
      } else {
         if (ctx->lb_src == 0) {
            for (j = 0; j < N; j++) {
               ctx->seed = opg_lcg_rand(ctx->seed);
               X[j * ws] = (float)((int32_t)ctx->seed >> 20);
            }
            cm = cm_mask;
         } else {
            const float *lowband;
            if (!ctx->lb_ready) opg_lowband_prepare(ctx);
            lowband = ctx->S + off * ws;
            for (j = 0; j < N; j++) {
               float tmp;
               ctx->seed = opg_lcg_rand(ctx->seed);
               tmp = 1.0f / 256;
               tmp = (ctx->seed) & 0x8000 ? tmp : -tmp;
               X[j * ws] = lowband[j * ws] + tmp;
            }
            cm = fill;
         }
         opg_renormalise_vector(X, ws, N, gain);
      }
   }
   return cm;
}

/* quant_partition with its recursion (at most LM+2 levels) unrolled onto an explicit stack. A partition is addressed by its
   offset within the band; the folding source and the pulse scratch use the same offsets. */
/* A split partition's state while its halves are decoded (opg_quant_partition): pushed when the walk goes down into its
   first half, read back when that half returns and again when the second one does. Packed, since every push and pop is
   a local-memory access per field:
     geo = the second half's offset | N << 8 | B << 16 | LM + 1 << 21 | (B0 >> 1) << 24 | mid_first << 28 |
           rebalance allowed << 29 | second half under way << 30   (offsets and N <= 176, B <= 16, B0 >> 1 <= 8)
     fc  = the second half's fill | the collapse mask so far << 16 */
struct opg_pframe {
   uint32_t geo, fc;
   int32_t bits1, bits2;    /* the halves' bits as split: the first half's (for its rebalance) and the second's */
   int32_t rebalance;       /* ctx->remaining_bits when the first half started */
   float gain2;             /* the second half's gain */
};

/* quant_partition (bands.c) for the parse: the recursion as a loop over an explicit stack. The node being decoded lives
   in registers; a split pushes what its parent needs later. */
OPG_FN unsigned opg_quant_partition(opg_band_ctx *ctx, float *X, int N, int b, int B, int LM, float gain, int fill) {
   opg_pframe st[6];
   int sp = 0, off = 0;
   unsigned ret = 0;
   const int ws = ctx->ws;
   for (;;) {
      const uint8_t *cache = opg_pulse_cache(ctx->i, LM);
      if (LM != -1 && b > cache[cache[0]] + 12 && N > 2) {
         opg_split_ctx sctx;
         int delta, mbits, sbits, itheta, mid_first;
         float mid, side;
         const int B0 = B;
         N >>= 1;
         LM -= 1;
         if (B == 1) fill = (fill & 1) | (fill << 1);
         B = (B + 1) >> 1;
         opg_compute_theta(ctx, &sctx, N, &b, B, B0, LM, 0, &fill);
         delta = sctx.delta;
         itheta = sctx.itheta;
         mid = (1.f / 32768) * sctx.imid;
         side = (1.f / 32768) * sctx.iside;
         if (B0 > 1 && (itheta & 0x3fff)) {
            if (itheta > 8192)
               delta -= delta >> (4 - LM);
            else
               delta = OPG_IMIN(0, delta + (N << OPG_BITRES >> (5 - LM)));
         }
         mbits = OPG_IMAX(0, OPG_IMIN(b, (b - delta) / 2));
         sbits = b - mbits;
         ctx->remaining_bits -= sctx.qalloc;
         mid_first = mbits >= sbits;
         opg_pframe *f = &st[sp++];
         f->geo = (uint32_t)(mid_first ? off + N : off) | (uint32_t)N << 8 | (uint32_t)B << 16 | (uint32_t)(LM + 1) << 21 |
                  (uint32_t)(B0 >> 1) << 24 | (uint32_t)mid_first << 28 | (uint32_t)(mid_first ? itheta != 0 : itheta != 16384) << 29;
         f->fc = (uint32_t)(mid_first ? fill >> B : fill);
         f->bits1 = mid_first ? mbits : sbits;
         f->bits2 = mid_first ? sbits : mbits;
         f->rebalance = ctx->remaining_bits;
         f->gain2 = gain * (mid_first ? side : mid);
         /* down into the first half */
         if (!mid_first) {
            off += N;
            fill >>= B;
         }
         b = mid_first ? mbits : sbits;
         gain = gain * (mid_first ? mid : side);
         continue;
      }
      ret = opg_partition_leaf(ctx, X ? X + off * ws : 0, off, N, b, B, LM, gain, fill);
      for (;;) {                                  /* up, until a parent's second half is still to come */
         if (sp == 0) return ret;
         opg_pframe *f = &st[sp - 1];
         const uint32_t geo = f->geo;
         const int mid_first = (geo >> 28) & 1, shift = (geo >> 24) & 15;
         if (!(geo >> 30)) {
            const unsigned cm = mid_first ? ret : ret << shift;
            const int32_t rebalance = f->bits1 - (f->rebalance - ctx->remaining_bits);
            b = f->bits2;
            if (rebalance > 3 << OPG_BITRES && ((geo >> 29) & 1)) b += rebalance - (3 << OPG_BITRES);
            f->geo = geo | 1u << 30;
            fill = (int)(f->fc & 0xFFFF);
            f->fc = (f->fc & 0xFFFF) | cm << 16;
            off = (int)(geo & 255);
            N = (int)((geo >> 8) & 255);
            B = (int)((geo >> 16) & 31);
            LM = (int)((geo >> 21) & 7) - 1;
            gain = f->gain2;
            break;                                /* down into the second half */
         }
         ret = (f->fc >> 16) | (mid_first ? ret << shift : ret);
         sp--;
      }
   }
}

/* X is the band in the workspace (stride ws). lb is the offset of its folding source in the norm buffer and lbo where its
   scaled copy goes for later bands to fold from; -1 for none. */
OPG_FN_INLINE unsigned opg_quant_band(opg_band_ctx *ctx, float *X, int N, int b, int B, int lb, int LM, int lbo, float gain,
                                     int fill) {
   static const uint8_t bit_interleave_table[16] = {0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3};
   static const uint8_t bit_deinterleave_table[16] = {0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F,
                                                      0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFF};
   int N0 = N, N_B = N, N_B0, B0 = B, time_divide = 0, recombine = 0, longBlocks, k, j, other0;
   unsigned cm = 0;
   int tf_change = ctx->tf_change;
   const int resynth = ctx->resynth, ws = ctx->ws;

   longBlocks = B0 == 1;
   N_B = N_B / B;

   if (N == 1) return opg_quant_band_n1(ctx, X, 0, 0, lbo);
   other0 = ctx->prog ? ctx->pw->n_other : 0;

   if (tf_change > 0) recombine = tf_change;

   for (k = 0; k < recombine; k++) fill = bit_interleave_table[fill & 0xF] | bit_interleave_table[fill >> 4] << 2;
   B >>= recombine;
   N_B <<= recombine;

   /* what opg_lowband_prepare needs to give the folding source the changes libopus gives it here */
   ctx->lb_on = lb >= 0;
   ctx->lb_src = (resynth && lb >= 0) ? ctx->norm + lb : 0;
   ctx->lb_ready = 0;
   ctx->lb_N = N;
   ctx->lb_recombine = recombine;
   ctx->lb_B = B;
   ctx->lb_NB = N_B;
   ctx->lb_tf = tf_change;
   ctx->lb_long = longBlocks;

   while ((N_B & 1) == 0 && tf_change < 0) {
      fill |= fill << B;
      B <<= 1;
      N_B >>= 1;
      time_divide++;
      tf_change++;
   }
   B0 = B;
   N_B0 = N_B;

   cm = opg_quant_partition(ctx, X, N, b, B, LM, gain, fill);

   if (resynth || ctx->prog) {
      if (resynth && B0 > 1) opg_interleave_hadamard(X, ws, ctx->S, ws, N_B >> recombine, B0 << recombine, longBlocks);
      N_B = N_B0;
      B = B0;
      for (k = 0; k < time_divide; k++) {
         B >>= 1;
         N_B <<= 1;
         cm |= cm >> B;
         if (resynth) opg_haar1(X, ws, N_B, B);
      }
      for (k = 0; k < recombine; k++) {
         cm = bit_deinterleave_table[cm];
         if (resynth) opg_haar1(X, ws, N0 >> k, 1 << k);
      }
      B <<= recombine;
      if (resynth && lbo >= 0) {
         float *lowband_out = ctx->norm + lbo;
         float n = sqrtf((float)N0);
         for (j = 0; j < N0; j++) lowband_out[j] = n * X[j * ws];
      }
      cm &= (1 << B) - 1;
   }
   if (ctx->prog && ctx->rb_calls < 2) {
      const int other = ctx->pw->n_other - other0;
      if (ctx->rb_calls == 0)
         ctx->rb_other0 = other;
      else
         ctx->rb_other1 = other;
      ctx->rb_calls++;
   }
   return cm;
}

OPG_FN_INLINE unsigned opg_quant_band_stereo(opg_band_ctx *ctx, float *X, float *Y, int N, int b, int B, int lb, int LM, int lbo,
                                      int fill) {
   int inv, delta, itheta, qalloc, mbits, sbits, orig_fill, j;
   float mid, side;
   unsigned cm = 0;
   opg_split_ctx sctx;
   const int resynth = ctx->resynth, ws = ctx->ws;

   if (N == 1) return opg_quant_band_n1(ctx, X, Y, 1, lbo);

   orig_fill = fill;
   opg_compute_theta(ctx, &sctx, N, &b, B, B, LM, 1, &fill);
   inv = sctx.inv;
   delta = sctx.delta;
   itheta = sctx.itheta;
   qalloc = sctx.qalloc;
   mid = (1.f / 32768) * sctx.imid;
   side = (1.f / 32768) * sctx.iside;
   if (ctx->prog) {
      ctx->rb_imid = sctx.imid;
      ctx->rb_iside = sctx.iside;
      if (inv) ctx->rb_flags |= OPG_BAND_INV;
   }

   if (N == 2) {
      int c, sign = 0;
      float *x2, *y2;
      mbits = b;
      sbits = 0;
      if (itheta != 0 && itheta != 16384) sbits = 1 << OPG_BITRES;
      mbits -= sbits;
      c = itheta > 8192;
      ctx->remaining_bits -= qalloc + sbits;
      x2 = c ? Y : X;
      y2 = c ? X : Y;
      if (sbits) sign = (int)opg_ec_dec_bits(ctx->ec, 1);
      if (ctx->prog) ctx->rb_flags |= (c ? OPG_BAND_N2C : 0) | (sign ? OPG_BAND_N2SIGN : 0);
      sign = 1 - 2 * sign;
      ctx->ch = c;
      cm = opg_quant_band(ctx, x2, N, mbits, B, lb, LM, lbo, 1.f, orig_fill);
      if (resynth) {
         float tmp;
         y2[0] = -sign * x2[ws];
         y2[ws] = sign * x2[0];
         X[0] = mid * X[0];
         X[ws] = mid * X[ws];
         Y[0] = side * Y[0];
         Y[ws] = side * Y[ws];
         tmp = X[0];
         X[0] = tmp - Y[0];
         Y[0] = tmp + Y[0];
         tmp = X[ws];
         X[ws] = tmp - Y[ws];
         Y[ws] = tmp + Y[ws];
      }
   } else {
      int32_t rebalance;
      mbits = OPG_IMAX(0, OPG_IMIN(b, (b - delta) / 2));
      sbits = b - mbits;
      ctx->remaining_bits -= qalloc;
      rebalance = ctx->remaining_bits;
      /* The mid and the side, the one with more bits first; what the first leaves of its bits goes to the second. One
         call site, so that the decoder's code holds one copy of quant_band here instead of four. */
      const int mid_first = mbits >= sbits;
      int k;
      if (ctx->prog && !mid_first) ctx->rb_flags |= OPG_BAND_SIDE_FIRST;
      for (k = 0; k < 2; k++) {
         const int is_mid = (k == 0) == mid_first;
         if (k == 1) {
            if (mid_first) {
               rebalance = mbits - (rebalance - ctx->remaining_bits);
               if (rebalance > 3 << OPG_BITRES && itheta != 0) sbits += rebalance - (3 << OPG_BITRES);
            } else {
               rebalance = sbits - (rebalance - ctx->remaining_bits);
               if (rebalance > 3 << OPG_BITRES && itheta != 16384) mbits += rebalance - (3 << OPG_BITRES);
            }
         }
         ctx->ch = !is_mid;
         cm |= opg_quant_band(ctx, is_mid ? X : Y, N, is_mid ? mbits : sbits, B, is_mid ? lb : -1, LM, is_mid ? lbo : -1,
                              is_mid ? 1.f : side, is_mid ? fill : fill >> B);
      }
   }
   if (resynth) {
      if (N != 2) opg_stereo_merge(X, Y, ws, mid, N);
      if (inv)
         for (j = 0; j < N; j++) Y[j * ws] = -Y[j * ws];
   }
   return cm;
}

/* Where the reconstruction of a frame works and where it leaves the result (resynth only). */
struct opg_work {
   float *X, *Y, *S;       /* workspace: three arrays of 176 elements with stride ws */
   int ws;
   float *norm;            /* 2 * 8 * 78 contiguous floats: the bands already decoded, for folding */
   float *out0, *out1;     /* each channel's OPG_MAXN coefficients, contiguous; out1 only when C == 2 */
   const float *gainE;     /* [2][21] band energies: each band is written to out* scaled by its gain (denormalise_bands).
                              0: the bands are written normalised, for anti_collapse and denormalise_bands to finish */
   int silence;            /* with gainE: the frame is silent, write zeros */
};

/* quant_all_bands, decoder side. Each band is decoded in the workspace and then written once to its place in out0 / out1.
   Returns the seed left by the noise fill. With pw->on (and resynth == 0) the frame's decode program is written instead: the
   parse, plus the integer side of the reconstruction (folding sources, fills, collapse masks). */
OPG_FN_INLINE uint32_t opg_quant_all_bands(opg_ec *ec, int resynth, int start, int end, int C, uint8_t *collapse_masks, const int *pulses,
                                    int shortBlocks, int spread, int dual_stereo, int intensity, const int *tf_res,
                                    int32_t total_bits, int32_t balance, int LM, int codedBands, uint32_t seed, int disable_inv,
                                    const float *rot, const opg_work *w, opg_prog_w *pw) {
   const int16_t *eBands = OPG_EBANDS;
   const float *eMeans = OPG_EMEANS;
   int i, j;
   int32_t remaining_bits;
   float *norm = resynth ? w->norm : 0, *norm2;
   const int ws = resynth ? w->ws : 1;
   int M = 1 << LM;
   int B = shortBlocks ? M : 1;
   int lowband_offset = 0;
   int update_lowband = 1;
   int norm_offset = M * eBands[start];
   const int half2 = M * eBands[OPG_NBANDS - 1] - norm_offset;   /* the second half of the norm buffer (norm2) */
   opg_band_ctx ctx;

   norm2 = norm ? norm + half2 : 0;

   ctx.ec = ec;
   ctx.resynth = resynth;
   ctx.intensity = intensity;
   ctx.seed = seed;
   ctx.spread = spread;
   ctx.disable_inv = disable_inv;
   ctx.rot = rot;
   ctx.ws = ws;
   ctx.S = resynth ? w->S : 0;
   ctx.tmp1 = 0;
   ctx.norm = norm;
   ctx.lb_src = 0;
   ctx.lb_on = 0;
   ctx.lb_ready = 0;
   ctx.prog = !resynth && pw && pw->on;
   ctx.pw = pw;
   ctx.ch = 0;
   for (i = start; i < end; i++) {
      int32_t tell, curr_balance;
      int b, N, last, tf_change;
      int effective_lowband = -1;
      float *X = 0, *Y = 0;
      unsigned x_cm, y_cm;
      int lb, lb2, lbo, lbo2;

      ctx.i = i;
      last = (i == end - 1);
      if (resynth) {
         X = w->X;
         if (C == 2) Y = w->Y;
         ctx.tmp1 = w->out0 + M * eBands[i];      /* this band's place in the output is free until the band is written */
      }
      N = M * eBands[i + 1] - M * eBands[i];
      tell = (int32_t)opg_ec_tell_frac(ec);
      if (i != start) balance -= tell;
      remaining_bits = total_bits - tell - 1;
      ctx.remaining_bits = remaining_bits;
      if (i <= codedBands - 1) {
         curr_balance = balance / OPG_IMIN(3, codedBands - i);
         b = OPG_IMAX(0, OPG_IMIN(16383, OPG_IMIN(remaining_bits + 1, pulses[i] + curr_balance)));
      } else {
         b = 0;
      }
      if ((resynth || ctx.prog) && (M * eBands[i] - N >= M * eBands[start] || i == start + 1) && (update_lowband || lowband_offset == 0))
         lowband_offset = i;
      /* special_hybrid_folding() copies nothing when start is 0 (CELT-only). */
      tf_change = tf_res[i];
      ctx.tf_change = tf_change;
      if (ctx.prog) {
         ctx.rb_flags = (uint32_t)(tf_change + 4);
         ctx.rb_imid = ctx.rb_iside = 0;
         ctx.rb_calls = 0;
         ctx.rb_other0 = ctx.rb_other1 = 0;
      }

      if (lowband_offset != 0 && (spread != OPG_SPREAD_AGGRESSIVE || B > 1 || tf_change < 0)) {
         int fold_start, fold_end, fold_i;
         effective_lowband = OPG_IMAX(0, M * eBands[lowband_offset] - norm_offset - N);
         fold_start = lowband_offset;
         while (M * eBands[--fold_start] > effective_lowband + norm_offset);
         fold_end = lowband_offset - 1;
         while (++fold_end < i && M * eBands[fold_end] < effective_lowband + norm_offset + N);
         x_cm = y_cm = 0;
         fold_i = fold_start;
         do {
            x_cm |= collapse_masks[fold_i * C + 0];
            y_cm |= collapse_masks[fold_i * C + C - 1];
         } while (++fold_i < fold_end);
      } else {
         x_cm = y_cm = (1 << B) - 1;
      }

      if (dual_stereo && i == intensity) {
         dual_stereo = 0;
         if (resynth)
            for (j = 0; j < M * eBands[i] - norm_offset; j++) norm[j] = .5f * (norm[j] + norm2[j]);
         if (ctx.prog) ctx.rb_flags |= OPG_BAND_DUAL_AVG;
      }
      lb = effective_lowband;
      lb2 = effective_lowband != -1 ? half2 + effective_lowband : -1;
      lbo = !last ? M * eBands[i] - norm_offset : -1;
      lbo2 = !last ? half2 + M * eBands[i] - norm_offset : -1;
      if (dual_stereo || C == 1) {
         /* each channel on its own (dual stereo: X then Y with half the bits each), from one call site */
         unsigned cmv[2];
         const int calls = dual_stereo ? 2 : 1;
         if (ctx.prog && dual_stereo) ctx.rb_flags |= OPG_BAND_DUAL;
         for (j = 0; j < calls; j++) {
            ctx.ch = j;
            cmv[j] = opg_quant_band(&ctx, j ? Y : X, N, dual_stereo ? b / 2 : b, B, j ? lb2 : lb, LM, j ? lbo2 : lbo, 1.f,
                                    dual_stereo ? (j ? y_cm : x_cm) : (x_cm | y_cm));
         }
         x_cm = cmv[0];
         y_cm = dual_stereo ? cmv[1] : x_cm;
      } else {
         x_cm = opg_quant_band_stereo(&ctx, X, Y, N, b, B, lb, LM, lbo, x_cm | y_cm);
         y_cm = x_cm;
      }
      collapse_masks[i * C + 0] = (uint8_t)x_cm;
      collapse_masks[i * C + C - 1] = (uint8_t)y_cm;
      balance += pulses[i] + tell;
      update_lowband = b > (N << OPG_BITRES);
      if (ctx.prog && !ctx.pw->overflow) {
         opg_rec4 r;
         r.a = (uint32_t)(effective_lowband + 1) | (uint32_t)ctx.rb_other0 << 16 | (uint32_t)ctx.rb_other1 << 24;
         r.b = ctx.rb_flags | (uint32_t)(x_cm & 255) << 16 | (uint32_t)(y_cm & 255) << 24;
         r.c = (uint32_t)ctx.rb_imid | (uint32_t)ctx.rb_iside << 16;
         r.d = 0;
         *opg_prog_band(ctx.pw, i) = r;
      }

      if (resynth) {
         /* the band leaves the workspace: one write per coefficient */
         float *o0 = w->out0 + M * eBands[i];
         float *o1 = C == 2 ? w->out1 + M * eBands[i] : 0;
         if (w->gainE == 0) {
            for (j = 0; j < N; j++) o0[j] = X[j * ws];
            if (o1)
               for (j = 0; j < N; j++) o1[j] = Y[j * ws];
         } else if (w->silence) {
            for (j = 0; j < N; j++) o0[j] = 0;
            if (o1)
               for (j = 0; j < N; j++) o1[j] = 0;
         } else {
            float lg = w->gainE[i] + eMeans[i];
            float g = opg_exp2(32.f < lg ? 32.f : lg);
            for (j = 0; j < N; j++) o0[j] = X[j * ws] * g;
            if (o1) {
               lg = w->gainE[OPG_NBANDS + i] + eMeans[i];
               g = opg_exp2(32.f < lg ? 32.f : lg);
               for (j = 0; j < N; j++) o1[j] = Y[j * ws] * g;
            }
         }
      }
   }
   return ctx.seed;
}

/* ------------------------------------------------------------------------------------------------------------------------
   Bit allocation (celt/rate.c, celt/celt.c init_caps)
   ------------------------------------------------------------------------------------------------------------------------ */

OPG_FN int opg_interp_bits2pulses(int start, int end, int skip_start, const int *bits1, const int *bits2, const int *thresh,
                                  const int *cap, int32_t total, int32_t *_balance, int skip_rsv, int *intensity,
                                  int intensity_rsv, int *dual_stereo, int dual_stereo_rsv, int *bits, int *ebits,
                                  int *fine_priority, int C, int LM, opg_ec *ec) {
   static const uint8_t LOG2_FRAC_TABLE[24] = {0,  8,  13, 16, 19, 21, 23, 24, 26, 27, 28, 29,
                                               30, 31, 32, 32, 33, 34, 34, 35, 36, 36, 37, 37};
   const int16_t *eBands = OPG_EBANDS;
   const int16_t *logN = OPG_LOGN400;
   int32_t psum;
   int lo, hi, i, j, logM, stereo, codedBands = -1, alloc_floor, done;
   int32_t left, percoeff, balance;

   alloc_floor = C << OPG_BITRES;
   stereo = C > 1;
   logM = LM << OPG_BITRES;
   lo = 0;
   hi = 1 << OPG_ALLOC_STEPS;
   for (i = 0; i < OPG_ALLOC_STEPS; i++) {
      int mid = (lo + hi) >> 1;
      psum = 0;
      done = 0;
      for (j = end; j-- > start;) {
         int tmp = bits1[j] + (mid * (int32_t)bits2[j] >> OPG_ALLOC_STEPS);
         if (tmp >= thresh[j] || done) {
            done = 1;
            psum += OPG_IMIN(tmp, cap[j]);
         } else {
            if (tmp >= alloc_floor) psum += alloc_floor;
         }
      }
      if (psum > total)
         hi = mid;
      else
         lo = mid;
   }
   psum = 0;
   done = 0;
   for (j = end; j-- > start;) {
      int tmp = bits1[j] + ((int32_t)lo * bits2[j] >> OPG_ALLOC_STEPS);
      if (tmp < thresh[j] && !done) {
         if (tmp >= alloc_floor)
            tmp = alloc_floor;
         else
            tmp = 0;
      } else
         done = 1;
      tmp = OPG_IMIN(tmp, cap[j]);
      bits[j] = tmp;
      psum += tmp;
   }

   for (codedBands = end;; codedBands--) {
      int band_width, band_bits, rem;
      j = codedBands - 1;
      if (j <= skip_start) {
         total += skip_rsv;
         break;
      }
      left = total - psum;
      percoeff = (int32_t)((uint32_t)left / (uint32_t)(eBands[codedBands] - eBands[start]));
      left -= (eBands[codedBands] - eBands[start]) * percoeff;
      rem = OPG_IMAX(left - (eBands[j] - eBands[start]), 0);
      band_width = eBands[codedBands] - eBands[j];
      band_bits = (int)(bits[j] + percoeff * band_width + rem);
      if (band_bits >= OPG_IMAX(thresh[j], alloc_floor + (1 << OPG_BITRES))) {
         if (opg_ec_dec_bit_logp(ec, 1)) break;
         psum += 1 << OPG_BITRES;
         band_bits -= 1 << OPG_BITRES;
      }
      psum -= bits[j] + intensity_rsv;
      if (intensity_rsv > 0) intensity_rsv = LOG2_FRAC_TABLE[j - start];
      psum += intensity_rsv;
      if (band_bits >= alloc_floor) {
         psum += alloc_floor;
         bits[j] = alloc_floor;
      } else {
         bits[j] = 0;
      }
   }

   if (intensity_rsv > 0)
      *intensity = start + (int)opg_ec_dec_uint(ec, codedBands + 1 - start);
   else
      *intensity = 0;
   if (*intensity <= start) {
      total += dual_stereo_rsv;
      dual_stereo_rsv = 0;
   }
   if (dual_stereo_rsv > 0)
      *dual_stereo = opg_ec_dec_bit_logp(ec, 1);
   else
      *dual_stereo = 0;

   left = total - psum;
   percoeff = (int32_t)((uint32_t)left / (uint32_t)(eBands[codedBands] - eBands[start]));
   left -= (eBands[codedBands] - eBands[start]) * percoeff;
   for (j = start; j < codedBands; j++) bits[j] += ((int)percoeff * (eBands[j + 1] - eBands[j]));
   for (j = start; j < codedBands; j++) {
      int tmp = (int)OPG_IMIN(left, eBands[j + 1] - eBands[j]);
      bits[j] += tmp;
      left -= tmp;
   }

   balance = 0;
   for (j = start; j < codedBands; j++) {
      int N0, N, den, offset, NClogN;
      int32_t excess, bit;
      N0 = eBands[j + 1] - eBands[j];
      N = N0 << LM;
      bit = (int32_t)bits[j] + balance;
      if (N > 1) {
         excess = OPG_IMAX(bit - cap[j], 0);
         bits[j] = bit - excess;
         den = (C * N + ((C == 2 && N > 2 && !*dual_stereo && j < *intensity) ? 1 : 0));
         NClogN = den * (logN[j] + logM);
         offset = (NClogN >> 1) - den * OPG_FINE_OFFSET;
         if (N == 2) offset += den << OPG_BITRES >> 2;
         if (bits[j] + offset < den * 2 << OPG_BITRES)
            offset += NClogN >> 2;
         else if (bits[j] + offset < den * 3 << OPG_BITRES)
            offset += NClogN >> 3;
         ebits[j] = OPG_IMAX(0, (bits[j] + offset + (den << (OPG_BITRES - 1))));
         ebits[j] = (int)((uint32_t)ebits[j] / (uint32_t)den) >> OPG_BITRES;
         if (C * ebits[j] > (bits[j] >> OPG_BITRES)) ebits[j] = bits[j] >> stereo >> OPG_BITRES;
         ebits[j] = OPG_IMIN(ebits[j], OPG_MAX_FINE_BITS);
         fine_priority[j] = ebits[j] * (den << OPG_BITRES) >= bits[j] + offset;
         bits[j] -= C * ebits[j] << OPG_BITRES;
      } else {
         excess = OPG_IMAX(0, bit - (C << OPG_BITRES));
         bits[j] = bit - excess;
         ebits[j] = 0;
         fine_priority[j] = 1;
      }
      if (excess > 0) {
         int extra_fine, extra_bits;
         extra_fine = OPG_IMIN(excess >> (stereo + OPG_BITRES), OPG_MAX_FINE_BITS - ebits[j]);
         ebits[j] += extra_fine;
         extra_bits = extra_fine * C << OPG_BITRES;
         fine_priority[j] = extra_bits >= excess - balance;
         excess -= extra_bits;
      }
      balance = excess;
   }
   *_balance = balance;

   for (; j < end; j++) {
      ebits[j] = bits[j] >> stereo >> OPG_BITRES;
      bits[j] = 0;
      fine_priority[j] = ebits[j] < 1;
   }
   return codedBands;
}

OPG_FN int opg_compute_allocation(int start, int end, const int *offsets, const int *cap, int alloc_trim, int *intensity,
                                  int *dual_stereo, int32_t total, int32_t *balance, int *pulses, int *ebits,
                                  int *fine_priority, int C, int LM, opg_ec *ec) {
   static const uint8_t LOG2_FRAC_TABLE[24] = {0,  8,  13, 16, 19, 21, 23, 24, 26, 27, 28, 29,
                                               30, 31, 32, 32, 33, 34, 34, 35, 36, 36, 37, 37};
   const int16_t *eBands = OPG_EBANDS;
   const uint8_t *allocVectors = OPG_BAND_ALLOCATION;
   int lo, hi, len, j, skip_start, skip_rsv, intensity_rsv, dual_stereo_rsv;
   int bits1[OPG_NBANDS], bits2[OPG_NBANDS], thresh[OPG_NBANDS], trim_offset[OPG_NBANDS];

   total = OPG_IMAX(total, 0);
   len = OPG_NBANDS;
   skip_start = start;
   skip_rsv = total >= 1 << OPG_BITRES ? 1 << OPG_BITRES : 0;
   total -= skip_rsv;
   intensity_rsv = dual_stereo_rsv = 0;
   if (C == 2) {
      intensity_rsv = LOG2_FRAC_TABLE[end - start];
      if (intensity_rsv > total)
         intensity_rsv = 0;
      else {
         total -= intensity_rsv;
         dual_stereo_rsv = total >= 1 << OPG_BITRES ? 1 << OPG_BITRES : 0;
         total -= dual_stereo_rsv;
      }
   }
   for (j = start; j < end; j++) {
      thresh[j] = OPG_IMAX((C) << OPG_BITRES, (3 * (eBands[j + 1] - eBands[j]) << LM << OPG_BITRES) >> 4);
      trim_offset[j] = C * (eBands[j + 1] - eBands[j]) * (alloc_trim - 5 - LM) * (end - j - 1) * (1 << (LM + OPG_BITRES)) >> 6;
      if ((eBands[j + 1] - eBands[j]) << LM == 1) trim_offset[j] -= C << OPG_BITRES;
   }
   lo = 1;
   hi = OPG_NB_ALLOC_VECTORS - 1;
   do {
      int done = 0;
      int psum = 0;
      int mid = (lo + hi) >> 1;
      for (j = end; j-- > start;) {
         int bitsj;
         int N = eBands[j + 1] - eBands[j];
         bitsj = C * N * allocVectors[mid * len + j] << LM >> 2;
         if (bitsj > 0) bitsj = OPG_IMAX(0, bitsj + trim_offset[j]);
         bitsj += offsets[j];
         if (bitsj >= thresh[j] || done) {
            done = 1;
            psum += OPG_IMIN(bitsj, cap[j]);
         } else {
            if (bitsj >= C << OPG_BITRES) psum += C << OPG_BITRES;
         }
      }
      if (psum > total)
         hi = mid - 1;
      else
         lo = mid + 1;
   } while (lo <= hi);
   hi = lo--;
   for (j = start; j < end; j++) {
      int bits1j, bits2j;
      int N = eBands[j + 1] - eBands[j];
      bits1j = C * N * allocVectors[lo * len + j] << LM >> 2;
      bits2j = hi >= OPG_NB_ALLOC_VECTORS ? cap[j] : C * N * allocVectors[hi * len + j] << LM >> 2;
      if (bits1j > 0) bits1j = OPG_IMAX(0, bits1j + trim_offset[j]);
      if (bits2j > 0) bits2j = OPG_IMAX(0, bits2j + trim_offset[j]);
      if (lo > 0) bits1j += offsets[j];
      bits2j += offsets[j];
      if (offsets[j] > 0) skip_start = j;
      bits2j = OPG_IMAX(0, bits2j - bits1j);
      bits1[j] = bits1j;
      bits2[j] = bits2j;
   }
   return opg_interp_bits2pulses(start, end, skip_start, bits1, bits2, thresh, cap, total, balance, skip_rsv, intensity,
                                 intensity_rsv, dual_stereo, dual_stereo_rsv, pulses, ebits, fine_priority, C, LM, ec);
}

/* ------------------------------------------------------------------------------------------------------------------------
   Reconstruction after the bands (celt/bands.c anti_collapse and denormalise_bands)
   ------------------------------------------------------------------------------------------------------------------------ */

/* logE, prev1logE and prev2logE are [2][21] (channel-major), as libopus keeps oldBandE, oldLogE and oldLogE2. */
OPG_FN void opg_anti_collapse(float *X0, float *X1, const uint8_t *collapse_masks, int LM, int C, int start, int end,
                              const float *logE, const float *prev1logE, const float *prev2logE, const int *pulses,
                              uint32_t seed) {
   const int16_t *eBands = OPG_EBANDS;
   int c, i, j, k;
   for (i = start; i < end; i++) {
      int N0, depth;
      float thresh, sqrt_1;
      N0 = eBands[i + 1] - eBands[i];
      depth = (int)((uint32_t)(1 + pulses[i]) / (uint32_t)N0) >> LM;
      thresh = .5f * opg_exp2(-.125f * depth);
      sqrt_1 = 1.f / sqrtf((float)(N0 << LM));
      c = 0;
      do {
         float *X;
         float prev1, prev2, Ediff, r;
         int renormalize = 0;
         prev1 = prev1logE[c * OPG_NBANDS + i];
         prev2 = prev2logE[c * OPG_NBANDS + i];
         if (C == 1) {
            prev1 = prev1 > prev1logE[OPG_NBANDS + i] ? prev1 : prev1logE[OPG_NBANDS + i];
            prev2 = prev2 > prev2logE[OPG_NBANDS + i] ? prev2 : prev2logE[OPG_NBANDS + i];
         }
         Ediff = logE[c * OPG_NBANDS + i] - (prev1 < prev2 ? prev1 : prev2);
         Ediff = 0 > Ediff ? 0 : Ediff;
         r = 2.f * opg_exp2(-Ediff);
         if (LM == 3) r *= 1.41421356f;
         r = thresh < r ? thresh : r;
         r = r * sqrt_1;
         X = (c ? X1 : X0) + (eBands[i] << LM);
         for (k = 0; k < 1 << LM; k++) {
            if (!(collapse_masks[i * C + c] & 1 << k)) {
               for (j = 0; j < N0; j++) {
                  seed = opg_lcg_rand(seed);
                  X[(j << LM) + k] = (seed & 0x8000 ? r : -r);
               }
               renormalize = 1;
            }
         }
         if (renormalize) opg_renormalise_vector(X, 1, N0 << LM, 1.f);
      } while (++c < C);
   }
}

/* denormalise_bands in place: X (normalised) becomes the MDCT coefficients; everything from band `end` up is cleared. */
OPG_FN void opg_denormalise_bands(float *X, const float *bandLogE, int start, int end, int M, int N, int silence) {
   const int16_t *eBands = OPG_EBANDS;
   const float *eMeans = OPG_EMEANS;
   int i, j, bound;
   bound = M * eBands[end];
   if (silence) {
      bound = 0;
      start = end = 0;
   }
   for (j = 0; j < M * eBands[start]; j++) X[j] = 0;
   for (i = start; i < end; i++) {
      float lg = bandLogE[i] + eMeans[i];
      float g = opg_exp2(32.f < lg ? 32.f : lg);
      int band_end = M * eBands[i + 1];
      for (j = M * eBands[i]; j < band_end; j++) X[j] = X[j] * g;
   }
   for (j = bound; j < N; j++) X[j] = 0;
}

/* ------------------------------------------------------------------------------------------------------------------------
   One frame (celt/celt_decoder.c celt_decode_with_ec up to the synthesis; celt/quant_bands.c)
   ------------------------------------------------------------------------------------------------------------------------ */

/* Decode one CELT frame.
     data, len   the frame's bytes (after the Opus TOC and framing); len >= 2
     LM          0..3 for 2.5, 5, 10, 20 ms
     C           channels coded in this frame (1 or 2)
     end         last coded band + 1 (13, 17, 19 or 21); the first band is 0 (CELT-only)
     rng_out, meta_out, er   results of the parse; each may be 0 to skip it
   With resynth != 0 also:
     seed        the previous frame's final range (0 at the start of a stream)
     E, P1, P2   [2][21] band energies after this frame's energy decode, and libopus's oldLogE / oldLogE2 before this frame
     X0, X1      each OPG_MAXN contiguous floats: receive the MDCT coefficients of the coded channels (X1 only when C == 2)
     Xw, Yw, Sw, ws   the workspace: three arrays of 176 elements, element j at [j * ws]
     norm        scratch, 2 * 8 * 78 contiguous floats
     rot         the rotation table (opg_rot_fill), or 0
     anti_collapse   whether the frame uses anti-collapse, known from its parse (the OPG_F_ANTI_COLLAPSE flag). Without it
                 each band is scaled by its energy as it is written; with it the bands are written normalised, and
                 anti-collapse and the scaling follow on X0 / X1.
     disable_inv libopus's phase-inversion switch (0 for the reference decoder)
   With resynth == 0 and pw->on, the frame's decode program is also written (see opg_prog_w). */
OPG_FN_INLINE void opg_decode_frame(const uint8_t *data, int len, int LM, int C, int end, int resynth, uint32_t seed, const float *E,
                             const float *P1, const float *P2, float *X0, float *X1, float *Xw, float *Yw, float *Sw, int ws,
                             float *norm, const float *rot, int anti_collapse, int disable_inv, uint32_t *rng_out,
                             uint32_t *meta_out, opg_erec *er, opg_prog_w *pw) {
   static const float beta_coef[4] = {30147 / 32768.f, 22282 / 32768.f, 12124 / 32768.f, 6554 / 32768.f};
   static const uint8_t tapset_icdf[3] = {2, 1, 0};
   static const uint8_t spread_icdf[4] = {25, 23, 2, 0};
   static const uint8_t trim_icdf[11] = {126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0};
   static const uint8_t small_energy_icdf[3] = {2, 1, 0};
   static const int8_t tf_select_table[4][8] = {
       {0, -1, 0, -1, 0, -1, 0, -1}, {0, -1, 0, -2, 1, 0, 1, -1}, {0, -2, 0, -3, 2, 0, 1, -1}, {0, -2, 0, -3, 3, 0, 1, -1}};
   const int16_t *eBands = OPG_EBANDS;
   const int start = 0, prog = !resynth && pw && pw->on;
   opg_ec dec;
   int c, i, M = 1 << LM, N = M * 120;
   int silence, isTransient, shortBlocks, intra_ener, spread_decision, alloc_trim, anti_collapse_rsv, anti_collapse_on = 0;
   int postfilter_pitch = 0, postfilter_tapset = 0, postfilter_qg = 0, postfilter_on = 0;
   int intensity = 0, dual_stereo = 0, codedBands, dynalloc_logp;
   int32_t total_bits, tell, bits, balance;
   int tf_res[OPG_NBANDS], cap[OPG_NBANDS], offsets[OPG_NBANDS], fine_quant[OPG_NBANDS], pulses[OPG_NBANDS],
       fine_priority[OPG_NBANDS];
   uint8_t collapse_masks[2 * OPG_NBANDS];

   for (i = 0; i < 2 * OPG_NBANDS; i++) collapse_masks[i] = 0;

   opg_ec_dec_init(&dec, data, (uint32_t)len);

   total_bits = len * 8;
   tell = opg_ec_tell(&dec);
   if (tell >= total_bits)
      silence = 1;
   else if (tell == 1)
      silence = opg_ec_dec_bit_logp(&dec, 15);
   else
      silence = 0;
   if (silence) {
      tell = len * 8;
      dec.nbits_total += tell - opg_ec_tell(&dec);
   }

   if (start == 0 && tell + 16 <= total_bits) {
      if (opg_ec_dec_bit_logp(&dec, 1)) {
         int octave = (int)opg_ec_dec_uint(&dec, 6);
         postfilter_pitch = (16 << octave) + (int)opg_ec_dec_bits(&dec, 4 + octave) - 1;
         postfilter_qg = (int)opg_ec_dec_bits(&dec, 3);
         if (opg_ec_tell(&dec) + 2 <= total_bits) postfilter_tapset = opg_ec_dec_icdf(&dec, tapset_icdf, 2);
         postfilter_on = 1;
      }
      tell = opg_ec_tell(&dec);
   }

   if (LM > 0 && tell + 3 <= total_bits) {
      isTransient = opg_ec_dec_bit_logp(&dec, 3);
      tell = opg_ec_tell(&dec);
   } else
      isTransient = 0;
   shortBlocks = isTransient ? M : 0;

   intra_ener = tell + 3 <= total_bits ? opg_ec_dec_bit_logp(&dec, 3) : 0;

   /* unquant_coarse_energy: the symbols, and the prediction term that runs across the bands of this frame. The energies
      themselves are a recurrence over frames (see opg_stage_energy). */
   {
      const uint8_t *prob_model = OPG_E_PROB_MODEL + (LM * 2 + intra_ener) * 42;
      int32_t budget = (int32_t)dec.storage * 8;
      float prev[2] = {0, 0};
      float beta = intra_ener ? 4915 / 32768.f : beta_coef[LM];
      for (i = start; i < end; i++) {
         c = 0;
         do {
            int qi;
            tell = opg_ec_tell(&dec);
            if (budget - tell >= 15) {
               int pi = 2 * OPG_IMIN(i, 20);
               qi = opg_ec_laplace_decode(&dec, prob_model[pi] << 7, prob_model[pi + 1] << 6);
            } else if (budget - tell >= 2) {
               qi = opg_ec_dec_icdf(&dec, small_energy_icdf, 2);
               qi = (qi >> 1) ^ -(qi & 1);
            } else if (budget - tell >= 1) {
               qi = -opg_ec_dec_bit_logp(&dec, 1);
            } else
               qi = -1;
            if (er) {
               float q = (float)qi;
               const opg_erec4 r = {q, prev[c], 0, 0};
               er->v[i][c] = r;
               prev[c] = prev[c] + q - beta * q;
            }
         } while (++c < C);
         if (er && C == 1) er->v[i][1] = opg_erec4{0, 0, 0, 0};
      }
      if (er)
         for (i = end; i < OPG_NBANDS; i++) er->v[i][0] = er->v[i][1] = opg_erec4{0, 0, 0, 0};
   }

   /* tf_decode */
   {
      int curr, tf_select, tf_select_rsv, tf_changed, logp;
      uint32_t budget, utell;
      budget = dec.storage * 8;
      utell = (uint32_t)opg_ec_tell(&dec);
      logp = isTransient ? 2 : 4;
      tf_select_rsv = LM > 0 && utell + logp + 1 <= budget;
      budget -= tf_select_rsv;
      tf_changed = curr = 0;
      for (i = start; i < end; i++) {
         if (utell + logp <= budget) {
            curr ^= opg_ec_dec_bit_logp(&dec, logp);
            utell = (uint32_t)opg_ec_tell(&dec);
            tf_changed |= curr;
         }
         tf_res[i] = curr;
         logp = isTransient ? 4 : 5;
      }
      tf_select = 0;
      if (tf_select_rsv && tf_select_table[LM][4 * isTransient + 0 + tf_changed] != tf_select_table[LM][4 * isTransient + 2 + tf_changed])
         tf_select = opg_ec_dec_bit_logp(&dec, 1);
      for (i = start; i < end; i++) tf_res[i] = tf_select_table[LM][4 * isTransient + 2 * tf_select + tf_res[i]];
   }

   tell = opg_ec_tell(&dec);
   spread_decision = OPG_SPREAD_NORMAL;
   if (tell + 4 <= total_bits) spread_decision = opg_ec_dec_icdf(&dec, spread_icdf, 5);

   /* init_caps */
   {
      const uint8_t *caps = OPG_CACHE_CAPS50;
      for (i = 0; i < OPG_NBANDS; i++) {
         int Nb = (eBands[i + 1] - eBands[i]) << LM;
         cap[i] = (caps[OPG_NBANDS * (2 * LM + C - 1) + i] + 64) * C * Nb >> 2;
      }
   }

   dynalloc_logp = 6;
   total_bits <<= OPG_BITRES;
   tell = (int32_t)opg_ec_tell_frac(&dec);
   for (i = start; i < end; i++) {
      int width, quanta, dynalloc_loop_logp, boost;
      width = C * (eBands[i + 1] - eBands[i]) << LM;
      quanta = OPG_IMIN(width << OPG_BITRES, OPG_IMAX(6 << OPG_BITRES, width));
      dynalloc_loop_logp = dynalloc_logp;
      boost = 0;
      while (tell + (dynalloc_loop_logp << OPG_BITRES) < total_bits && boost < cap[i]) {
         int flag = opg_ec_dec_bit_logp(&dec, dynalloc_loop_logp);
         tell = (int32_t)opg_ec_tell_frac(&dec);
         if (!flag) break;
         boost += quanta;
         total_bits -= quanta;
         dynalloc_loop_logp = 1;
      }
      offsets[i] = boost;
      if (boost > 0) dynalloc_logp = OPG_IMAX(2, dynalloc_logp - 1);
   }

   alloc_trim = tell + (6 << OPG_BITRES) <= total_bits ? opg_ec_dec_icdf(&dec, trim_icdf, 7) : 5;

   bits = (((int32_t)len * 8) << OPG_BITRES) - (int32_t)opg_ec_tell_frac(&dec) - 1;
   anti_collapse_rsv = isTransient && LM >= 2 && bits >= ((LM + 2) << OPG_BITRES) ? (1 << OPG_BITRES) : 0;
   bits -= anti_collapse_rsv;

   codedBands = opg_compute_allocation(start, end, offsets, cap, alloc_trim, &intensity, &dual_stereo, bits, &balance, pulses,
                                       fine_quant, fine_priority, C, LM, &dec);

   /* unquant_fine_energy */
   for (i = start; i < end; i++) {
      int extra = fine_quant[i];
      if (extra <= 0) continue;
      if (opg_ec_tell(&dec) + C * extra > (int32_t)dec.storage * 8) continue;
      c = 0;
      do {
         int q2 = (int)opg_ec_dec_bits(&dec, extra);
         if (er) er->v[i][c].fine = (q2 + .5f) * (1 << (14 - extra)) * (1.f / 16384) - .5f;
      } while (++c < C);
   }

   {
      opg_work w;
      w.X = Xw;
      w.Y = Yw;
      w.S = Sw;
      w.ws = ws;
      w.norm = norm;
      w.out0 = X0;
      w.out1 = X1;
      w.gainE = anti_collapse ? 0 : E;
      w.silence = silence;
      seed = opg_quant_all_bands(&dec, resynth, start, end, C, collapse_masks, pulses, shortBlocks, spread_decision, dual_stereo,
                                 intensity, tf_res, len * (8 << OPG_BITRES) - anti_collapse_rsv, balance, LM, codedBands, seed,
                                 disable_inv, rot, &w, pw);
   }

   if (anti_collapse_rsv > 0) anti_collapse_on = (int)opg_ec_dec_bits(&dec, 1);
   opg_ec_settle(&dec);

   if (prog) {
      /* the program's header, and where each band's anti-collapse draws its noise (opg_anti_collapse's order: band by
         band, channel by channel, each collapsed block of N0 values) */
      opg_rec4 h;
      if (anti_collapse_on && !pw->overflow) {
         uint32_t d = pw->draws;
         for (i = start; i < end; i++) {
            int N0 = eBands[i + 1] - eBands[i];
            uint32_t depth = (uint32_t)((int)((uint32_t)(1 + pulses[i]) / (uint32_t)N0) >> LM);
            opg_prog_band(pw, i)->d = depth | d << 16;
            for (c = 0; c < C; c++) d += (uint32_t)opg_popc(~(uint32_t)collapse_masks[i * C + c] & ((1u << M) - 1)) * (uint32_t)N0;
         }
      }
      h.a = (uint32_t)pw->g_pulse0 | (uint32_t)pw->g_other0 << 16;
      h.b = (uint32_t)end | (uint32_t)C << 8 | (uint32_t)LM << 16 | (uint32_t)(shortBlocks ? M : 1) << 24;
      h.c = (uint32_t)spread_decision | (uint32_t)((anti_collapse_on ? OPG_PROG_AC : 0) | (silence ? OPG_PROG_SILENCE : 0)) << 8;
      h.d = (uint32_t)pw->g_pulse1 | (uint32_t)pw->g_other1 << 16;
      if (!pw->overflow) pw->at[0].lo[0] = h;
   }

   /* unquant_energy_finalise */
   {
      int prio, bits_left = len * 8 - opg_ec_tell(&dec);
      for (prio = 0; prio < 2; prio++) {
         for (i = start; i < end && bits_left >= C; i++) {
            if (fine_quant[i] >= OPG_MAX_FINE_BITS || fine_priority[i] != prio) continue;
            c = 0;
            do {
               int q2 = (int)opg_ec_dec_bits(&dec, 1);
               if (er) er->v[i][c].fin = (q2 - .5f) * (1 << (14 - fine_quant[i] - 1)) * (1.f / 16384);
               bits_left--;
            } while (++c < C);
         }
      }
   }

   if (rng_out) *rng_out = dec.rng;
   if (meta_out) {
      int flags = (silence ? OPG_F_SILENCE : 0) | (isTransient ? OPG_F_TRANSIENT : 0) | (intra_ener ? OPG_F_INTRA : 0)
                  | (postfilter_on ? OPG_F_PF : 0) | (anti_collapse_on ? OPG_F_ANTI_COLLAPSE : 0)
                  | ((dec.error || opg_ec_tell(&dec) > 8 * len) ? OPG_F_ERROR : 0)
                  | ((prog && pw->overflow) ? OPG_F_PROG_OVERFLOW : 0);
      uint32_t records = prog ? (uint32_t)OPG_IMIN(511, 1 + end + pw->n_pulse + pw->n_other) : 0;
      *meta_out = (uint32_t)postfilter_pitch | (uint32_t)postfilter_qg << 10 | (uint32_t)postfilter_tapset << 13
                  | (uint32_t)flags << 16 | records << 23;
   }

   if (resynth) {
      if (anti_collapse) {
         if (anti_collapse_on) opg_anti_collapse(X0, X1, collapse_masks, LM, C, start, end, E, P1, P2, pulses, seed);
         opg_denormalise_bands(X0, E, start, end, M, N, silence);
         if (C == 2) opg_denormalise_bands(X1, E + OPG_NBANDS, start, end, M, N, silence);
      } else {
         /* the bands were scaled as they were written; what denormalise_bands clears above the last band remains */
         for (i = M * eBands[end]; i < N; i++) X0[i] = 0;
         if (C == 2)
            for (i = M * eBands[end]; i < N; i++) X1[i] = 0;
      }
   }
}

#endif
