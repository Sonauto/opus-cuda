/* opus-cuda: decode stages

   The decode of a batch of streams as stages that have no ordering constraint inside a stage. Host and CUDA device
   code. The DSP follows libopus: clt_mdct_backward_c, opus_fft_impl and its butterflies, comb_filter with the constant
   part ordered as comb_filter_const_sse, celt_synthesis and deemphasis.

   Stage                        unit of work            needs
   1 parse                      frame                   packet bytes
   2 energy                     (song, band)            1; sequential over the song's frames, 2 channels of one band
   3 bands                      frame                   1 (previous frame's final range), 2
   4 imdct                      (frame, channel)        3
   5 tdac                       (frame, channel)        4 of this frame and of the previous one
   6 comb                       (frame, channel)        5; a thread at the first frame of a run of post-filtered frames walks
                                                        the run, every other thread returns at once
   7 de-emphasis state          (frame, channel)        6
   8 de-emphasis                (frame, channel)        6, and 7 of the previous frame

   Sample layout: each (song, channel) owns one lane of the sample buffer. A frame at song position p writes its MDCT
   coefficients (stage 3) and then its raw IMDCT output (stage 4) at lane[p + 60 .. p + 60 + N): the IMDCT of a frame covers
   that range, 60 samples later than the frame itself, and the 60-sample overhang is the overlap with the next frame. Stage 5
   turns lane[p .. p + 120) of every block into finished samples. A lane is the song's decoded length + 60 samples long.

   This file is a derivative work of libopus 1.6.1 (https://opus-codec.org/; opus-1.6.1.tar.gz, sha256
   6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1). The libopus files it derives from carry these
   notices, and the derived portions are distributed under the same terms:

   celt/mdct.c
      Copyright (c) 2007-2008 CSIRO
      Copyright (c) 2007-2008 Xiph.Org Foundation
      Written by Jean-Marc Valin
   celt/kiss_fft.c
      Copyright (c) 2003-2004, Mark Borgerding
      Lots of modifications by Jean-Marc Valin
      Copyright (c) 2005-2007, Xiph.Org Foundation
      Copyright (c) 2008,      Xiph.Org Foundation, CSIRO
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
   celt/x86/pitch_sse.c
      Copyright (c) 2014, Cisco Systems, INC
      Written by XiangMingZhu WeiZhou MinPeng YanWang
   src/opus_decoder.c
      Copyright (c) 2010 Xiph.Org Foundation, Skype Limited
      Copyright (c) 2024 Arm Limited
      Written by Jean-Marc Valin and Koen Vos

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
#ifndef OPG_STAGES_H
#define OPG_STAGES_H

#include "opg_celt.h"

struct opg_song_dev {
   uint64_t lane[2];        /* first sample of each channel's lane in the sample buffer */
   uint32_t first_frame;
   uint32_t n_frames;
   uint32_t n_samples;      /* decoded samples per channel, before the pre-skip and end trim */
   uint32_t out_samples;    /* samples per channel a player outputs (after both); 0 for a song not decoded */
   int16_t gain_q8;         /* OpusHead output gain, as FFmpeg hands it to OPUS_SET_GAIN */
   uint8_t channels;        /* output channels (OpusHead); 0 for a song that does not take the GPU path */
   uint8_t pad;
};

struct opg_ctx {
   const uint8_t *bytes;
   const opg_frame *frames;
   const opg_song_dev *songs;
   uint32_t *rng;           /* [frames] */
   uint32_t *meta;          /* [frames] */
   opg_erec *erec;          /* [frames] */
   float *ener;             /* [frames][3][2][21]: E, oldLogE, oldLogE2 for the frame */
   float *pcm;              /* lanes */
   float *dstate;           /* [frames][2]: de-emphasis memory after the frame */
   uint8_t *dflag;          /* [frames], fast mode: 1 where stage 6 has de-emphasised the frame */
   int fast;                /* fast mode (GPU): output equal to libopus's up to float rounding, not bit for bit */
   const float *rot;        /* [OPG_ROT_FLOATS]: the rotation table, or 0 */
   int prog;                /* stage 1 writes each frame's decode program and stage 3 runs it (opg_stage_bands_prog) */
   int prog_cap;            /* with prog: at most this many records per region (a test of the fallback), or 0 */
   const uint32_t *lcg;     /* [2][OPG_LCG_N + 1]: the noise generator n steps ahead (opg_lcg_fill), with prog */
   int n_frames;
   int n_songs;
};

#define OPG_ENER_FLOATS (3 * 2 * OPG_NBANDS)

/* The noise generator of the band reconstruction is seed' = a seed + c mod 2^32, so n steps of it are seed_n = A_n seed + C_n
   with A_n = a^n and C_n = c (a^(n-1) + ... + 1). A frame draws at most 2 x 800 values in its bands and as many in
   anti-collapse. */
#define OPG_LCG_N 4096

OPG_FN void opg_lcg_fill(uint32_t *t) {
   uint32_t A = 1, Cn = 0;
   for (int n = 0; n <= OPG_LCG_N; n++) {
      t[n] = A;
      t[OPG_LCG_N + 1 + n] = Cn;
      A = 1664525u * A;
      Cn = 1664525u * Cn + 1013904223u;
   }
}

/* the noise value drawn n steps after seed0 (n >= 1 is the first draw) */
OPG_FN uint32_t opg_lcg_at(const uint32_t *t, uint32_t seed0, uint32_t n) { return t[n] * seed0 + t[OPG_LCG_N + 1 + n]; }

/* ------------------------------------------------------------------------------------------------------------------------
   Inverse MDCT (celt/mdct.c, celt/kiss_fft.c)
   ------------------------------------------------------------------------------------------------------------------------ */

struct opg_cpx {
   float r, i;
};

#define OPG_C_MUL(m, a, b)                                                                                                    \
   do {                                                                                                                       \
      (m).r = (a).r * (b).r - (a).i * (b).i;                                                                                  \
      (m).i = (a).r * (b).i + (a).i * (b).r;                                                                                  \
   } while (0)

/* The butterflies of kiss_fft.c, one at a time. Within a stage every butterfly touches its own points, so a stage's
   butterflies can run in any order, or all at once, with the same result. */

/* kf_bfly2 (m == 4): one group of 8 points */
OPG_FN void opg_bfly2_item(opg_cpx *Fout) {
   const float tw = 0.7071067812f;
   opg_cpx *Fout2 = Fout + 4;
   opg_cpx t;
   t = Fout2[0];
   Fout2[0].r = Fout[0].r - t.r;
   Fout2[0].i = Fout[0].i - t.i;
   Fout[0].r += t.r;
   Fout[0].i += t.i;

   t.r = (Fout2[1].r + Fout2[1].i) * tw;
   t.i = (Fout2[1].i - Fout2[1].r) * tw;
   Fout2[1].r = Fout[1].r - t.r;
   Fout2[1].i = Fout[1].i - t.i;
   Fout[1].r += t.r;
   Fout[1].i += t.i;

   t.r = Fout2[2].i;
   t.i = -Fout2[2].r;
   Fout2[2].r = Fout[2].r - t.r;
   Fout2[2].i = Fout[2].i - t.i;
   Fout[2].r += t.r;
   Fout[2].i += t.i;

   t.r = (Fout2[3].i - Fout2[3].r) * tw;
   t.i = (-(Fout2[3].i + Fout2[3].r)) * tw;
   Fout2[3].r = Fout[3].r - t.r;
   Fout2[3].i = Fout[3].i - t.i;
   Fout[3].r += t.r;
   Fout[3].i += t.i;
}

/* kf_bfly4 with m == 1: 4 points */
OPG_FN void opg_bfly4_m1_item(opg_cpx *Fout) {
   opg_cpx scratch0, scratch1;
   scratch0.r = Fout[0].r - Fout[2].r;
   scratch0.i = Fout[0].i - Fout[2].i;
   Fout[0].r += Fout[2].r;
   Fout[0].i += Fout[2].i;
   scratch1.r = Fout[1].r + Fout[3].r;
   scratch1.i = Fout[1].i + Fout[3].i;
   Fout[2].r = Fout[0].r - scratch1.r;
   Fout[2].i = Fout[0].i - scratch1.i;
   Fout[0].r += scratch1.r;
   Fout[0].i += scratch1.i;
   scratch1.r = Fout[1].r - Fout[3].r;
   scratch1.i = Fout[1].i - Fout[3].i;
   Fout[1].r = scratch0.r + scratch1.i;
   Fout[1].i = scratch0.i - scratch1.r;
   Fout[3].r = scratch0.r - scratch1.i;
   Fout[3].i = scratch0.i + scratch1.r;
}

/* kf_bfly4 with m > 1: points Fout[0], Fout[m], Fout[2m], Fout[3m] */
OPG_FN void opg_bfly4_item(opg_cpx *Fout, int m, opg_cpx tw1, opg_cpx tw2, opg_cpx tw3) {
   opg_cpx scratch[6];
   const int m2 = 2 * m, m3 = 3 * m;
   OPG_C_MUL(scratch[0], Fout[m], tw1);
   OPG_C_MUL(scratch[1], Fout[m2], tw2);
   OPG_C_MUL(scratch[2], Fout[m3], tw3);
   scratch[5].r = Fout->r - scratch[1].r;
   scratch[5].i = Fout->i - scratch[1].i;
   Fout->r += scratch[1].r;
   Fout->i += scratch[1].i;
   scratch[3].r = scratch[0].r + scratch[2].r;
   scratch[3].i = scratch[0].i + scratch[2].i;
   scratch[4].r = scratch[0].r - scratch[2].r;
   scratch[4].i = scratch[0].i - scratch[2].i;
   Fout[m2].r = Fout->r - scratch[3].r;
   Fout[m2].i = Fout->i - scratch[3].i;
   Fout->r += scratch[3].r;
   Fout->i += scratch[3].i;
   Fout[m].r = scratch[5].r + scratch[4].i;
   Fout[m].i = scratch[5].i - scratch[4].r;
   Fout[m3].r = scratch[5].r - scratch[4].i;
   Fout[m3].i = scratch[5].i + scratch[4].r;
}

/* kf_bfly3: points Fout[0], Fout[m], Fout[2m] */
OPG_FN void opg_bfly3_item(opg_cpx *Fout, int m, opg_cpx tw1, opg_cpx tw2, opg_cpx epi3) {
   opg_cpx scratch[5];
   const int m2 = 2 * m;
   OPG_C_MUL(scratch[1], Fout[m], tw1);
   OPG_C_MUL(scratch[2], Fout[m2], tw2);
   scratch[3].r = scratch[1].r + scratch[2].r;
   scratch[3].i = scratch[1].i + scratch[2].i;
   scratch[0].r = scratch[1].r - scratch[2].r;
   scratch[0].i = scratch[1].i - scratch[2].i;
   Fout[m].r = Fout->r - scratch[3].r * .5f;
   Fout[m].i = Fout->i - scratch[3].i * .5f;
   scratch[0].r = scratch[0].r * epi3.i;
   scratch[0].i = scratch[0].i * epi3.i;
   Fout->r += scratch[3].r;
   Fout->i += scratch[3].i;
   Fout[m2].r = Fout[m].r + scratch[0].i;
   Fout[m2].i = Fout[m].i - scratch[0].r;
   Fout[m].r = Fout[m].r - scratch[0].i;
   Fout[m].i = Fout[m].i + scratch[0].r;
}

/* kf_bfly5: points Fout0[0], Fout0[m], ... Fout0[4m] */
OPG_FN void opg_bfly5_item(opg_cpx *Fout0, int m, opg_cpx t1, opg_cpx t2, opg_cpx t3, opg_cpx t4, opg_cpx ya, opg_cpx yb) {
   opg_cpx *Fout1 = Fout0 + m, *Fout2 = Fout0 + 2 * m, *Fout3 = Fout0 + 3 * m, *Fout4 = Fout0 + 4 * m;
   opg_cpx scratch[13];
   scratch[0] = *Fout0;
   OPG_C_MUL(scratch[1], *Fout1, t1);
   OPG_C_MUL(scratch[2], *Fout2, t2);
   OPG_C_MUL(scratch[3], *Fout3, t3);
   OPG_C_MUL(scratch[4], *Fout4, t4);
   scratch[7].r = scratch[1].r + scratch[4].r;
   scratch[7].i = scratch[1].i + scratch[4].i;
   scratch[10].r = scratch[1].r - scratch[4].r;
   scratch[10].i = scratch[1].i - scratch[4].i;
   scratch[8].r = scratch[2].r + scratch[3].r;
   scratch[8].i = scratch[2].i + scratch[3].i;
   scratch[9].r = scratch[2].r - scratch[3].r;
   scratch[9].i = scratch[2].i - scratch[3].i;
   Fout0->r = Fout0->r + (scratch[7].r + scratch[8].r);
   Fout0->i = Fout0->i + (scratch[7].i + scratch[8].i);
   scratch[5].r = scratch[0].r + (scratch[7].r * ya.r + scratch[8].r * yb.r);
   scratch[5].i = scratch[0].i + (scratch[7].i * ya.r + scratch[8].i * yb.r);
   scratch[6].r = scratch[10].i * ya.i + scratch[9].i * yb.i;
   scratch[6].i = -(scratch[10].r * ya.i + scratch[9].r * yb.i);
   Fout1->r = scratch[5].r - scratch[6].r;
   Fout1->i = scratch[5].i - scratch[6].i;
   Fout4->r = scratch[5].r + scratch[6].r;
   Fout4->i = scratch[5].i + scratch[6].i;
   scratch[11].r = scratch[0].r + (scratch[7].r * yb.r + scratch[8].r * ya.r);
   scratch[11].i = scratch[0].i + (scratch[7].i * yb.r + scratch[8].i * ya.r);
   scratch[12].r = scratch[9].i * ya.i - scratch[10].i * yb.i;
   scratch[12].i = scratch[10].r * yb.i - scratch[9].r * ya.i;
   Fout2->r = scratch[11].r + scratch[12].r;
   Fout2->i = scratch[11].i + scratch[12].i;
   Fout3->r = scratch[11].r - scratch[12].r;
   Fout3->i = scratch[11].i - scratch[12].i;
}

/* opus_fft_impl for the mode's four FFT sizes (shift 0..3 is nfft 480, 240, 120, 60), as stages of independent butterflies.
   Stage 0 runs first. */
struct opg_fft_stage {
   int p;         /* radix */
   int m;         /* butterfly span */
   int N;         /* groups */
   int mm;        /* group stride */
   int fstride;   /* twiddle stride */
   int items;     /* independent butterflies in the stage */
};

OPG_FN int opg_fft_stages(int shift) { return shift == 0 ? 5 : (shift == 3 ? 3 : 4); }

OPG_FN opg_fft_stage opg_fft_stage_of(int shift, int stage) {
   static const int16_t factors[4][10] = {
       {5, 96, 3, 32, 4, 8, 2, 4, 4, 1}, {5, 48, 3, 16, 4, 4, 4, 1, 0, 0}, {5, 24, 3, 8, 2, 4, 4, 1, 0, 0}, {5, 12, 3, 4, 4, 1, 0, 0, 0, 0}};
   const int16_t *fac = factors[shift];
   opg_fft_stage st;
   int L = opg_fft_stages(shift);
   int i = L - 1 - stage, k, fs = 1;
   for (k = 0; k < i; k++) fs *= fac[2 * k];
   st.p = fac[2 * i];
   st.m = fac[2 * i + 1];
   st.N = fs;
   st.mm = i != 0 ? fac[2 * i - 1] : 1;
   st.fstride = fs << shift;
   st.items = (st.p == 2 || (st.p == 4 && st.m == 1)) ? st.N : st.N * st.m;
   return st;
}

/* butterfly w of a stage */
OPG_FN_INLINE void opg_fft_item(opg_cpx *fout, const opg_fft_stage *st, int w) {
   const opg_cpx *tw = (const opg_cpx *)OPG_FFT_TWIDDLES;
   if (st->p == 2) {
      opg_bfly2_item(fout + 8 * w);
   } else if (st->p == 4 && st->m == 1) {
      opg_bfly4_m1_item(fout + 4 * w);
   } else {
      int i = w / st->m, j = w - i * st->m, fs = st->fstride;
      opg_cpx *F = fout + i * st->mm + j;
      if (st->p == 4)
         opg_bfly4_item(F, st->m, tw[j * fs], tw[2 * j * fs], tw[3 * j * fs]);
      else if (st->p == 3)
         opg_bfly3_item(F, st->m, tw[j * fs], tw[2 * j * fs], tw[fs * st->m]);
      else
         opg_bfly5_item(F, st->m, tw[j * fs], tw[2 * j * fs], tw[3 * j * fs], tw[4 * j * fs], tw[fs * st->m], tw[fs * 2 * st->m]);
   }
}

OPG_FN const float *opg_mdct_trig(int shift) {
   return OPG_MDCT_TWIDDLES960 + (shift == 0 ? 0 : (shift == 1 ? 960 : (shift == 2 ? 1440 : 1680)));
}

OPG_FN const int16_t *opg_fft_bitrev(int shift) {
   return shift == 0 ? OPG_FFT_BITREV480 : (shift == 1 ? OPG_FFT_BITREV240 : (shift == 2 ? OPG_FFT_BITREV120 : OPG_FFT_BITREV60));
}

/* clt_mdct_backward's pre-rotation, item i of N4: from two coefficients x1 = in[2 i stride] and
   x2 = in[stride (N2 - 1) - 2 i stride], one complex point (bit-reversed). */
OPG_FN void opg_imdct_pre_point(float x1, float x2, float *buf, int shift, int i) {
   int N2 = 960 >> shift, N4 = N2 >> 1;
   const float *t = opg_mdct_trig(shift);
   int rev = opg_fft_bitrev(shift)[i];
   float yr = x2 * t[i] + x1 * t[N4 + i];
   float yi = x1 * t[i] - x2 * t[N4 + i];
   buf[2 * rev + 1] = yr;
   buf[2 * rev] = yi;
}

OPG_FN void opg_imdct_pre_item(const float *in, int stride, float *buf, int shift, int i) {
   int N2 = 960 >> shift;
   opg_imdct_pre_point(in[2 * i * stride], in[stride * (N2 - 1) - 2 * i * stride], buf, shift, i);
}

/* clt_mdct_backward's post-rotation, item i of (N4 + 1) / 2: the i-th pair from each end. */
OPG_FN void opg_imdct_post_item(float *buf, int shift, int i) {
   int N2 = 960 >> shift, N4 = N2 >> 1;
   const float *t = opg_mdct_trig(shift);
   float *yp0 = buf + 2 * i;
   float *yp1 = buf + N2 - 2 - 2 * i;
   float re, im, yr, yi, t0, t1;
   re = yp0[1];
   im = yp0[0];
   t0 = t[i];
   t1 = t[N4 + i];
   yr = re * t0 + im * t1;
   yi = re * t1 - im * t0;
   re = yp1[1];
   im = yp1[0];
   yp0[0] = yr;
   yp1[1] = yi;
   t0 = t[(N4 - i - 1)];
   t1 = t[(N2 - i - 1)];
   yr = re * t0 + im * t1;
   yi = re * t1 - im * t0;
   yp1[0] = yr;
   yp0[1] = yi;
}

/* clt_mdct_backward without the final window mix: N2 coefficients in[0], in[stride], ... become the N2 values libopus leaves
   at out[overlap/2 .. overlap/2 + N2). shift 0..3 is N2 = 960, 480, 240, 120. */
OPG_FN void opg_imdct(const float *in, int stride, float *buf, int shift) {
   int i, k, N4 = 480 >> shift, L = opg_fft_stages(shift);
   for (i = 0; i < N4; i++) opg_imdct_pre_item(in, stride, buf, shift, i);
   for (k = 0; k < L; k++) {
      opg_fft_stage st = opg_fft_stage_of(shift, k);
      for (i = 0; i < st.items; i++) opg_fft_item((opg_cpx *)buf, &st, i);
   }
   for (i = 0; i < (N4 + 1) >> 1; i++) opg_imdct_post_item(buf, shift, i);
}

/* ------------------------------------------------------------------------------------------------------------------------
   Pitch post-filter (celt/celt.c comb_filter; the constant part ordered as celt/x86/pitch_sse.c comb_filter_const_sse)
   ------------------------------------------------------------------------------------------------------------------------ */

/* One comb_filter call: the first `overlap` samples cross-fade from the (T0, g0) filter to the (T1, g1) filter, the rest use
   (T1, g1) alone. */
struct opg_comb {
   int T0, T1, overlap;
   int active;         /* 0: the call changes nothing */
   int tail;           /* 0: nothing after the cross-fade (g1 == 0) */
   int lo;             /* x[j] for j < lo lies before the song's first sample: libopus's zeroed history, read as 0 */
   float g00, g01, g02, g10, g11, g12;
};

OPG_FN opg_comb opg_comb_setup(int T0, int T1, float g0, float g1, int tapset0, int tapset1) {
   static const float gains[3][3] = {{0.3066406250f, 0.2170410156f, 0.1296386719f},
                                     {0.4638671875f, 0.2680664062f, 0.f},
                                     {0.7998046875f, 0.1000976562f, 0.f}};
   opg_comb s;
   s.active = !(g0 == 0 && g1 == 0);
   s.T0 = OPG_IMAX(T0, 15);
   s.T1 = OPG_IMAX(T1, 15);
   s.g00 = g0 * gains[tapset0][0];
   s.g01 = g0 * gains[tapset0][1];
   s.g02 = g0 * gains[tapset0][2];
   s.g10 = g1 * gains[tapset1][0];
   s.g11 = g1 * gains[tapset1][1];
   s.g12 = g1 * gains[tapset1][2];
   s.overlap = (g0 == g1 && s.T0 == s.T1 && tapset0 == tapset1) ? 0 : OPG_OVERLAP;
   s.tail = g1 != 0;
   s.lo = -0x40000000;
   return s;
}

/* a history sample: 0 before the song's first sample (a predicated load, so nothing before the lane is read) */
#define OPG_CX(j) ((j) >= s->lo ? x[(j)] : 0.f)

/* sample i of the cross-fade; x indexes the samples (a pointer, or the GPU post-filter's ring) */
template <class X>
OPG_FN float opg_comb_fade_sample(X x, int i, const opg_comb *s) {
   float w = OPG_WINDOW120[i];
   float f = w * w;
   int T0 = s->T0, T1 = s->T1;
   return x[i] + ((1.0f - f) * s->g00) * OPG_CX(i - T0) + ((1.0f - f) * s->g01) * (OPG_CX(i - T0 + 1) + OPG_CX(i - T0 - 1))
          + ((1.0f - f) * s->g02) * (OPG_CX(i - T0 + 2) + OPG_CX(i - T0 - 2)) + (f * s->g10) * OPG_CX(i - T1)
          + (f * s->g11) * (OPG_CX(i - T1 + 1) + OPG_CX(i - T1 - 1)) + (f * s->g12) * (OPG_CX(i - T1 + 2) + OPG_CX(i - T1 - 2));
}

/* sample i after the cross-fade */
template <class X>
OPG_FN float opg_comb_tail_sample(X x, int i, const opg_comb *s) {
   int T1 = s->T1;
   float yi = x[i] + s->g10 * OPG_CX(i - T1);
   float yi2 = s->g11 * (OPG_CX(i - T1 - 1) + OPG_CX(i - T1 + 1)) + s->g12 * (OPG_CX(i - T1 + 2) + OPG_CX(i - T1 - 2));
   return yi + yi2;
}

/* In place on x[0..N), reading x[-T-2 ..], of which x[j] for j < lo (before the song) as 0. N is 120 or a multiple of 120. */
OPG_FN void opg_comb_filter(float *x, int T0, int T1, int N, float g0, float g1, int tapset0, int tapset1, int lo) {
   opg_comb s = opg_comb_setup(T0, T1, g0, g1, tapset0, tapset1);
   s.lo = lo;
   int i;
   if (!s.active) return;
   for (i = 0; i < s.overlap; i++) x[i] = opg_comb_fade_sample(x, i, &s);
   if (!s.tail) return;
   for (; i < N; i++) x[i] = opg_comb_tail_sample(x, i, &s);
}

/* ------------------------------------------------------------------------------------------------------------------------
   Stages
   ------------------------------------------------------------------------------------------------------------------------ */

/* Where frame i's decode program lives: the frame's coefficient region (N samples from f.pos + 60) of each channel's lane,
   from its first 16-byte boundary. */
OPG_FN opg_rec4 *opg_prog_region(const opg_ctx *c, const opg_frame *f, const opg_song_dev *s, int ch, int *cap) {
   const uint64_t at = s->lane[ch] + f->pos + 60, first = (at + 3) & ~(uint64_t)3;
   int n = (int)((at + (120u << f->LM) - first) >> 2);
   if (c->prog_cap > 0 && n > c->prog_cap) n = c->prog_cap;
   *cap = n;
   return (opg_rec4 *)(c->pcm + first);
}

/* The program's record arrays: at[0] for an ordinary frame; for a split frame at[0] in the part of each region that the
   first group's output (its first M * eBands[OPG_GROUP_BAND] samples) covers, at[1] in the rest. Returns whether the
   frame is split. */
OPG_FN int opg_prog_layout(const opg_ctx *c, const opg_frame *f, const opg_song_dev *s, opg_prog_at *at) {
   const int split = opg_prog_split(f->LM, opg_frame_end_band(f));
   opg_rec4 *r[2] = {0, 0};
   int n[2] = {0, 0}, k[2] = {0, 0};
   for (int ch = 0; ch < s->channels; ch++) {
      r[ch] = opg_prog_region(c, f, s, ch, &n[ch]);
      k[ch] = n[ch];
      if (split) {
         const int64_t from = (int64_t)(s->lane[ch] + f->pos + 60), first = (from + 3) & ~(int64_t)3;
         const int64_t covered = from + ((int64_t)OPG_EBANDS[OPG_GROUP_BAND] << f->LM) - first;  /* the first group's output */
         k[ch] = (int)OPG_IMIN((int64_t)n[ch], (covered + 3) >> 2);
      }
   }
   at[0].lo = r[0];
   at[0].hi = r[1];
   at[0].cap_lo = k[0];
   at[0].cap = k[0] + k[1];
   if (split) {
      at[1].lo = r[0] + k[0];
      at[1].hi = r[1] ? r[1] + k[1] : 0;
      at[1].cap_lo = n[0] - k[0];
      at[1].cap = n[0] - k[0] + n[1] - k[1];
   }
   return split;
}

/* 1: parse frame i (and write its decode program when the context asks for programs) */
OPG_FN_INLINE void opg_stage_parse(const opg_ctx *c, int i) {
   opg_frame f = c->frames[i];
   opg_prog_w pw;      /* passed even when unused: a pointer that may be null would keep the writer's state in memory */
   if (f.len < 2) {
      c->rng[i] = 0;
      c->meta[i] = 0;
      return;
   }
   pw.on = c->prog;
   if (pw.on) {
      pw.split = opg_prog_layout(c, &f, &c->songs[f.song], pw.at);
      pw.end = opg_frame_end_band(&f);
      pw.n_pulse = pw.n_other = 0;
      pw.g_pulse0 = pw.g_pulse1 = pw.g_other0 = pw.g_other1 = 0;
      /* the header and the band records are in the first region of their array */
      pw.overflow = pw.at[0].cap_lo < opg_prog_first_leaf(pw.split, pw.end, 0)
                    || (pw.split && pw.at[1].cap_lo < opg_prog_first_leaf(pw.split, pw.end, 1));
      pw.draws = 0;
   }
   opg_decode_frame(c->bytes + f.off, f.len, f.LM, opg_frame_channels(&f), opg_frame_end_band(&f), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    1, 0, 0, 0, 0, &c->rng[i], &c->meta[i], &c->erec[i], &pw);
}

/* 2: the energy recurrence of one band over the frames of one song: libopus's oldBandE, oldLogE and oldLogE2 for that band
   (celt_decode_with_ec and unquant_coarse_energy / unquant_fine_energy / unquant_energy_finalise). The stage costs as much
   as the batch's longest song, and the recurrence carries only a few values from frame to frame, so the frames' inputs
   are loaded in chunks of OPG_ENER_AHEAD before they are used: the chunk's loads overlap instead of each frame waiting on
   its own. Fixed trip counts and predicates (no early exits) keep every array index a constant once unrolled, so a chunk
   stays in registers. */
#define OPG_ENER_AHEAD 8

struct opg_ener_in {
   int lm, nc, nb, fl;
   float q[2], pv[2], fine[2], fin[2];
};

#ifdef __CUDA_ARCH__
#define OPG_UNROLL _Pragma("unroll")
#else
#define OPG_UNROLL
#endif

/* SEG (fast mode's segments): frames below `to` only; else the song's frames */
template <bool SEG>
OPG_FN_INLINE void opg_ener_load(const opg_ctx *c, const opg_song_dev *s, int band, uint32_t k0, uint32_t to,
                                 opg_ener_in *in) {
   OPG_UNROLL
   for (int u = 0; u < OPG_ENER_AHEAD; u++)
      if (k0 + u < (SEG ? to : s->n_frames)) {
         const uint32_t fi = s->first_frame + k0 + u;
         const opg_frame f = c->frames[fi];
         const opg_erec *er = &c->erec[fi];
         in[u].lm = f.LM;
         in[u].nc = opg_frame_channels(&f);
         in[u].nb = opg_frame_end_band(&f);
         in[u].fl = OPG_META_FLAGS(c->meta[fi]);
         OPG_UNROLL
         for (int ch = 0; ch < 2; ch++) {
            const opg_erec4 r = er->v[band][ch];
            in[u].q[ch] = r.q;
            in[u].pv[ch] = r.prev;
            in[u].fine[ch] = r.fine;
            in[u].fin[ch] = r.fin;
         }
      }
}

/* frames k0 .. k0 + AHEAD - 1 of the song; with SEG those below `to`, and outputs only for those from `from` on */
template <bool SEG, int AHEAD = OPG_ENER_AHEAD>
OPG_FN_INLINE void opg_ener_run(const opg_ctx *c, const opg_song_dev *s, int band, uint32_t k0, uint32_t from, uint32_t to,
                                const opg_ener_in *in, float *E, float *L1, float *L2) {
   static const float pred_coef[4] = {29440 / 32768.f, 26112 / 32768.f, 21248 / 32768.f, 16384 / 32768.f};
   OPG_UNROLL
   for (int u = 0; u < AHEAD; u++)
      if (k0 + u < (SEG ? to : s->n_frames)) {
         const uint32_t fi = s->first_frame + k0 + u;
         const int flags = in[u].fl, C = in[u].nc, end = in[u].nb;
         float *out = c->ener + (size_t)fi * OPG_ENER_FLOATS;
         if (C == 1) E[0] = E[0] > E[1] ? E[0] : E[1];
         if (band < end) {
            float coef = (flags & OPG_F_INTRA) ? 0 : pred_coef[in[u].lm];
            OPG_UNROLL
            for (int ch = 0; ch < 2; ch++)
               if (ch < C) {
                  float tmp;
                  E[ch] = -9.f > E[ch] ? -9.f : E[ch];
                  tmp = coef * E[ch] + in[u].pv[ch] + in[u].q[ch];
                  E[ch] = tmp;
               }
            OPG_UNROLL
            for (int ch = 0; ch < 2; ch++)
               if (ch < C) E[ch] += in[u].fine[ch];
            OPG_UNROLL
            for (int ch = 0; ch < 2; ch++)
               if (ch < C) E[ch] += in[u].fin[ch];
         }
         if (!SEG || k0 + u >= from) {
            OPG_UNROLL
            for (int ch = 0; ch < 2; ch++) {
               out[ch * OPG_NBANDS + band] = E[ch];
               out[2 * OPG_NBANDS + ch * OPG_NBANDS + band] = L1[ch];
               out[4 * OPG_NBANDS + ch * OPG_NBANDS + band] = L2[ch];
            }
         }
         if (flags & OPG_F_SILENCE) {
            E[0] = -28.f;
            if (C == 2) E[1] = -28.f;
         }
         if (C == 1) E[1] = E[0];
         if (!(flags & OPG_F_TRANSIENT)) {
            L2[0] = L1[0];
            L1[0] = E[0];
            L2[1] = L1[1];
            L1[1] = E[1];
         } else {
            L1[0] = L1[0] < E[0] ? L1[0] : E[0];
            L1[1] = L1[1] < E[1] ? L1[1] : E[1];
         }
         if (band >= end) {
            E[0] = E[1] = 0;
            L1[0] = L2[0] = L1[1] = L2[1] = -28.f;
         }
      }
}

OPG_FN void opg_stage_energy(const opg_ctx *c, int song, int band) {
   const opg_song_dev *s = &c->songs[song];
   float E[2] = {0, 0}, L1[2] = {-28.f, -28.f}, L2[2] = {-28.f, -28.f};
   opg_ener_in in[OPG_ENER_AHEAD];
   if (s->channels == 0) return;
   for (uint32_t k0 = 0; k0 < s->n_frames; k0 += OPG_ENER_AHEAD) {
      opg_ener_load<false>(c, s, band, k0, 0, in);
      opg_ener_run<false>(c, s, band, k0, 0, 0, in, E, L1, L2);
   }
}

/* Fast mode: the recurrence of one band over segment seg (OPG_ENER_SEG frames) of one song, started OPG_ENER_WARM frames
   before the segment from the song's initial state instead of from the true state there. Each frame's prediction scales
   the previous energy by at most 0.9, intra frames and silence replace it, and the clamps and the mono frames' maximum
   only bring two states closer; so by the segment's first frame the start's influence is below 0.9^OPG_ENER_WARM
   (1e-11). Equal to the sequential recurrence up to that and float rounding: what fast mode allows. */
#define OPG_ENER_SEG 1024
#define OPG_ENER_WARM 256

OPG_FN void opg_stage_energy_seg(const opg_ctx *c, int song, int band, uint32_t seg) {
   const opg_song_dev *s = &c->songs[song];
   float E[2] = {0, 0}, L1[2] = {-28.f, -28.f}, L2[2] = {-28.f, -28.f};
   opg_ener_in in[OPG_ENER_AHEAD];
   const uint32_t from = seg * OPG_ENER_SEG;
   if (s->channels == 0 || from >= s->n_frames) return;
   const uint32_t to = OPG_IMIN(from + OPG_ENER_SEG, s->n_frames), start = from > OPG_ENER_WARM ? from - OPG_ENER_WARM : 0;
   for (uint32_t k0 = start; k0 < to; k0 += OPG_ENER_AHEAD) {
      opg_ener_load<true>(c, s, band, k0, to, in);
      opg_ener_run<true>(c, s, band, k0, from, to, in, E, L1, L2);
   }
}

/* 3: parse frame i again and reconstruct its MDCT coefficients into the lanes (celt_decode_with_ec through
   denormalise_bands, and celt_synthesis's handling of a mono frame in a stereo stream). Xw, Yw and Sw are the caller's
   workspace: three arrays of 176 elements with stride ws. */
OPG_FN_INLINE void opg_stage_bands_ws(const opg_ctx *c, int i, float *Xw, float *Yw, float *Sw, int ws) {
   opg_frame f = c->frames[i];
   const opg_song_dev *s;
   float norm[2 * 8 * 78];
   float *X0, *X1 = 0;
   const float *en;
   uint32_t seed;
   int C, N, j, ch;
   if (f.len < 2) return;
   s = &c->songs[f.song];
   C = opg_frame_channels(&f);
   N = 120 << f.LM;
   X0 = c->pcm + s->lane[0] + f.pos + 60;
   if (s->channels == 2) X1 = c->pcm + s->lane[1] + f.pos + 60;
   if (f.pos == 0)
      for (ch = 0; ch < s->channels; ch++)
         for (j = 0; j < 60; j++) c->pcm[s->lane[ch] + j] = 0;
   seed = ((uint32_t)i == s->first_frame) ? 0 : c->rng[i - 1];
   en = c->ener + (size_t)i * OPG_ENER_FLOATS;
   opg_decode_frame(c->bytes + f.off, f.len, f.LM, C, opg_frame_end_band(&f), 1, seed, en, en + 2 * OPG_NBANDS, en + 4 * OPG_NBANDS,
                    X0, X1, Xw, Yw, Sw, ws, norm, c->rot, (OPG_META_FLAGS(c->meta[i]) & OPG_F_ANTI_COLLAPSE) != 0, 0, 0, 0, 0, 0);
   if (C == 1 && s->channels == 2)
      for (j = 0; j < N; j++) X1[j] = X0[j];
}

OPG_FN_INLINE void opg_stage_bands(const opg_ctx *c, int i) {
   float Xw[176], Yw[176], Sw[176];
   opg_stage_bands_ws(c, i, Xw, Yw, Sw, 1);
}

/* 3 from the decode program ---------------------------------------------------------------------------------------------

   One warp reconstructs one frame from the program its parse wrote, with the frame's bands in shared memory: first every
   leaf with pulses, a lane per leaf (cwrsi, the scaling and the spreading rotation are sequential within a leaf, and the
   leaves are independent); then the bands in order (folding reads earlier bands), each step spread over the lanes element
   by element; then the frame's coefficients go to the lane once, coalesced. Every coefficient gets libopus's operations
   in libopus's order. Only the order between independent elements changes, and the noise generator is evaluated in
   closed form at each value's position in libopus's sequence (opg_lcg_at).

   Code between OPG_LANES(l) and OPG_LANES_END is run by every lane l of the warp, and then the lanes synchronise. Inside
   such a step a lane reads only what was written before the step or what it wrote itself, so that the CPU form, which
   runs the 32 lanes of a step one after another, computes the same thing. Everything outside the steps is the same in
   every lane. */
#ifdef __CUDA_ARCH__
#define OPG_LANES(l) {                                                                                                        \
      const int l = (int)(threadIdx.x & 31);
#define OPG_LANES_END                                                                                                         \
   }                                                                                                                          \
   __syncwarp();
#else
#define OPG_LANES(l) for (int l = 0; l < 32; l++) {
#define OPG_LANES_END }
#endif

/* A split frame (opg_prog_split: 20 ms, bands above OPG_GROUP_BAND) is reconstructed in two groups of bands, each written
   out before the next, so the workspace holds at most 480 coefficients per channel instead of 800. */
#define OPG_MAXCOEF (8 * 60)
#define OPG_NORM_HALF (8 * 78)

#define OPG_FOLD_FLOATS (2 * OPG_NORM_HALF)
#define OPG_NORM_FLOATS (OPG_FOLD_FLOATS + 2 * 176)   /* the folding buffer, a band's folding source, scratch */
#define OPG_NORM_SLOTS 4096           /* folding buffers in device memory: at most this many stage-3 blocks at once */

/* One frame's workspace (a warp's shared memory). libopus's norm, the folding buffer, is not in it: it is written as
   each band is finished, which costs no waiting, and read only where a band folds, so it lives in device memory (a slot
   of OPG_NORM_FLOATS per block). So do a band's folding source, when it has to be transformed from the folding buffer
   (time-frequency changes, short blocks), and the scratch of the (de)interleave. The shared memory left buys more warps
   per SM: stage 3 is latency-bound, its time in proportion to 1 / (blocks per SM). */
struct opg_bws {
   float X[OPG_MAXCOEF], Y[OPG_MAXCOEF];  /* a group of the frame's normalised bands */
   float part[8];                        /* partial sums of inner products */
   float g[2][OPG_NBANDS];               /* each band's gain (denormalise_bands) */
};

/* opg_inner_prod in two steps: partial sum r (0..3) of the four the x86 build keeps, then the sum of the four and the
   tail */
OPG_FN float opg_part_sum(const float *x, const float *y, int N, int r) {
   float s = 0;
   for (int i = 0; i < N - 3; i += 4) s = s + x[i + r] * y[i + r];
   return s;
}

OPG_FN float opg_part_finish(const float *part, const float *x, const float *y, int N) {
   float s0 = part[0], s1 = part[1], s2 = part[2], s3 = part[3], xy;
   int i = 0;
   while (i < N - 3) i += 4;
   s0 = s0 + s2;
   s1 = s1 + s3;
   xy = s0 + s1;
   for (; i < N; i++) xy = xy + x[i] * y[i];
   return xy;
}

/* lane l's pairs of haar1 */
OPG_FN void opg_lane_haar1(float *X, int N0, int stride, int l) {
   const int h = N0 >> 1;
   for (int p = l; p < stride * h; p += 32) {
      const int i = p / h, j = p - i * h;
      float tmp1 = .70710678f * X[stride * 2 * j + i];
      float tmp2 = .70710678f * X[stride * (2 * j + 1) + i];
      X[stride * 2 * j + i] = tmp1 + tmp2;
      X[stride * (2 * j + 1) + i] = tmp1 - tmp2;
   }
}

/* opg_renormalise_vector on x[0..N) */
OPG_FN_INLINE void opg_warp_renormalise(opg_bws *w, float *x, int N, float gain) {
   OPG_LANES(l)
   if (l < 4) w->part[l] = opg_part_sum(x, x, N, l);
   OPG_LANES_END
   const float E = 1e-15f + opg_part_finish(w->part, x, x, N);
   const float g = (1.f / sqrtf(E)) * gain;
   OPG_LANES(l)
   for (int j = l; j < N; j += 32) x[j] = g * x[j];
   OPG_LANES_END
}

/* opg_deinterleave_hadamard from src into dst (no copy back) */
OPG_FN_INLINE void opg_warp_deinterleave(const float *src, float *dst, int N0, int stride, int hadamard) {
   const int *ordery = hadamard ? opg_ordery(stride) : 0;
   OPG_LANES(l)
   for (int p = l; p < N0 * stride; p += 32) {
      const int i = p / N0, j = p - i * N0;
      dst[((hadamard ? ordery[i] : i) * N0 + j)] = src[j * stride + i];
   }
   OPG_LANES_END
}

/* opg_interleave_hadamard of x in place, through tmp */
OPG_FN_INLINE void opg_warp_interleave(float *x, float *tmp, int N0, int stride, int hadamard) {
   const int *ordery = hadamard ? opg_ordery(stride) : 0;
   OPG_LANES(l)
   for (int p = l; p < N0 * stride; p += 32) {
      const int i = p / N0, j = p - i * N0;
      tmp[j * stride + i] = x[(hadamard ? ordery[i] : i) * N0 + j];
   }
   OPG_LANES_END
   OPG_LANES(l)
   for (int p = l; p < N0 * stride; p += 32) x[p] = tmp[p];
   OPG_LANES_END
}

OPG_FN int opg_prog_overflow(const opg_ctx *c, int i) {
   if (c->frames[i].len < 2) return 0;
   return (OPG_META_FLAGS(c->meta[i]) & OPG_F_PROG_OVERFLOW) != 0;
}

OPG_FN void opg_stage_bands_prog(const opg_ctx *c, int i, opg_bws *w, float *norm) {
   const int16_t *eBands = OPG_EBANDS;
   const opg_frame f = c->frames[i];
   if (f.len < 2) return;
   if (OPG_META_FLAGS(c->meta[i]) & OPG_F_PROG_OVERFLOW) return;   /* parsed again instead (opg_stage_bands) */
   const opg_song_dev *s = &c->songs[f.song];
   opg_prog_at at[2];
   const int split = opg_prog_layout(c, &f, s, at);
   const opg_rec4 h = at[0].lo[0];
   const int pflags = (int)((h.c >> 8) & 255);
   const int end = (int)(h.b & 255), C = (int)((h.b >> 8) & 255), LM = (int)((h.b >> 16) & 255), B = (int)(h.b >> 24);
   const int spread = (int)(h.c & 255);
   const int n_pulse0 = (int)(h.a & 0xFFFF), n_pulse1 = (int)(h.d & 0xFFFF);
   const int M = 1 << LM, NF = 120 << LM, ncoef = M * eBands[end], half2 = M * eBands[OPG_NBANDS - 1];
   const int silence = (pflags & OPG_PROG_SILENCE) != 0;
   const uint32_t seed0 = ((uint32_t)i == s->first_frame) ? 0 : c->rng[i - 1];
   const float *en = c->ener + (size_t)i * OPG_ENER_FLOATS;
   float *const S = norm + OPG_FOLD_FLOATS, *const T = S + 176;   /* a band's folding source; scratch */

   if (f.pos == 0) {
      OPG_LANES(l)
      for (int ch = 0; ch < s->channels; ch++)
         for (int j = l; j < 60; j += 32) c->pcm[s->lane[ch] + j] = 0;
      OPG_LANES_END
   }
   if (!silence) {
      /* the bands' gains */
      OPG_LANES(l)
      if (l < end)
         for (int ch = 0; ch < C; ch++) {
            float lg = en[ch * OPG_NBANDS + l] + OPG_EMEANS[l];
            w->g[ch][l] = opg_exp2(32.f < lg ? 32.f : lg);
         }
      OPG_LANES_END
   }
   const int ngroups = split && !silence ? 2 : 1;
   for (int grp = 0; grp < ngroups; grp++) {
      const int b_lo = grp ? OPG_GROUP_BAND : 0, b_hi = grp == ngroups - 1 ? end : OPG_GROUP_BAND;
      const int base = M * eBands[b_lo], top = grp == ngroups - 1 ? NF : M * eBands[b_hi];
      const opg_prog_at A = grp ? at[1] : at[0];      /* by value: no indexing at run time, so it stays in registers */
      const int n_pulse = grp ? n_pulse1 : n_pulse0;
      const int first = opg_prog_first_leaf(split, end, grp);
      int oc = A.cap - 1;                        /* the group's next leaf without pulses */
      if (!silence) {
         /* the group's leaves with pulses: the PVQ codeword, scaled and rotated (opg_partition_leaf) */
         OPG_LANES(l)
         for (int k = l; k < n_pulse; k += 32) {
            const opg_rec4 r = *opg_prog_rec(&A, first + k);
            const int off = (int)(r.a & 255), N = (int)((r.a >> 8) & 255), Bl = (int)((r.a >> 16) & 255);
            const int ch = (int)((r.a >> 26) & 1), band = (int)(r.a >> 27), K = (int)r.b;
            float *x = (ch ? w->Y : w->X) + M * eBands[band] - base + off;
            float Ryy = opg_cwrsi(N, K, r.c, x, 1);
            float g = (1.f / sqrtf(Ryy)) * opg_u2f(r.d);
            for (int j = 0; j < N; j++) x[j] = x[j] * g;
            opg_exp_rotation(x, 1, N, Bl, K, spread, c->rot);
         }
         OPG_LANES_END

         /* the group's bands in order */
         for (int band = b_lo; band < b_hi; band++) {
            const opg_rec4 br = grp ? A.lo[band - OPG_GROUP_BAND] : A.lo[1 + band];
            const uint32_t bf = br.b;
            const int N = M * (eBands[band + 1] - eBands[band]), b0 = M * eBands[band], last = band == end - 1;
            const int elb = (int)(br.a & 0xFFFF) - 1, dual = (bf & OPG_BAND_DUAL) != 0;
            float *x = w->X + b0 - base, *y = w->Y + b0 - base;
            if (bf & OPG_BAND_DUAL_AVG) {
               OPG_LANES(l)
               for (int j = l; j < b0; j += 32) norm[j] = .5f * (norm[j] + norm[half2 + j]);
               OPG_LANES_END
            }
            if (N == 1) {
               /* opg_quant_band_n1 */
               OPG_LANES(l)
               if (l == 0) {
                  x[0] = (bf & OPG_BAND_N1SX) ? -1.f : 1.f;
                  if (C == 2) y[0] = (bf & OPG_BAND_N1SY) ? -1.f : 1.f;
                  if (!last) {
                     norm[b0] = x[0];
                     if (dual) norm[half2 + b0] = y[0];
                  }
               }
               OPG_LANES_END
            } else {
               /* quant_band's block structure, the same for each of the band's calls */
               const int tf = OPG_BAND_TF(bf), longBlocks = B == 1, recombine = tf > 0 ? tf : 0;
               const int Bc = B >> recombine, NBc = (N / B) << recombine;
               int B0 = Bc, NB0 = NBc, td = 0;
               for (int t = tf; (NB0 & 1) == 0 && t < 0; t++) {
                  B0 <<= 1;
                  NB0 >>= 1;
                  td++;
               }
               const int ncalls = dual || (C == 2 && N > 2) ? 2 : 1;
               for (int call = 0; call < ncalls; call++) {
                  int ch, lb, lbo;
                  if (dual) {
                     ch = call;
                     lb = elb >= 0 ? call * half2 + elb : -1;
                     lbo = !last ? call * half2 + b0 : -1;
                  } else if (C == 1 || N == 2) {
                     ch = C == 2 && (bf & OPG_BAND_N2C) ? 1 : 0;
                     lb = elb;
                     lbo = !last ? b0 : -1;
                  } else {
                     const int side = (call == 0) == ((bf & OPG_BAND_SIDE_FIRST) != 0);
                     ch = side;
                     lb = side ? -1 : elb;
                     lbo = side || last ? -1 : b0;
                  }
                  float *xc = ch ? y : x;
                  const int nother = (int)((br.a >> (call ? 24 : 16)) & 255);
                  const float *src = 0;
                  for (int k = 0; k < nother; k++, oc--) {
                     const opg_rec4 r = *opg_prog_rec(&A, oc);
                     const int off = (int)(r.a & 255), Nl = (int)((r.a >> 8) & 255), kind = (int)((r.a >> 24) & 3);
                     const uint32_t D = r.b;
                     float *xl = xc + off;
                     if (kind == OPG_LEAF_FOLD && !src && !recombine && !td && B0 == 1) {
                        src = norm + lb;    /* the folding source is the lower band itself */
                     } else if (kind == OPG_LEAF_FOLD && !src) {
                        /* the folding source, as opg_lowband_prepare gives it */
                        OPG_LANES(l)
                        for (int j = l; j < N; j += 32) S[j] = norm[lb + j];
                        OPG_LANES_END
                        for (int q = 0; q < recombine; q++) {
                           OPG_LANES(l)
                           opg_lane_haar1(S, N >> q, 1 << q, l);
                           OPG_LANES_END
                        }
                        {
                           int Bq = Bc, NBq = NBc;
                           for (int q = 0; q < td; q++) {
                              OPG_LANES(l)
                              opg_lane_haar1(S, NBq, Bq, l);
                              OPG_LANES_END
                              Bq <<= 1;
                              NBq >>= 1;
                           }
                        }
                        if (B0 > 1) {
                           opg_warp_deinterleave(S, T, NB0 >> recombine, B0 << recombine, longBlocks);
                           src = T;
                        } else {
                           src = S;
                        }
                     }
                     if (kind == OPG_LEAF_ZERO) {
                        OPG_LANES(l)
                        for (int j = l; j < Nl; j += 32) xl[j] = 0;
                        OPG_LANES_END
                     } else {
                        OPG_LANES(l)
                        for (int j = l; j < Nl; j += 32) {
                           const uint32_t sd = opg_lcg_at(c->lcg, seed0, D + (uint32_t)j + 1);
                           if (kind == OPG_LEAF_NOISE) {
                              xl[j] = (float)((int32_t)sd >> 20);
                           } else {
                              float tmp = 1.0f / 256;
                              tmp = sd & 0x8000 ? tmp : -tmp;
                              xl[j] = src[off + j] + tmp;
                           }
                        }
                        OPG_LANES_END
                        opg_warp_renormalise(w, xl, Nl, opg_u2f(r.d));
                     }
                  }
                  /* the end of quant_band */
                  if (B0 > 1) opg_warp_interleave(xc, T, NB0 >> recombine, B0 << recombine, longBlocks);
                  {
                     int Bq = B0, NBq = NB0;
                     for (int q = 0; q < td; q++) {
                        Bq >>= 1;
                        NBq <<= 1;
                        OPG_LANES(l)
                        opg_lane_haar1(xc, NBq, Bq, l);
                        OPG_LANES_END
                     }
                  }
                  for (int q = 0; q < recombine; q++) {
                     OPG_LANES(l)
                     opg_lane_haar1(xc, N >> q, 1 << q, l);
                     OPG_LANES_END
                  }
                  if (lbo >= 0) {
                     const float n = sqrtf((float)N);
                     OPG_LANES(l)
                     for (int j = l; j < N; j += 32) norm[lbo + j] = n * xc[j];
                     OPG_LANES_END
                  }
               }
               if (C == 2 && !dual) {
                  /* the end of quant_band_stereo */
                  const float mid = (1.f / 32768) * (int)(br.c & 0xFFFF), side = (1.f / 32768) * (int)(br.c >> 16);
                  if (N == 2) {
                     OPG_LANES(l)
                     if (l == 0) {
                        const int sign = 1 - 2 * ((bf & OPG_BAND_N2SIGN) != 0);
                        float *x2 = (bf & OPG_BAND_N2C) ? y : x, *y2 = (bf & OPG_BAND_N2C) ? x : y;
                        float tmp;
                        y2[0] = -sign * x2[1];
                        y2[1] = sign * x2[0];
                        x[0] = mid * x[0];
                        x[1] = mid * x[1];
                        y[0] = side * y[0];
                        y[1] = side * y[1];
                        tmp = x[0];
                        x[0] = tmp - y[0];
                        y[0] = tmp + y[0];
                        tmp = x[1];
                        x[1] = tmp - y[1];
                        y[1] = tmp + y[1];
                     }
                     OPG_LANES_END
                  } else {
                     /* opg_stereo_merge */
                     OPG_LANES(l)
                     if (l < 8) w->part[l] = opg_part_sum(y, l < 4 ? x : y, N, l & 3);
                     OPG_LANES_END
                     float xp = opg_part_finish(w->part, y, x, N), sd = opg_part_finish(w->part + 4, y, y, N), El, Er;
                     xp = mid * xp;
                     El = mid * mid + sd - 2 * xp;
                     Er = mid * mid + sd + 2 * xp;
                     if (Er < 6e-4f || El < 6e-4f) {
                        OPG_LANES(l)
                        for (int j = l; j < N; j += 32) y[j] = x[j];
                        OPG_LANES_END
                     } else {
                        const float lgain = 1.f / sqrtf(El), rgain = 1.f / sqrtf(Er);
                        OPG_LANES(l)
                        for (int j = l; j < N; j += 32) {
                           float lv = mid * x[j];
                           float r = y[j];
                           x[j] = lgain * (lv - r);
                           y[j] = rgain * (lv + r);
                        }
                        OPG_LANES_END
                     }
                  }
                  if (bf & OPG_BAND_INV) {
                     OPG_LANES(l)
                     for (int j = l; j < N; j += 32) y[j] = -y[j];
                     OPG_LANES_END
                  }
               }
            }
            if (pflags & OPG_PROG_AC) {
               /* opg_anti_collapse for this band */
               const int N0 = eBands[band + 1] - eBands[band], depth = (int)(br.d & 0xFFFF);
               const float thresh = .5f * opg_exp2(-.125f * depth), sqrt_1 = 1.f / sqrtf((float)(N0 << LM));
               const float *E = en, *P1 = en + 2 * OPG_NBANDS, *P2 = en + 4 * OPG_NBANDS;
               uint32_t D = br.d >> 16;
               for (int ch = 0; ch < C; ch++) {
                  float prev1 = P1[ch * OPG_NBANDS + band], prev2 = P2[ch * OPG_NBANDS + band], Ediff, r;
                  if (C == 1) {
                     prev1 = prev1 > P1[OPG_NBANDS + band] ? prev1 : P1[OPG_NBANDS + band];
                     prev2 = prev2 > P2[OPG_NBANDS + band] ? prev2 : P2[OPG_NBANDS + band];
                  }
                  Ediff = E[ch * OPG_NBANDS + band] - (prev1 < prev2 ? prev1 : prev2);
                  Ediff = 0 > Ediff ? 0 : Ediff;
                  r = 2.f * opg_exp2(-Ediff);
                  if (LM == 3) r *= 1.41421356f;
                  r = thresh < r ? thresh : r;
                  r = r * sqrt_1;
                  const uint32_t col = ~((bf >> (16 + 8 * ch)) & 255) & ((1u << M) - 1);
                  if (col) {
                     float *xb = ch ? y : x;
                     const int nc = opg_popc(col);
                     OPG_LANES(l)
                     for (int p = l; p < nc * N0; p += 32) {
                        const int q = p / N0, j = p - q * N0;
                        int k = 0;
                        for (int seen = 0;; k++)
                           if (((col >> k) & 1) && seen++ == q) break;
                        const uint32_t sd = opg_lcg_at(c->lcg, seed0, D + (uint32_t)p + 1);
                        xb[(j << LM) + k] = sd & 0x8000 ? r : -r;
                     }
                     OPG_LANES_END
                     opg_warp_renormalise(w, xb, N0 << LM, 1.f);
                     D += (uint32_t)(nc * N0);
                  }
               }
            }
         }
      }
      /* the group's coefficients, scaled by the band gains (denormalise_bands), into the lanes; the last group also
         clears the rest of the frame */
      OPG_LANES(l)
      for (int ch = 0; ch < s->channels; ch++) {
         float *o = c->pcm + s->lane[ch] + f.pos + 60;
         const float *src = C == 2 && ch == 1 ? w->Y : w->X;
         const float *g = w->g[C == 2 ? ch : 0];
         int band = b_lo;
         for (int j = base + l; j < top; j += 32) {
            float v = 0.f;
            if (!silence && j < ncoef) {
               while (j >= M * eBands[band + 1]) band++;
               v = src[j - base] * g[band];
            }
            o[j] = v;
         }
      }
      OPG_LANES_END
   }
}

/* 4: the inverse MDCT of one channel of frame i, in place in its lane (celt_synthesis's clt_mdct_backward calls, before the
   window mix). */
OPG_FN void opg_stage_imdct(const opg_ctx *c, int i, int ch) {
   opg_frame f = c->frames[i];
   const opg_song_dev *s;
   float buf[OPG_MAXN];
   float *x;
   int N, j, b, B, NB, shift, transient;
   if (f.len < 2) return;
   s = &c->songs[f.song];
   if (ch >= s->channels) return;
   x = c->pcm + s->lane[ch] + f.pos + 60;
   N = 120 << f.LM;
   transient = (OPG_META_FLAGS(c->meta[i]) & OPG_F_TRANSIENT) != 0;
   if (transient) {
      B = 1 << f.LM;
      NB = 120;
      shift = 3;
   } else {
      B = 1;
      NB = N;
      shift = 3 - f.LM;
   }
   for (b = 0; b < B; b++) opg_imdct(x + b, B, buf + NB * b, shift);
   for (j = 0; j < N; j++) x[j] = buf[j];
   if ((uint32_t)i == s->first_frame)            /* the song's first window mix reads 60 samples no IMDCT writes: libopus's */
      for (j = 0; j < 60; j++) x[j - 60] = 0.f;  /* zeroed history */
}

/* 5: the window mix at the head of every block of frame i (the TDAC mirror at the end of clt_mdct_backward). */
OPG_FN void opg_stage_tdac(const opg_ctx *c, int i, int ch) {
   const float *window = OPG_WINDOW120;
   opg_frame f = c->frames[i];
   const opg_song_dev *s;
   float *x;
   int b, k, B, NB;
   if (f.len < 2) return;
   s = &c->songs[f.song];
   if (ch >= s->channels) return;
   x = c->pcm + s->lane[ch] + f.pos;
   if (OPG_META_FLAGS(c->meta[i]) & OPG_F_TRANSIENT) {
      B = 1 << f.LM;
      NB = 120;
   } else {
      B = 1;
      NB = 120 << f.LM;
   }
   for (b = 0; b < B; b++) {
      float *o = x + NB * b;
      for (k = 0; k < OPG_OVERLAP / 2; k++) {
         float x1 = o[OPG_OVERLAP - 1 - k];
         float x2 = o[k];
         o[k] = x2 * window[OPG_OVERLAP - 1 - k] - x1 * window[k];
         o[OPG_OVERLAP - 1 - k] = x2 * window[k] + x1 * window[OPG_OVERLAP - 1 - k];
      }
   }
}

/* The post-filter parameters libopus holds while it decodes frame i: `cur` is what the previous frame carried, `old` is one
   frame older when the previous frame was a 2.5 ms frame. A gain index of -1 means no filter. */
struct opg_pf {
   int T, tapset, qg;
};

OPG_FN opg_pf opg_pf_of(const opg_ctx *c, const opg_song_dev *s, long i) {
   opg_pf p;
   uint32_t m;
   p.T = 0;
   p.tapset = 0;
   p.qg = -1;
   if (i < (long)s->first_frame) return p;
   m = c->meta[i];
   if (OPG_META_FLAGS(m) & OPG_F_PF) {
      p.T = OPG_META_PITCH(m);
      p.tapset = OPG_META_TAPSET(m);
      p.qg = OPG_META_QG(m);
   }
   return p;
}

OPG_FN float opg_pf_gain(opg_pf p) { return p.qg < 0 ? 0.f : .09375f * (p.qg + 1); }

OPG_FN void opg_pf_state(const opg_ctx *c, const opg_song_dev *s, long i, opg_pf *old, opg_pf *cur) {
   *cur = opg_pf_of(c, s, i - 1);
   if (i - 1 >= (long)s->first_frame && c->frames[i - 1].LM == 0)
      *old = opg_pf_of(c, s, i - 2);
   else
      *old = *cur;
}

OPG_FN int opg_pf_active(const opg_ctx *c, const opg_song_dev *s, long i) {
   opg_pf old, cur, nw;
   opg_pf_state(c, s, i, &old, &cur);
   nw = opg_pf_of(c, s, i);
   return old.qg >= 0 || cur.qg >= 0 || (c->frames[i].LM != 0 && nw.qg >= 0);
}

/* 6: the pitch post-filter. The filter is recursive on its own output, so the frames it touches have to be filtered in
   order wherever one reads what another wrote. Whether that happens is decided to the sample:
     a frame writes up to opg_comb_write_end() (its whole length, or only the 240-sample fade-out when it carries no filter);
     a frame reads from opg_comb_read_start() (1,024 samples before its start, or, when it only fades a filter in, the new
     period + 2 samples before sample 120).
   A frame starts a run when the nearest earlier filtered frame stopped writing at or before the lowest sample that this
   frame, or any later frame of its run, reads. Runs are independent; the thread at a run's first frame filters the whole
   run. For 20 ms frames any untouched frame separates two runs. */
OPG_FN uint32_t opg_comb_write_end(const opg_ctx *c, const opg_song_dev *s, long k) {
   opg_frame f = c->frames[k];
   opg_pf nw = opg_pf_of(c, s, k);
   uint32_t N = 120u << f.LM;
   if (f.LM != 0 && nw.qg >= 0) return f.pos + N;
   return f.pos + (N < 240 ? N : 240);
}

OPG_FN long opg_comb_read_start(const opg_ctx *c, const opg_song_dev *s, long k) {
   opg_frame f = c->frames[k];
   opg_pf old, cur, nw;
   opg_pf_state(c, s, k, &old, &cur);
   if (old.qg >= 0 || cur.qg >= 0) return (long)f.pos - 1024;
   nw = opg_pf_of(c, s, k);
   return (long)f.pos + 120 - OPG_IMAX(nw.T, 15) - 2;
}

/* Frame i must be one the post-filter touches. The test covers the whole run that would start at i: its later frames read
   up to 1,024 samples back from their own start, so nothing in the run reads below the smaller of frame i's own first
   read and 1,024 samples before the end of frame i. */
OPG_FN int opg_comb_starts_run(const opg_ctx *c, const opg_song_dev *s, long i) {
   opg_frame f = c->frames[i];
   long rs = opg_comb_read_start(c, s, i), k;
   long next = (long)f.pos + (long)(120u << f.LM) - 1024;
   if (next < rs) rs = next;
   for (k = i - 1; k >= (long)s->first_frame; k--) {
      opg_frame fk = c->frames[k];
      if ((long)(fk.pos + (120u << fk.LM)) <= rs) break;
      if (opg_pf_active(c, s, k)) return (long)opg_comb_write_end(c, s, k) <= rs;
   }
   return 1;
}

OPG_FN int opg_comb_run_start(const opg_ctx *c, int i, int ch) {
   opg_frame f = c->frames[i];
   const opg_song_dev *s;
   if (f.len < 2) return 0;
   s = &c->songs[f.song];
   if (ch >= s->channels) return 0;
   if (!opg_pf_active(c, s, i)) return 0;
   return opg_comb_starts_run(c, s, i);
}

/* Walking a run from its first frame: 1 = filter frame k, 0 = skip it (untouched), -1 = the run is over.
   wend is the write end of the last frame filtered. */
OPG_FN int opg_comb_run_step(const opg_ctx *c, const opg_song_dev *s, long first, long k, uint32_t wend) {
   opg_frame fk = c->frames[k];
   if (!opg_pf_active(c, s, k)) return ((long)fk.pos + (long)(120u << fk.LM) - 1024 >= (long)wend) ? -1 : 0;
   if (k != first && opg_comb_starts_run(c, s, k)) return -1;
   return 1;
}

OPG_FN void opg_stage_comb(const opg_ctx *c, int i, int ch) {
   const opg_song_dev *s;
   long k, last;
   uint32_t wend = 0;
   if (!opg_comb_run_start(c, i, ch)) return;
   s = &c->songs[c->frames[i].song];
   last = (long)s->first_frame + s->n_frames;
   for (k = i; k < last; k++) {
      opg_pf old, cur, nw;
      opg_frame fk = c->frames[k];
      float *x = c->pcm + s->lane[ch] + fk.pos;
      int N = 120 << fk.LM;
      int step = opg_comb_run_step(c, s, i, k, wend);
      if (step < 0) break;
      if (step == 0) continue;
      opg_pf_state(c, s, k, &old, &cur);
      nw = opg_pf_of(c, s, k);
      opg_comb_filter(x, old.T, cur.T, 120, opg_pf_gain(old), opg_pf_gain(cur), old.tapset, cur.tapset, -(int)fk.pos);
      if (fk.LM != 0)
         opg_comb_filter(x + 120, cur.T, nw.T, N - 120, opg_pf_gain(cur), opg_pf_gain(nw), cur.tapset, nw.tapset,
                         -(int)fk.pos - 120);
      wend = opg_comb_write_end(c, s, k);
   }
}

#define OPG_PREEMPH 0.85000610f

/* 7: the de-emphasis memory after frame i, from a filter started at zero OPG_DEEMPH_WARM samples before the frame's end,
   reaching back into earlier frames of the song when the frame is shorter (or from the song's start). The filter forgets
   its start by 0.85 per sample, 0.85^256 = 1e-18, so this equals the memory of a filter that ran from the start of the
   song, except in digital silence (see the README). Stage 6 is complete everywhere before this runs, and stage 8 has not
   started, so every sample read here is final post-filter output. */
#define OPG_DEEMPH_WARM 256

OPG_FN void opg_stage_deemph_state(const opg_ctx *c, int i, int ch) {
   opg_frame f = c->frames[i];
   const opg_song_dev *s;
   const float *x;
   float m = 0;
   int j, N;
   if (f.len < 2) return;
   s = &c->songs[f.song];
   if (ch >= s->channels) return;
   x = c->pcm + s->lane[ch] + f.pos;
   N = 120 << f.LM;
   for (j = OPG_IMAX(N - OPG_DEEMPH_WARM, -(int)f.pos); j < N; j++) {
      float tmp = x[j] + 1e-30f + m;
      m = OPG_PREEMPH * tmp;
   }
   c->dstate[2 * (size_t)i + ch] = m;
}

/* 8: de-emphasis, the scale to +-1 and the header gain, in place (celt_decoder.c deemphasis, opus_decoder.c decode_gain). */
OPG_FN void opg_stage_deemph(const opg_ctx *c, int i, int ch) {
   opg_frame f = c->frames[i];
   const opg_song_dev *s;
   float *x;
   float m, gain = 1.f;
   int j, N;
   if (f.len < 2) return;
   s = &c->songs[f.song];
   if (ch >= s->channels) return;
   x = c->pcm + s->lane[ch] + f.pos;
   N = 120 << f.LM;
   m = ((uint32_t)i == s->first_frame) ? 0.f : c->dstate[2 * (size_t)(i - 1) + ch];
   if (s->gain_q8) gain = opg_exp2(6.48814081e-4f * s->gain_q8);
   for (j = 0; j < N; j++) {
      float tmp = x[j] + 1e-30f + m;
      m = OPG_PREEMPH * tmp;
      x[j] = (1 / 32768.f) * tmp;
      if (s->gain_q8) x[j] = x[j] * gain;
   }
}

/* The sequential form of 7 + 8 for one (song, channel): libopus's own order of operations, kept as the check for the
   frame-parallel form. */
OPG_FN void opg_stage_deemph_serial(const opg_ctx *c, int song, int ch) {
   const opg_song_dev *s = &c->songs[song];
   float *x;
   float m = 0, gain = 1.f;
   uint32_t j;
   if (ch >= s->channels) return;
   x = c->pcm + s->lane[ch];
   if (s->gain_q8) gain = opg_exp2(6.48814081e-4f * s->gain_q8);
   for (j = 0; j < s->n_samples; j++) {
      float tmp = x[j] + 1e-30f + m;
      m = OPG_PREEMPH * tmp;
      x[j] = (1 / 32768.f) * tmp;
      if (s->gain_q8) x[j] = x[j] * gain;
   }
}

#endif
