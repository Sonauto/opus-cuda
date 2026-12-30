/* opus-cuda: Ogg Opus demux

   Host side: tar and Ogg Opus demux into a flat frame table (C++17, host only). The Opus packet framing follows RFC 6716
   section 3 and libopus's opus_packet_parse_impl.

   This file is a derivative work of libopus 1.6.1 (https://opus-codec.org/; opus-1.6.1.tar.gz, sha256
   6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1). The libopus files it derives from carry these
   notices, and the derived portions are distributed under the same terms:

   src/opus.c
      Copyright (c) 2011 Xiph.Org Foundation, Skype Limited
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
#ifndef OPG_HOST_H
#define OPG_HOST_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "opg_celt.h"

/* Why a song cannot take the GPU path. Every such song is counted, never dropped silently. */
enum {
   OPG_U_NOT_OGG_OPUS = 1,
   OPG_U_CHANNELS = 2,         /* more than 2 channels or a channel mapping family other than 0 */
   OPG_U_NOT_CELT = 4,         /* a SILK or hybrid packet */
   OPG_U_DTX = 8,              /* a frame of 0 or 1 bytes (libopus conceals instead of decoding) */
   OPG_U_BAD_PACKET = 16,      /* invalid Opus packet framing */
   OPG_U_OGG = 32,             /* broken or multiplexed Ogg stream */
   OPG_U_EMPTY = 64,
   OPG_U_STEREO_IN_MONO = 128, /* a stereo frame in a stream whose header says one channel */
};

struct OpgSong {
   std::string name;
   uint64_t file_off = 0, file_size = 0;    /* the Ogg file inside the input buffer */
   int channels = 0, pre_skip = 0, gain_q8 = 0, mapping_family = 0;
   uint32_t input_rate = 0;
   std::string vendor;
   int64_t last_granule = 0;
   int64_t end_trim = 0;                    /* samples cut from the end, as FFmpeg's Ogg demuxer computes them */
   uint32_t first_packet = 0, n_packets = 0;
   uint32_t first_frame = 0, n_frames = 0;
   int64_t decoded_samples = 0;             /* all frames, before pre-skip and end trim */
   int64_t out_samples = 0;                 /* what a player outputs: decoded - pre-skip - end trim */
   int unsupported = 0;
};

struct OpgPacket {
   uint32_t off, len;      /* in the packet byte buffer (whole packet, TOC included) */
   uint32_t song;
   uint32_t first_frame;   /* index of its first frame in the frame table */
   uint8_t n_frames, toc;
};

/* An allocator whose value-less construct() leaves the element uninitialised, so that resizing a large array of plain
   data does not write it all (and, for a fresh allocation, fault every page in on one thread) before it is filled. */
template <class T> struct opg_uninit_alloc : std::allocator<T> {
   template <class U> struct rebind {
      using other = opg_uninit_alloc<U>;
   };
   opg_uninit_alloc() = default;
   template <class U> opg_uninit_alloc(const opg_uninit_alloc<U> &) {}
   template <class U> void construct(U *p) noexcept { ::new ((void *)p) U; }
   template <class U, class... A> void construct(U *p, A &&...a) { ::new ((void *)p) U(std::forward<A>(a)...); }
};

struct OpgBatch {
   std::vector<OpgSong> songs;
   std::vector<OpgPacket, opg_uninit_alloc<OpgPacket>> packets;
   std::vector<opg_frame, opg_uninit_alloc<opg_frame>> frames;
   std::vector<uint8_t, opg_uninit_alloc<uint8_t>> bytes;     /* every audio packet of every song, back to back */
   uint64_t toc_hist[256] = {0};       /* over all audio packets, supported or not */
   uint64_t frames_per_packet_hist[49] = {0};
};

static inline uint32_t opg_rl32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static inline uint64_t opg_rl64(const uint8_t *p) { return opg_rl32(p) | (uint64_t)opg_rl32(p + 4) << 32; }

static inline int opg_parse_size(const uint8_t *data, int32_t len, int *size) {
   if (len < 1) {
      *size = -1;
      return -1;
   } else if (data[0] < 252) {
      *size = data[0];
      return 1;
   } else if (len < 2) {
      *size = -1;
      return -1;
   } else {
      *size = 4 * data[1] + data[0];
      return 2;
   }
}

/* opus_packet_parse_impl without self-delimiting: frame sizes and the offset of the first frame. Returns the frame count,
   or -1 for an invalid packet. */
static inline int opg_packet_parse(const uint8_t *data, int32_t len, int size[48], int *payload_offset) {
   int i, bytes, count, cbr = 0, framesize;
   uint8_t ch, toc;
   int32_t last_size, pad = 0;
   const uint8_t *data0 = data;
   if (len <= 0) return -1;
   if (data[0] & 0x80)
      framesize = (48000 << ((data[0] >> 3) & 0x3)) / 400;
   else if ((data[0] & 0x60) == 0x60)
      framesize = (data[0] & 0x08) ? 960 : 480;
   else {
      framesize = ((data[0] >> 3) & 0x3);
      framesize = framesize == 3 ? 2880 : (48000 << framesize) / 100;
   }
   toc = *data++;
   len--;
   last_size = len;
   switch (toc & 0x3) {
   case 0:
      count = 1;
      break;
   case 1:
      count = 2;
      cbr = 1;
      if (len & 0x1) return -1;
      last_size = len / 2;
      size[0] = last_size;
      break;
   case 2:
      count = 2;
      bytes = opg_parse_size(data, len, size);
      len -= bytes;
      if (size[0] < 0 || size[0] > len) return -1;
      data += bytes;
      last_size = len - size[0];
      break;
   default:
      if (len < 1) return -1;
      ch = *data++;
      count = ch & 0x3F;
      if (count <= 0 || framesize * (int32_t)count > 5760) return -1;
      len--;
      if (ch & 0x40) {
         int p;
         do {
            int tmp;
            if (len <= 0) return -1;
            p = *data++;
            len--;
            tmp = p == 255 ? 254 : p;
            len -= tmp;
            pad += tmp;
         } while (p == 255);
      }
      if (len < 0) return -1;
      cbr = !(ch & 0x80);
      if (!cbr) {
         last_size = len;
         for (i = 0; i < count - 1; i++) {
            bytes = opg_parse_size(data, len, size + i);
            len -= bytes;
            if (size[i] < 0 || size[i] > len) return -1;
            data += bytes;
            last_size -= bytes + size[i];
         }
         if (last_size < 0) return -1;
      } else {
         last_size = len / count;
         if (last_size * count != len) return -1;
         for (i = 0; i < count - 1; i++) size[i] = last_size;
      }
      break;
   }
   (void)cbr;
   (void)pad;
   if (last_size > 1275) return -1;
   size[count - 1] = last_size;
   *payload_offset = (int)(data - data0);
   return count;
}

/* Demux one Ogg Opus file into the batch. Always appends a song; song.unsupported says whether it can take the GPU path
   (its packets are kept either way, so the reference decoder can still decode it). */
static inline void opg_add_song(OpgBatch &b, const uint8_t *file, uint64_t size, const std::string &name, uint64_t file_off) {
   OpgSong s;
   s.name = name;
   s.file_off = file_off;
   s.file_size = size;
   s.first_packet = (uint32_t)b.packets.size();
   s.first_frame = (uint32_t)b.frames.size();
   uint32_t song_index = (uint32_t)b.songs.size();

   std::vector<uint8_t> cur;          /* the packet being assembled */
   uint64_t p = 0;
   int packet_no = 0, have_serial = 0;
   uint32_t serial = 0;
   int64_t pos = 0;
   int64_t prev_granule = 0, eos_samples = 0;      /* for the end trim: see below */
   bool page_error = false;
   while (p + 27 <= size) {
      const uint8_t *h = file + p;
      if (memcmp(h, "OggS", 4) != 0 || h[4] != 0) {
         page_error = true;
         break;
      }
      int nseg = h[26];
      if (p + 27 + nseg > size) {
         page_error = true;
         break;
      }
      uint32_t pg_serial = opg_rl32(h + 14);
      uint64_t body = 0;
      for (int i = 0; i < nseg; i++) body += h[27 + i];
      if (p + 27 + nseg + body > size) {
         page_error = true;
         break;
      }
      if (!have_serial) {
         serial = pg_serial;
         have_serial = 1;
      } else if (pg_serial != serial) {
         s.unsupported |= OPG_U_OGG;
         p += 27 + nseg + body;
         continue;
      }
      int64_t granule = (int64_t)opg_rl64(h + 6);
      const bool eos = (h[5] & 4) != 0;
      if (!(h[5] & 1) && !cur.empty()) {
         s.unsupported |= OPG_U_OGG;      /* a packet was cut short */
         cur.clear();
      }
      const uint8_t *d = h + 27 + nseg;
      for (int i = 0; i < nseg; i++) {
         int lace = h[27 + i];
         cur.insert(cur.end(), d, d + lace);
         d += lace;
         if (lace < 255) {
            /* one packet is complete */
            if (packet_no == 0) {
               if (cur.size() < 19 || memcmp(cur.data(), "OpusHead", 8) != 0) {
                  s.unsupported |= OPG_U_NOT_OGG_OPUS;
               } else {
                  s.channels = cur[9];
                  s.pre_skip = cur[10] | cur[11] << 8;
                  s.input_rate = opg_rl32(cur.data() + 12);
                  s.gain_q8 = (int16_t)(cur[16] | cur[17] << 8);
                  s.mapping_family = cur[18];
                  if (s.channels < 1 || s.channels > 2 || s.mapping_family != 0) s.unsupported |= OPG_U_CHANNELS;
               }
            } else if (packet_no == 1) {
               if (cur.size() >= 12 && memcmp(cur.data(), "OpusTags", 8) == 0) {
                  uint32_t vl = opg_rl32(cur.data() + 8);
                  if (12 + (uint64_t)vl <= cur.size()) s.vendor.assign((const char *)cur.data() + 12, vl);
               }
            } else if (!(s.unsupported & OPG_U_NOT_OGG_OPUS)) {
               OpgPacket pk;
               pk.off = (uint32_t)b.bytes.size();
               pk.len = (uint32_t)cur.size();
               pk.song = song_index;
               pk.first_frame = (uint32_t)b.frames.size();
               pk.n_frames = 0;
               pk.toc = cur.empty() ? (uint8_t)0 : cur[0];
               if (b.bytes.size() + cur.size() > 0xFFFFFFFFull)
                  throw std::length_error("a batch holds at most 4 GB of Opus packets; use smaller batches");
               b.bytes.insert(b.bytes.end(), cur.begin(), cur.end());
               const int64_t pos_before = pos;
               if (cur.empty()) {
                  s.unsupported |= OPG_U_BAD_PACKET;
               } else {
                  int sz[48], payload = 0;
                  uint8_t toc = cur[0];
                  b.toc_hist[toc]++;
                  int count = opg_packet_parse(cur.data(), (int32_t)cur.size(), sz, &payload);
                  if (count < 0) {
                     s.unsupported |= OPG_U_BAD_PACKET;
                  } else {
                     b.frames_per_packet_hist[count]++;
                     if (!(toc & 0x80)) {
                        s.unsupported |= OPG_U_NOT_CELT;
                        int fs = ((toc & 0x60) == 0x60) ? ((toc & 0x08) ? 960 : 480)
                                 : (((toc >> 3) & 3) == 3 ? 2880 : (48000 << ((toc >> 3) & 3)) / 100);
                        pos += (int64_t)fs * count;
                     } else {
                        int LM = (toc >> 3) & 3;
                        int bw = (toc >> 5) & 3;      /* CELT configs 16..31: NB, WB, SWB, FB */
                        int stereo = (toc >> 2) & 1;
                        uint32_t o = pk.off + payload;
                        for (int k = 0; k < count; k++) {
                           opg_frame f;
                           f.off = o;
                           f.len = (uint16_t)sz[k];
                           f.LM = (uint8_t)LM;
                           f.cfg = (uint8_t)(stereo | bw << 1);
                           f.song = song_index;
                           f.pos = (uint32_t)pos;
                           if (sz[k] <= 1) s.unsupported |= OPG_U_DTX;
                           if (stereo && s.channels == 1) s.unsupported |= OPG_U_STEREO_IN_MONO;
                           b.frames.push_back(f);
                           o += sz[k];
                           pos += 120 << LM;
                        }
                        pk.n_frames = (uint8_t)count;
                     }
                  }
               }
               b.packets.push_back(pk);
               /* End trim, the way FFmpeg's Ogg Opus demuxer does it (and so what a decode through FFmpeg outputs): on
                  the page flagged end-of-stream, a packet that runs past the page's granule position, counted from the
                  previous page's, loses the excess, up to its whole length. */
               if (eos) {
                  const int64_t dur = pos - pos_before;
                  eos_samples += dur;
                  const int64_t skip = prev_granule + eos_samples - granule;
                  if (skip > 0) s.end_trim += skip < dur ? skip : dur;
               }
            }
            packet_no++;
            cur.clear();
         }
      }
      if (granule >= 0) {
         s.last_granule = granule;
         prev_granule = granule;
      }
      p += 27 + nseg + body;
   }
   if (page_error || !cur.empty()) s.unsupported |= OPG_U_OGG;
   if (packet_no < 3) s.unsupported |= (packet_no == 0 ? OPG_U_NOT_OGG_OPUS : OPG_U_EMPTY);
   s.n_packets = (uint32_t)b.packets.size() - s.first_packet;
   s.n_frames = (uint32_t)b.frames.size() - s.first_frame;
   s.decoded_samples = pos;
   s.out_samples = pos - s.pre_skip - s.end_trim;
   if (s.out_samples < 0) s.out_samples = 0;
   b.songs.push_back(s);
}

/* Read up to max_songs Ogg members of a tar (skipping the first `skip` of them), keeping each file's bytes in `blob`.
   Members that do not start with "OggS" are counted in *non_ogg and skipped. The tar is read sequentially and exactly
   once. GNU long names and pax path records are honoured. */
struct OpgFile {
   std::string name;
   uint64_t off, size;
};

static inline bool opg_read_tar(const char *path, size_t skip, size_t max_songs, std::vector<uint8_t> &blob,
                                std::vector<OpgFile> &files, size_t *non_ogg) {
   FILE *f = fopen(path, "rb");
   if (!f) return false;
   static char iobuf[1 << 22];
   setvbuf(f, iobuf, _IOFBF, sizeof(iobuf));
   uint8_t h[512];
   size_t seen = 0, taken = 0;
   std::string long_name;
   while (taken < max_songs && fread(h, 1, 512, f) == 512) {
      if (h[0] == 0) break;
      uint64_t size = 0;
      if (h[124] & 0x80) {
         for (int i = 125; i < 136; i++) size = size << 8 | h[i];
      } else {
         for (int i = 124; i < 136 && h[i] >= '0' && h[i] <= '7'; i++) size = size * 8 + (h[i] - '0');
      }
      uint64_t padded = (size + 511) & ~511ull;
      char type = (char)h[156];
      if (type == 'L' || type == 'x') {
         std::vector<char> meta(padded);
         if (fread(meta.data(), 1, padded, f) != padded) break;
         if (type == 'L') {
            long_name.assign(meta.data(), strnlen(meta.data(), size));
         } else {
            /* pax records: "<len> key=value\n" */
            size_t q = 0;
            while (q < size) {
               size_t len = strtoul(meta.data() + q, nullptr, 10);
               if (len == 0 || q + len > size) break;
               std::string rec(meta.data() + q, len);
               size_t sp = rec.find(' ');
               if (sp != std::string::npos && rec.compare(sp + 1, 5, "path=") == 0)
                  long_name = rec.substr(sp + 6, rec.size() - sp - 7);
               q += len;
            }
         }
         continue;
      }
      bool regular = (type == '0' || type == 0);
      std::string name = long_name.empty() ? std::string((const char *)h, strnlen((const char *)h, 100)) : long_name;
      long_name.clear();
      if (!regular || size < 4) {
         if (fseeko(f, (off_t)padded, SEEK_CUR) != 0) break;
         continue;
      }
      uint8_t magic[4];
      if (fread(magic, 1, 4, f) != 4) break;
      bool ogg = memcmp(magic, "OggS", 4) == 0;
      if (!ogg) (*non_ogg)++;
      if (!ogg || seen++ < skip) {
         if (fseeko(f, (off_t)(padded - 4), SEEK_CUR) != 0) break;
         continue;
      }
      OpgFile of;
      of.name = name;
      of.off = blob.size();
      of.size = size;
      blob.resize(blob.size() + padded);
      memcpy(blob.data() + of.off, magic, 4);
      if (fread(blob.data() + of.off + 4, 1, padded - 4, f) != padded - 4) {
         blob.resize(of.off);
         break;
      }
      blob.resize(of.off + size);
      files.push_back(of);
      taken++;
   }
   fclose(f);
   return true;
}

static inline bool opg_read_file(const char *path, std::vector<uint8_t> &blob, std::vector<OpgFile> &files) {
   FILE *f = fopen(path, "rb");
   if (!f) return false;
   fseeko(f, 0, SEEK_END);
   uint64_t size = (uint64_t)ftello(f);
   fseeko(f, 0, SEEK_SET);
   OpgFile of;
   of.name = path;
   of.off = blob.size();
   of.size = size;
   blob.resize(blob.size() + size);
   bool ok = fread(blob.data() + of.off, 1, size, f) == size;
   fclose(f);
   if (ok) files.push_back(of);
   return ok;
}

#endif
