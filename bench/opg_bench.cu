/* opus-cuda: benchmark and check harness. Compiles with nvcc (GPU kernels + CPU paths) or with a plain C++17 compiler (CPU only).

   opg <input.tar | file.opus ...> [options]
     --songs N          Ogg members to take from a tar (default 64)
     --skip N           Ogg members to skip first (default 0)
     --threads N        CPU threads for the reference decode and the CPU paths (default: all)
     --cpu              run the stages on CPU threads instead of the GPU
     --stage1-only      stop after the parse (stage 1)
     --passes N         timed passes over each batch; the best and the median are reported (default 5)
     --block N          CUDA threads per block of the kernels with a thread per item (default 128; the parse always 128)
     --pcm-gb X         sample-buffer budget per batch in GB; songs are batched to fit (default 10)
     --serial-deemph    de-emphasis as one sequential filter per (song, channel) instead of the frame-parallel form
     --thread-imdct     stage 4 as one thread per (frame, channel) instead of one warp per (frame, channel)
     --thread-comb      stage 6 as one thread per run instead of one warp per run
     --thread-deemph    stage 8 as one thread per (frame, channel) instead of the coalesced warp form
     --thread-tdac      stage 5 as one thread per (frame, channel) instead of one warp per (frame, channel)
     --thread-dstate    stage 7 as one thread per (frame, channel) instead of the coalesced warp form
     --no-rot-table     CPU only: take the band rotation's cosines as libopus does instead of from the table
     --same-frame K     timing experiment: every frame decodes the bytes of frame K (results are then meaningless)
     --ref-bench        time libopus alone on these songs: one thread, then --threads threads
     --bands-reparse    stage 3 parses every frame again (one thread per frame) instead of running the decode program the
                        parse wrote (one warp per frame)
     --prog-cap N       a test of the fallback: let a frame's decode program take at most N records per channel (a frame
                        whose program does not fit is parsed again in stage 3)
     --prog-stats       print how many records the frames' programs take
     --prog-coverage    with --cpu --stage1-only: count the paths of stage 3 the frames' programs take
     --dump-state FILE  write the first batch's per-frame state after the run: final ranges, meta words, energy records
                        and the energies (stage 2), for comparing two runs
     --bands-ws         with --bands-reparse: the workspace in shared memory (k_bands_ws) instead of thread-local arrays
     --bands-per-lane N with --bands-ws: frames each thread decodes in turn (default 8)
     --bands-block N    CUDA threads per block for the thread-local stage 3 (default 128)
     --bands-shm KB     thread-local stage 3: shared memory to reserve per block, to cap the blocks per SM (default 0)
     --no-ref           skip the libopus reference (then nothing is checked)
     --dump DIR         write each song's samples as float32 [C][n] files: <index>.ours.f32 and <index>.ref.f32, plus index.json
     --fast             fast mode: output equal to libopus up to float rounding (GPU, default stage forms)
     --hash             print a hash of each song's samples (its channels' decoded samples, bit for bit), to compare builds
     --diff-frames N    for each song that differs from libopus, print its first N differing packets with their frame flags,
                        post-filter parameters and the previous frame's
     --poison           fill the sample buffer with NaN before every pass, so a read of anything the decoder did not write
                        shows up in the comparison
     --loop-seconds S   after the checks, repeat upload + all stages on the first batch for S seconds (for power readings)
   Prints one JSON object per line. */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <opus.h>

#include "opg_pipeline.h"

static double now_s() {
   return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* ---------------------------------------------------------------------------------------------------------------------- */

struct DiffPacket {
   uint32_t packet, frame;       /* the packet's index in its song, its first frame's index in the batch */
   int count, first_offset;      /* differing samples (all channels), first differing sample's offset in the packet */
   double max_abs;
};

struct SongCheck {
   int64_t samples = 0, differing = 0, first_diff = -1;
   double max_abs = 0, sum_d2 = 0, sum_r2 = 0;
   uint64_t packets = 0, rng_mismatch = 0, diff_packets = 0;
   int ref_error = 0;
   double cpu_s = 0;
   std::vector<DiffPacket> diff_list;   /* the first 64 packets with any differing sample */
};

/* libopus on one song, the way FFmpeg's libopus wrapper drives it (one decoder per stream at 48 kHz with the header's channel
   count and output gain, opus_decode_float per packet), compared with our final ranges and, when pcm is given, our samples. */
static SongCheck check_song(const Batch &B, size_t si, bool have_pcm, std::vector<float> *ref_out) {
   const OpgSong &s = B.b.songs[si];
   const opg_song_dev &d = B.songs[si];
   SongCheck r;
   int err = 0;
   OpusDecoder *dec = opus_decoder_create(48000, s.channels, &err);
   if (!dec || err != OPUS_OK) {
      fprintf(stderr, "opus_decoder_create failed: %d\n", err);
      exit(1);
   }
   opus_decoder_ctl(dec, OPUS_SET_GAIN(s.gain_q8));
   std::vector<float> pcm(5760 * 2);
   if (ref_out) ref_out->assign((size_t)s.channels * (size_t)s.decoded_samples, 0.f);
   int64_t pos = 0;
   double t0 = now_s();
   for (uint32_t k = 0; k < s.n_packets; k++) {
      const OpgPacket &p = B.b.packets[s.first_packet + k];
      int n = opus_decode_float(dec, B.b.bytes.data() + p.off, (opus_int32)p.len, pcm.data(), 5760, 0);
      if (n < 0) {
         r.ref_error = n;
         break;
      }
      opus_uint32 rng = 0;
      opus_decoder_ctl(dec, OPUS_GET_FINAL_RANGE(&rng));
      if (!s.unsupported && p.n_frames) {
         r.packets++;
         if (B.rng[p.first_frame + p.n_frames - 1] != rng) r.rng_mismatch++;
      }
      if (pos + n > s.decoded_samples) break;
      DiffPacket dp{k, p.n_frames ? p.first_frame : 0, 0, -1, 0.0};
      for (int ch = 0; ch < s.channels; ch++) {
         const float *ours = have_pcm ? B.pcm.data() + d.lane[ch] + pos : nullptr;
         float *ro = ref_out ? ref_out->data() + (size_t)ch * (size_t)s.decoded_samples + pos : nullptr;
         for (int j = 0; j < n; j++) {
            float a = pcm[(size_t)j * s.channels + ch];
            if (ro) ro[j] = a;
            if (ours) {
               float o = ours[j];
               r.sum_r2 += (double)a * a;
               if (o != a) {
                  double dd = (double)o - a;
                  if (r.first_diff < 0) r.first_diff = (pos + j) * s.channels + ch;
                  r.differing++;
                  r.sum_d2 += dd * dd;
                  if (std::fabs(dd) > r.max_abs) r.max_abs = std::fabs(dd);
                  if (!(dd == dd)) r.max_abs = 1e30;
                  dp.count++;
                  if (dp.first_offset < 0 || j < dp.first_offset) dp.first_offset = j;
                  if (std::fabs(dd) > dp.max_abs) dp.max_abs = std::fabs(dd);
               }
            }
         }
      }
      if (dp.count) {
         r.diff_packets++;
         if (r.diff_list.size() < 64) r.diff_list.push_back(dp);
      }
      r.samples += (int64_t)n * s.channels;
      pos += n;
   }
   r.cpu_s = now_s() - t0;
   opus_decoder_destroy(dec);
   return r;
}

static double snr_db(const SongCheck &r) {
   if (r.sum_d2 <= 0) return 999.0;
   if (r.sum_r2 <= 0) return -999.0;
   return 10.0 * std::log10(r.sum_r2 / r.sum_d2);
}

static void dump_f32(const std::string &path, const float *a, size_t n, const float *b2, size_t n2) {
   FILE *f = fopen(path.c_str(), "wb");
   if (!f) {
      fprintf(stderr, "cannot write %s\n", path.c_str());
      exit(1);
   }
   if (fwrite(a, sizeof(float), n, f) != n || (b2 && fwrite(b2, sizeof(float), n2, f) != n2)) {
      fprintf(stderr, "short write to %s\n", path.c_str());
      exit(1);
   }
   fclose(f);
}

static std::string json_escape(const std::string &s) {
   std::string o;
   for (unsigned char ch : s) {
      if (ch == '"' || ch == '\\') {
         o += '\\';
         o += (char)ch;
      } else if (ch < 0x20) {
         char b[8];
         snprintf(b, sizeof(b), "\\u%04x", ch);
         o += b;
      } else
         o += (char)ch;
   }
   return o;
}

static void survey(const OpgBatch &b, size_t non_ogg) {
   uint64_t packets = 0, celt = 0, silk = 0, hybrid = 0, stereo = 0, code[4] = {0}, fs[4] = {0}, bw[4] = {0};
   for (int toc = 0; toc < 256; toc++) {
      uint64_t n = b.toc_hist[toc];
      if (!n) continue;
      packets += n;
      code[toc & 3] += n;
      if (toc & 4) stereo += n;
      if (toc & 0x80) {
         celt += n;
         fs[(toc >> 3) & 3] += n;
         bw[(toc >> 5) & 3] += n;
      } else if ((toc & 0x60) == 0x60)
         hybrid += n;
      else
         silk += n;
   }
   uint64_t multi = 0;
   for (int k = 2; k < 49; k++) multi += b.frames_per_packet_hist[k];
   int unsupported = 0, mono = 0, gain = 0, reasons[8] = {0};
   double audio_s = 0;
   uint64_t file_bytes = 0;
   for (const OpgSong &s : b.songs) {
      if (s.unsupported) unsupported++;
      for (int k = 0; k < 8; k++)
         if (s.unsupported & (1 << k)) reasons[k]++;
      if (s.channels == 1) mono++;
      if (s.gain_q8 != 0) gain++;
      audio_s += s.out_samples / 48000.0;
      file_bytes += s.file_size;
   }
   printf("{\"survey\": {\"songs\": %zu, \"non_ogg_members_skipped\": %zu, \"audio_hours\": %.3f, \"file_gb\": %.3f, "
          "\"mean_song_s\": %.1f, \"kbps\": %.1f, \"packets\": %llu, \"frames\": %zu, \"packet_bytes_mean\": %.1f, "
          "\"celt_only\": %llu, \"silk_only\": %llu, \"hybrid\": %llu, \"stereo_packets\": %llu, "
          "\"frame_ms_2.5_5_10_20\": [%llu, %llu, %llu, %llu], \"bandwidth_nb_wb_swb_fb\": [%llu, %llu, %llu, %llu], "
          "\"toc_code_0_1_2_3\": [%llu, %llu, %llu, %llu], \"multi_frame_packets\": %llu, "
          "\"mono_songs\": %d, \"songs_with_header_gain\": %d, \"unsupported_songs\": %d, "
          "\"unsupported_reasons\": {\"not_ogg_opus\": %d, \"channels\": %d, \"not_celt\": %d, \"dtx\": %d, \"bad_packet\": %d, "
          "\"ogg\": %d, \"empty\": %d, \"stereo_in_mono\": %d}}}\n",
          b.songs.size(), non_ogg, audio_s / 3600, file_bytes / 1e9, b.songs.empty() ? 0.0 : audio_s / b.songs.size(),
          audio_s > 0 ? file_bytes * 8 / audio_s / 1000 : 0.0, (unsigned long long)packets, b.frames.size(),
          packets ? (double)b.bytes.size() / packets : 0.0, (unsigned long long)celt, (unsigned long long)silk,
          (unsigned long long)hybrid, (unsigned long long)stereo, (unsigned long long)fs[0], (unsigned long long)fs[1],
          (unsigned long long)fs[2], (unsigned long long)fs[3], (unsigned long long)bw[0], (unsigned long long)bw[1],
          (unsigned long long)bw[2], (unsigned long long)bw[3], (unsigned long long)code[0], (unsigned long long)code[1],
          (unsigned long long)code[2], (unsigned long long)code[3], (unsigned long long)multi, mono, gain, unsupported,
          reasons[0], reasons[1], reasons[2], reasons[3], reasons[4], reasons[5], reasons[6], reasons[7]);
   std::vector<std::pair<std::string, int>> vend;
   for (const OpgSong &s : b.songs) {
      char key[512];
      snprintf(key, sizeof(key), "%s | ch=%d pre_skip=%d rate=%u gain=%d map=%d", s.vendor.c_str(), s.channels, s.pre_skip,
               s.input_rate, s.gain_q8, s.mapping_family);
      bool found = false;
      for (auto &v : vend)
         if (v.first == key) {
            v.second++;
            found = true;
         }
      if (!found) vend.emplace_back(key, 1);
   }
   std::sort(vend.begin(), vend.end(), [](const std::pair<std::string, int> &a, const std::pair<std::string, int> &c) { return a.second > c.second; });
   for (size_t i = 0; i < vend.size() && i < 12; i++)
      printf("{\"encoder\": \"%s\", \"songs\": %d}\n", json_escape(vend[i].first).c_str(), vend[i].second);
   fflush(stdout);
}

/* What the frames carry, from the parse results: how much of the stream the post-filter, transients etc. touch. */
static void frame_stats(const Batch &B) {
   uint64_t n = 0, pf = 0, tr = 0, sil = 0, intra = 0, ac = 0, errf = 0, runs = 0, run_frames = 0, max_run = 0;
   std::vector<uint64_t> run_len;
   for (size_t si = 0; si < B.b.songs.size(); si++) {
      const OpgSong &s = B.b.songs[si];
      if (s.unsupported) continue;
      uint64_t cur = 0;
      for (uint32_t k = 0; k < s.n_frames; k++) {
         int fl = OPG_META_FLAGS(B.meta[s.first_frame + k]);
         bool prev_pf = k > 0 && (OPG_META_FLAGS(B.meta[s.first_frame + k - 1]) & OPG_F_PF);
         bool active = (fl & OPG_F_PF) || prev_pf;
         n++;
         pf += (fl & OPG_F_PF) != 0;
         tr += (fl & OPG_F_TRANSIENT) != 0;
         sil += (fl & OPG_F_SILENCE) != 0;
         intra += (fl & OPG_F_INTRA) != 0;
         ac += (fl & OPG_F_ANTI_COLLAPSE) != 0;
         errf += (fl & OPG_F_ERROR) != 0;
         if (active)
            cur++;
         else if (cur) {
            run_len.push_back(cur);
            cur = 0;
         }
      }
      if (cur) run_len.push_back(cur);
   }
   if (n == 0) return;
   std::sort(run_len.begin(), run_len.end());
   for (uint64_t l : run_len) {
      runs++;
      run_frames += l;
      max_run = std::max(max_run, l);
   }
   printf("{\"frame_stats\": {\"frames\": %llu, \"postfilter_pct\": %.2f, \"postfiltered_frames_pct\": %.2f, \"transient_pct\": %.2f, "
          "\"silence_pct\": %.3f, \"intra_pct\": %.3f, \"anti_collapse_pct\": %.3f, \"error_flag_frames\": %llu, "
          "\"postfilter_runs\": %llu, \"run_frames_mean\": %.1f, \"run_frames_median\": %llu, \"run_frames_p99\": %llu, "
          "\"run_frames_max\": %llu}}\n",
          (unsigned long long)n, 100.0 * pf / n, 100.0 * run_frames / n, 100.0 * tr / n, 100.0 * sil / n, 100.0 * intra / n,
          100.0 * ac / n, (unsigned long long)errf, (unsigned long long)runs, runs ? (double)run_frames / runs : 0.0,
          (unsigned long long)(runs ? run_len[runs / 2] : 0), (unsigned long long)(runs ? run_len[(size_t)(runs * 0.99)] : 0),
          (unsigned long long)max_run);
   fflush(stdout);
}

/* How many records the frames' decode programs take (from the meta words; counted on past an overflow). */
static void print_prog_stats(const Batch &B) {
   size_t overflow = 0;
   std::vector<int> used;
   for (size_t i = 0; i < B.b.frames.size(); i++) {
      if (B.b.frames[i].len < 2) continue;
      used.push_back(OPG_META_PROG_RECORDS(B.meta[i]));
      overflow += (OPG_META_FLAGS(B.meta[i]) & OPG_F_PROG_OVERFLOW) != 0;
   }
   std::sort(used.begin(), used.end());
   size_t n = used.size();
   double mean = 0;
   for (int u : used) mean += u;
   printf("{\"program\": {\"frames\": %zu, \"overflow_frames\": %zu, \"records_mean\": %.1f, \"records_p50\": %d, "
          "\"records_p99\": %d, \"records_p999\": %d, \"records_max\": %d}}\n",
          n, overflow, n ? mean / n : 0.0, n ? used[n / 2] : 0, n ? used[(size_t)(n * 0.99)] : 0,
          n ? used[(size_t)(n * 0.999)] : 0, n ? used.back() : 0);
   fflush(stdout);
}

/* Which paths of the stage-3 program the frames take, read from the programs themselves (CPU run with --stage1-only, so
   that nothing has overwritten them): a check of what a set of test files covers. */
static void print_prog_coverage(const Runner &R, const Batch &B) {
   uint64_t n[24] = {0};
   enum { FRAMES, SILENT, AC, TRANSIENT, MONO_IN_STEREO, NARROW, BAND_N1, BAND_N2, BAND_MERGE, BAND_DUAL, DUAL_AVG, INV,
          SIDE_FIRST, N2C, TF_POS, TF_NEG, L_PULSE, L_ZERO, L_NOISE, L_FOLD, L_B16, OVERFLOWED };
   static const char *name[] = {"frames", "silent", "anti_collapse", "short_blocks", "mono_frame_in_stereo", "end_below_21",
                                "band_n1", "band_stereo_n2", "band_stereo_merge", "band_dual", "dual_average", "side_inverted",
                                "side_first", "n2_mid_in_y", "tf_recombine", "tf_time_divide", "leaf_pulses", "leaf_zero",
                                "leaf_noise", "leaf_fold", "leaf_b16", "overflow"};
   const int16_t *eBands = OPG_EBANDS;
   for (size_t i = 0; i < B.b.frames.size(); i++) {
      const opg_frame &f = B.b.frames[i];
      if (f.len < 2) continue;
      n[FRAMES]++;
      if (OPG_META_FLAGS(B.meta[i]) & OPG_F_PROG_OVERFLOW) {
         n[OVERFLOWED]++;
         continue;
      }
      const opg_song_dev &s = B.songs[f.song];
      opg_prog_at at[2];
      const int split = opg_prog_layout(&R.c, &f, &s, at);
      const opg_rec4 h = at[0].lo[0];
      const int end = h.b & 255, C = (h.b >> 8) & 255, LM = (h.b >> 16) & 255, fl = (h.c >> 8) & 255;
      const int np[2] = {(int)(h.a & 0xFFFF), (int)(h.d & 0xFFFF)}, no[2] = {(int)(h.a >> 16), (int)(h.d >> 16)};
      n[SILENT] += (fl & OPG_PROG_SILENCE) != 0;
      n[AC] += (fl & OPG_PROG_AC) != 0;
      n[TRANSIENT] += (h.b >> 24) > 1;
      n[MONO_IN_STEREO] += C == 1 && s.channels == 2;
      n[NARROW] += end < OPG_NBANDS;
      for (int b = 0; b < end; b++) {
         const uint32_t bf = (split && b >= OPG_GROUP_BAND ? at[1].lo[b - OPG_GROUP_BAND] : at[0].lo[1 + b]).b;
         const int N = (eBands[b + 1] - eBands[b]) << LM;
         if (N == 1) n[BAND_N1]++;
         else if (bf & OPG_BAND_DUAL) n[BAND_DUAL]++;
         else if (C == 2) n[N == 2 ? BAND_N2 : BAND_MERGE]++;
         n[DUAL_AVG] += (bf & OPG_BAND_DUAL_AVG) != 0;
         n[INV] += (bf & OPG_BAND_INV) != 0;
         n[SIDE_FIRST] += (bf & OPG_BAND_SIDE_FIRST) != 0;
         n[N2C] += (bf & OPG_BAND_N2C) != 0;
         n[TF_POS] += OPG_BAND_TF(bf) > 0;
         n[TF_NEG] += OPG_BAND_TF(bf) < 0;
      }
      for (int g = 0; g < (split ? 2 : 1); g++)
         for (int k = 0; k < np[g] + no[g]; k++) {
            const int first = opg_prog_first_leaf(split, end, g);
            const opg_rec4 r = *opg_prog_rec(&at[g], k < np[g] ? first + k : at[g].cap - 1 - (k - np[g]));
            const int kind = (r.a >> 24) & 3;
            n[kind == OPG_LEAF_PULSE ? L_PULSE : kind == OPG_LEAF_ZERO ? L_ZERO : kind == OPG_LEAF_NOISE ? L_NOISE : L_FOLD]++;
            n[L_B16] += ((r.a >> 16) & 255) == 16;
         }
   }
   printf("{\"program_coverage\": {");
   for (int k = 0; k <= OVERFLOWED; k++) printf("%s\"%s\": %llu", k ? ", " : "", name[k], (unsigned long long)n[k]);
   printf("}}\n");
   fflush(stdout);
}

static int run(int argc, char **argv);

int main(int argc, char **argv) {
   try {
      return run(argc, argv);
   } catch (const std::exception &e) {
      fprintf(stderr, "%s\n", e.what());
      return 1;
   }
}

static int run(int argc, char **argv) {
   std::vector<std::string> inputs;
   size_t songs = 64, skip = 0;
   int threads = (int)std::thread::hardware_concurrency(), passes = 5, block = 128;
   bool do_ref = true, use_cpu = !OPG_HAVE_CUDA, stage1_only = false, serial_deemph = false;
   bool coop_imdct = true, wave_comb_on = true, use_rot = true, ref_bench = false, coop_deemph = true;
   bool coop_tdac = true, coop_dstate = true;
   long same_frame = -1;
   int bands_block = 128, bands_per_lane = 8, prog_cap = 0;
   bool bands_ws = false, bands_prog = true, prog_stats = false, prog_coverage = false;
   double bands_shm_kb = 0;
   double pcm_gb = 10.0, loop_seconds = 0;
   std::string dump_dir, dump_state;
   bool hash_out = false, fast = false;
   int diff_frames = 0;
   bool poison = false;
   for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      auto val = [&]() -> const char * {
         if (i + 1 >= argc) {
            fprintf(stderr, "%s needs a value\n", a.c_str());
            exit(2);
         }
         return argv[++i];
      };
      if (a == "--songs") songs = (size_t)atol(val());
      else if (a == "--skip") skip = (size_t)atol(val());
      else if (a == "--threads") threads = atoi(val());
      else if (a == "--passes") passes = atoi(val());
      else if (a == "--block") block = atoi(val());
      else if (a == "--pcm-gb") pcm_gb = atof(val());
      else if (a == "--loop-seconds") loop_seconds = atof(val());
      else if (a == "--dump") dump_dir = val();
      else if (a == "--hash") hash_out = true;
      else if (a == "--fast") fast = true;
      else if (a == "--dump-state") dump_state = val();
      else if (a == "--diff-frames") diff_frames = atoi(val());
      else if (a == "--poison") poison = true;
      else if (a == "--no-ref") do_ref = false;
      else if (a == "--cpu") use_cpu = true;
      else if (a == "--stage1-only") stage1_only = true;
      else if (a == "--serial-deemph") serial_deemph = true;
      else if (a == "--thread-imdct") coop_imdct = false;
      else if (a == "--thread-comb") wave_comb_on = false;
      else if (a == "--thread-deemph") coop_deemph = false;
      else if (a == "--thread-tdac") coop_tdac = false;
      else if (a == "--thread-dstate") coop_dstate = false;
      else if (a == "--no-rot-table") use_rot = false;
      else if (a == "--same-frame") same_frame = atol(val());
      else if (a == "--ref-bench") ref_bench = true;
      else if (a == "--bands-block") bands_block = atoi(val());
      else if (a == "--bands-ws") bands_ws = true;
      else if (a == "--bands-reparse") bands_prog = false;
      else if (a == "--prog-cap") prog_cap = atoi(val());
      else if (a == "--prog-stats") prog_stats = true;
      else if (a == "--prog-coverage") prog_coverage = true;
      else if (a == "--bands-per-lane") bands_per_lane = atoi(val());
      else if (a == "--bands-shm") bands_shm_kb = atof(val());
      else if (a.rfind("--", 0) == 0) {
         fprintf(stderr, "unknown option %s\n", a.c_str());
         return 2;
      } else
         inputs.push_back(a);
   }
   if (inputs.empty()) {
      fprintf(stderr, "usage: opg <input.tar | file.opus ...> [options]\n");
      return 2;
   }
   if (!OPG_HAVE_CUDA && !use_cpu) return 2;

   /* read */
   double t0 = now_s();
   std::vector<uint8_t> blob;
   std::vector<OpgFile> files;
   size_t non_ogg = 0;
   for (const std::string &in : inputs) {
      bool ok = in.size() > 4 && in.compare(in.size() - 4, 4, ".tar") == 0 ? opg_read_tar(in.c_str(), skip, songs, blob, files, &non_ogg)
                                                                         : opg_read_file(in.c_str(), blob, files);
      if (!ok) {
         fprintf(stderr, "cannot read %s\n", in.c_str());
         return 1;
      }
   }
   double t_read = now_s() - t0;

   /* demux into batches that fit the sample-buffer budget */
   t0 = now_s();
   std::vector<Batch> batches;
   OpgBatch all_stats;      /* survey over every song */
   {
      size_t budget = (size_t)(pcm_gb * 1e9 / 4);
      batches.emplace_back();
      size_t used = 0;
      for (const OpgFile &f : files) {
         OpgBatch one;
         opg_add_song(one, blob.data() + f.off, f.size, f.name, f.off);
         const OpgSong &s = one.songs[0];
         size_t need = s.unsupported ? 0 : (size_t)s.channels * ((size_t)s.decoded_samples + 64);
         if (used + need > budget && !batches.back().b.songs.empty()) {
            batches.emplace_back();
            used = 0;
         }
         opg_add_song(batches.back().b, blob.data() + f.off, f.size, f.name, f.off);
         opg_add_song(all_stats, blob.data() + f.off, f.size, f.name, f.off);
         used += need;
      }
      for (Batch &B : batches) {
         for (const OpgSong &s : B.b.songs)
            if (s.unsupported)
               for (uint32_t k = 0; k < s.n_frames; k++) B.b.frames[s.first_frame + k].len = 0;
         layout(B);
      }
   }
   double t_demux = now_s() - t0;
   printf("{\"input\": {\"ogg_files\": %zu, \"bytes\": %zu, \"read_s\": %.3f, \"demux_s\": %.3f, \"batches\": %zu}}\n", files.size(),
          blob.size(), t_read, t_demux, batches.size());
   survey(all_stats, non_ogg);
   for (const OpgSong &s : all_stats.songs)
      if (s.unsupported) printf("{\"unsupported_song\": \"%s\", \"reasons\": %d}\n", json_escape(s.name).c_str(), s.unsupported);
   fflush(stdout);

   /* libopus alone: decode only, nothing compared */
   if (ref_bench) {
      std::vector<std::pair<size_t, size_t>> list;      /* (batch, song) */
      double audio_s = 0;
      for (size_t bi = 0; bi < batches.size(); bi++)
         for (size_t si = 0; si < batches[bi].b.songs.size(); si++)
            if (!batches[bi].b.songs[si].unsupported) {
               list.emplace_back(bi, si);
               audio_s += batches[bi].b.songs[si].decoded_samples / 48000.0;
            }
      auto decode_one = [&](size_t li) {
         const Batch &B = batches[list[li].first];
         const OpgSong &s = B.b.songs[list[li].second];
         int err = 0;
         OpusDecoder *dec = opus_decoder_create(48000, s.channels, &err);
         opus_decoder_ctl(dec, OPUS_SET_GAIN(s.gain_q8));
         std::vector<float> pcm(5760 * 2);
         for (uint32_t k = 0; k < s.n_packets; k++) {
            const OpgPacket &p = B.b.packets[s.first_packet + k];
            if (opus_decode_float(dec, B.b.bytes.data() + p.off, (opus_int32)p.len, pcm.data(), 5760, 0) < 0) break;
         }
         opus_decoder_destroy(dec);
      };
      double best1 = 1e30, bestn = 1e30;
      for (int rep = 0; rep < 3; rep++) {
         double t1 = now_s();
         for (size_t li = 0; li < list.size(); li++) decode_one(li);
         best1 = std::min(best1, now_s() - t1);
         t1 = now_s();
         parallel_for(list.size(), threads, [&](size_t li, int) { decode_one(li); });
         bestn = std::min(bestn, now_s() - t1);
      }
      printf("{\"libopus_bench\": {\"version\": \"%s\", \"songs\": %zu, \"audio_hours\": %.3f, \"one_thread_s\": %.3f, "
             "\"one_thread_s_per_song\": %.4f, \"one_thread_x_realtime\": %.0f, \"threads\": %d, \"n_thread_wall_s\": %.3f, "
             "\"n_thread_songs_per_s\": %.1f, \"n_thread_x_realtime\": %.0f, \"note\": \"decode only, packets in RAM, best of 3\"}}\n",
             opus_get_version_string(), list.size(), audio_s / 3600, best1, best1 / list.size(), audio_s / best1, threads, bestn,
             list.size() / bestn, audio_s / bestn);
      fflush(stdout);
   }

   /* run */
   std::vector<SongCheck> checks;
   std::vector<double> stage_best(NSTAGES, 0.0), stage_med(NSTAGES, 0.0);
   double total_best = 0, total_med = 0, upload_total = 0, ref_cpu = 0, ref_wall = 0;
   size_t frames_done = 0, songs_done = 0, song_index = 0;
   double audio_done = 0;
   std::string index_json = "[";
   int last_stage = stage1_only ? 0 : NSTAGES - 1;
   for (size_t bi = 0; bi < batches.size(); bi++) {
      Batch &B = batches[bi];
      Runner R;
      R.gpu = !use_cpu;
      R.threads = threads;
      R.block = block;
      R.serial_deemph = serial_deemph;
      R.coop_imdct = coop_imdct;
      R.wave_comb_on = wave_comb_on;
      R.coop_deemph = coop_deemph;
      R.coop_tdac = coop_tdac;
      R.coop_dstate = coop_dstate;
      R.fast = fast;
      R.use_rot = use_rot;
      R.bands_block = bands_block;
      R.bands_ws = bands_ws;
      R.bands_per_lane = bands_per_lane;
      R.bands_shm = (size_t)(bands_shm_kb * 1024);
      R.bands_prog = bands_prog && !bands_ws;
      R.prog_cap = prog_cap;
      if (same_frame >= 0) {
         opg_frame src = B.b.frames[(size_t)same_frame];
         for (opg_frame &fr : B.b.frames)
            if (fr.len) {
               fr.off = src.off;
               fr.len = src.len;
            }
         do_ref = false;
      }
      R.alloc(B);
      std::vector<std::vector<double>> tm(NSTAGES);
      std::vector<double> tot;
      for (int p = 0; p < passes + (R.gpu ? 1 : 0); p++) {      /* GPU pass 0 is the warm-up */
         if (poison) {
            size_t nb = sizeof(float) * (B.pcm_floats + 64);
#if OPG_HAVE_CUDA
            if (R.gpu) CU(cudaMemset(R.c.pcm, 0xFF, nb));
            else
#endif
               memset(R.c.pcm, 0xFF, nb);
         }
         double tu = now_s();
         R.upload(B);
         tu = now_s() - tu;
         double sum = 0;
         std::vector<double> ts(NSTAGES, 0.0);
         for (int k = 0; k <= last_stage; k++) {
            double t1 = now_s();
            R.stage(k);
            ts[k] = now_s() - t1;
            sum += ts[k];
         }
         if (R.gpu && p == 0) continue;
         for (int k = 0; k < NSTAGES; k++) tm[k].push_back(ts[k]);
         tot.push_back(sum);
         if (p == passes + (R.gpu ? 1 : 0) - 1) upload_total += tu;
      }
      auto best = [](std::vector<double> v) { return *std::min_element(v.begin(), v.end()); };
      auto med = [](std::vector<double> v) {
         std::sort(v.begin(), v.end());
         return v[v.size() / 2];
      };
      for (int k = 0; k < NSTAGES; k++) {
         stage_best[k] += best(tm[k]);
         stage_med[k] += med(tm[k]);
      }
      total_best += best(tot);
      total_med += med(tot);
      R.fetch_parse(B);
      if (!dump_state.empty() && bi == 0) {
         size_t nf = B.b.frames.size();
         std::vector<opg_erec> er(nf);
         std::vector<float> en(OPG_ENER_FLOATS * nf);
#if OPG_HAVE_CUDA
         if (R.gpu) {
            CU(cudaMemcpy(er.data(), R.c.erec, sizeof(opg_erec) * nf, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(en.data(), R.c.ener, sizeof(float) * en.size(), cudaMemcpyDeviceToHost));
         } else
#endif
         {
            er = R.h_erec;
            en = R.h_ener;
         }
         FILE *fs = fopen(dump_state.c_str(), "wb");
         if (!fs || fwrite(B.rng.data(), 4, nf, fs) != nf || fwrite(B.meta.data(), 4, nf, fs) != nf
             || fwrite(er.data(), sizeof(opg_erec), nf, fs) != nf || fwrite(en.data(), 4, en.size(), fs) != en.size()) {
            fprintf(stderr, "cannot write %s\n", dump_state.c_str());
            return 1;
         }
         fclose(fs);
      }
      if (prog_stats && R.bands_prog) print_prog_stats(B);
      if (prog_coverage) {
         if (R.gpu || !stage1_only || !R.bands_prog) {
            fprintf(stderr, "--prog-coverage needs --cpu --stage1-only (and decode programs)\n");
            return 2;
         }
         print_prog_coverage(R, B);
      }
      if (!stage1_only) R.fetch_pcm(B);
      for (const OpgSong &s : B.b.songs)
         if (!s.unsupported) {
            songs_done++;
            frames_done += s.n_frames;
            audio_done += s.decoded_samples / 48000.0;
         }
      frame_stats(B);

      if (hash_out && !stage1_only) {
         std::vector<uint64_t> h(B.b.songs.size(), 0);
         parallel_for(B.b.songs.size(), threads, [&](size_t si, int) {
            const OpgSong &s = B.b.songs[si];
            if (s.unsupported) return;
            uint64_t x = 1469598103934665603ull;      /* FNV-1a over the 32-bit words of the samples */
            for (int ch = 0; ch < s.channels; ch++) {
               const float *a = B.pcm.data() + B.songs[si].lane[ch];
               for (int64_t j = 0; j < s.decoded_samples; j++) {
                  uint32_t w;
                  memcpy(&w, a + j, 4);
                  x = (x ^ w) * 1099511628211ull;
               }
            }
            h[si] = x;
         });
         for (size_t si = 0; si < B.b.songs.size(); si++)
            if (!B.b.songs[si].unsupported)
               printf("{\"hash\": {\"index\": %zu, \"name\": \"%s\", \"fnv1a64\": \"%016llx\"}}\n", song_index + si,
                      json_escape(B.b.songs[si].name).c_str(), (unsigned long long)h[si]);
         fflush(stdout);
      }

      if (do_ref || !dump_dir.empty()) {
         std::vector<SongCheck> cs(B.b.songs.size());
         double tw = now_s();
         size_t base_index = song_index;
         parallel_for(B.b.songs.size(), threads, [&](size_t si, int) {
            const OpgSong &s = B.b.songs[si];
            if (s.unsupported & (OPG_U_NOT_OGG_OPUS | OPG_U_CHANNELS)) return;
            std::vector<float> ref;
            bool have = !stage1_only && !s.unsupported;
            cs[si] = check_song(B, si, have, dump_dir.empty() ? nullptr : &ref);
            if (!dump_dir.empty() && have) {
               const opg_song_dev &d = B.songs[si];
               size_t n = (size_t)s.decoded_samples;
               char name[64];
               snprintf(name, sizeof(name), "/%06zu", base_index + si);
               dump_f32(dump_dir + name + ".ours.f32", B.pcm.data() + d.lane[0], n, s.channels == 2 ? B.pcm.data() + d.lane[1] : nullptr, n);
               dump_f32(dump_dir + name + ".ref.f32", ref.data(), ref.size(), nullptr, 0);
            }
         });
         ref_wall += now_s() - tw;
         for (size_t si = 0; si < cs.size(); si++) {
            const OpgSong &s = B.b.songs[si];
            ref_cpu += cs[si].cpu_s;
            if (!s.unsupported) checks.push_back(cs[si]);
            if (diff_frames > 0 && cs[si].differing > 0) {
               printf("{\"diff_song\": {\"index\": %zu, \"name\": \"%s\", \"differing\": %lld, \"max_abs\": %.4g, \"diff_packets\": %llu, "
                      "\"first\": [", song_index + si, json_escape(s.name).c_str(), (long long)cs[si].differing, cs[si].max_abs,
                      (unsigned long long)cs[si].diff_packets);
               for (size_t q = 0; q < cs[si].diff_list.size() && (int)q < diff_frames; q++) {
                  const DiffPacket &dp = cs[si].diff_list[q];
                  uint32_t m = B.meta[dp.frame], pm = dp.frame > s.first_frame ? B.meta[dp.frame - 1] : 0;
                  printf("%s{\"packet\": %u, \"frame\": %u, \"count\": %d, \"first_offset\": %d, \"max_abs\": %.4g, "
                         "\"flags\": %d, \"pitch\": %d, \"qg\": %d, \"tapset\": %d, \"prev_flags\": %d, \"prev_pitch\": %d, "
                         "\"prev_qg\": %d, \"prev_tapset\": %d}", q ? ", " : "", dp.packet, dp.frame - s.first_frame, dp.count,
                         dp.first_offset, dp.max_abs, OPG_META_FLAGS(m), OPG_META_PITCH(m), OPG_META_QG(m), OPG_META_TAPSET(m),
                         OPG_META_FLAGS(pm), OPG_META_PITCH(pm), OPG_META_QG(pm), OPG_META_TAPSET(pm));
               }
               printf("]}}\n");
            }
            char rec[1024];
            snprintf(rec, sizeof(rec), "%s{\"index\": %zu, \"name\": \"%s\", \"channels\": %d, \"decoded_samples\": %lld, \"pre_skip\": %d, "
                     "\"out_samples\": %lld, \"unsupported\": %d}",
                     index_json.size() > 1 ? ", " : "", song_index + si, json_escape(s.name).c_str(), s.channels,
                     (long long)s.decoded_samples, s.pre_skip, (long long)s.out_samples, s.unsupported);
            index_json += rec;
         }
      }
      song_index += B.b.songs.size();

      if (loop_seconds > 0 && bi == 0) {
         double tl = now_s();
         size_t iters = 0;
         while (now_s() - tl < loop_seconds) {
            R.upload(B);
            for (int k = 0; k <= last_stage; k++) R.stage(k);
            iters++;
         }
         double el = now_s() - tl;
         size_t ns = 0;
         for (const OpgSong &s : B.b.songs) ns += !s.unsupported;
         printf("{\"loop\": {\"seconds\": %.1f, \"iterations\": %zu, \"songs_per_s\": %.1f, \"includes\": \"upload of packet bytes + all stages; output stays on the device\"}}\n",
                el, iters, iters * ns / el);
         fflush(stdout);
      }
      R.release();
      B.pcm.clear();
      B.pcm.shrink_to_fit();
   }
   if (!dump_dir.empty()) {
      index_json += "]\n";
      FILE *f = fopen((dump_dir + "/index.json").c_str(), "w");
      if (!f) return 1;
      fputs(index_json.c_str(), f);
      fclose(f);
   }

   /* report */
   printf("{\"timing\": {\"device\": \"%s\", \"songs\": %zu, \"frames\": %zu, \"audio_hours\": %.3f, \"batches\": %zu, \"passes\": %d, "
          "\"stage_ms_best\": {",
          use_cpu ? "cpu" : "gpu", songs_done, frames_done, audio_done / 3600, batches.size(), passes);
   for (int k = 0; k <= last_stage; k++) printf("%s\"%s\": %.2f", k ? ", " : "", STAGE_NAME[k], 1e3 * stage_best[k]);
   printf("}, \"stage_ms_median\": {");
   for (int k = 0; k <= last_stage; k++) printf("%s\"%s\": %.2f", k ? ", " : "", STAGE_NAME[k], 1e3 * stage_med[k]);
   printf("}, \"all_stages_s_best\": %.4f, \"all_stages_s_median\": %.4f, \"upload_s\": %.4f, "
          "\"songs_per_s_best\": %.1f, \"songs_per_s_median\": %.1f, \"frames_per_s_best\": %.0f, \"x_realtime_best\": %.0f}}\n",
          total_best, total_med, upload_total, songs_done / total_best, songs_done / total_med, frames_done / total_best,
          audio_done / total_best);

   if (do_ref) {
      uint64_t packets = 0, rng_bad = 0;
      int64_t samples = 0, differing = 0;
      double max_abs = 0;
      int ref_errors = 0, exact_songs = 0;
      std::vector<double> snr;
      for (const SongCheck &r : checks) {
         packets += r.packets;
         rng_bad += r.rng_mismatch;
         samples += r.samples;
         differing += r.differing;
         max_abs = std::max(max_abs, r.max_abs);
         ref_errors += r.ref_error != 0;
         exact_songs += r.differing == 0;
         snr.push_back(snr_db(r));
      }
      std::sort(snr.begin(), snr.end());
      printf("{\"libopus\": {\"version\": \"%s\", \"threads\": %d, \"wall_s\": %.2f, \"cpu_s\": %.2f, \"cpu_s_per_song\": %.4f, "
             "\"note\": \"wall includes the comparison and any dump\"}}\n",
             opus_get_version_string(), threads, ref_wall, ref_cpu, checks.empty() ? 0.0 : ref_cpu / checks.size());
      printf("{\"check\": {\"songs\": %zu, \"packets\": %llu, \"final_range_mismatches\": %llu, \"libopus_errors\": %d", checks.size(),
             (unsigned long long)packets, (unsigned long long)rng_bad, ref_errors);
      if (!stage1_only && !checks.empty())
         printf(", \"samples\": %lld, \"differing_samples\": %lld, \"differing_pct\": %.6f, \"bit_exact_songs\": %d, "
                "\"max_abs_diff\": %.3e, \"snr_db_min\": %.1f, \"snr_db_median\": %.1f",
                (long long)samples, (long long)differing, samples ? 100.0 * differing / samples : 0.0, exact_songs, max_abs,
                snr.front(), snr[snr.size() / 2]);
      printf("}}\n");
   }
   return 0;
}
