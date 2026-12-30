"""Check the torch binding against PyAV's libopus decode: output lengths must be equal, and samples must agree.

    python3 tests/test_torch.py build/test/*.opus
    python3 tests/test_torch.py --tar files.tar --songs 64 [--skip 0] [--batch-gb 8]

PyAV decodes each file the usual way (demux, a libopus decoder, float output), which applies the stream's pre-skip
and the end trim. Needs torch with CUDA, PyAV (`av`, built with libopus) and build/libopuscuda.so (`make lib`).
Prints one JSON line per batch and a summary; exits non-zero on a length mismatch or an SNR below --min-snr."""
import argparse, io, json, os, sys, tarfile, time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import opus_cuda


def pyav_decode(blob):
    """Ogg Opus -> float32 [channels, samples] through libopus (FFmpeg's wrapper), pre-skip and end trim applied."""
    import av
    out = []
    with av.open(io.BytesIO(blob)) as c:
        st = c.streams.audio[0]
        ctx = av.CodecContext.create("libopus", "r")
        ctx.extradata = st.codec_context.extradata
        ctx.options = {"request_sample_fmt": "flt"}
        for p in c.demux(st):
            for fr in ([] if p.size == 0 else ctx.decode(p)):
                out.append(fr.to_ndarray().reshape(-1, len(fr.layout.channels)).T)
        for fr in ctx.decode(None):
            out.append(fr.to_ndarray().reshape(-1, len(fr.layout.channels)).T)
    return np.concatenate(out, 1)


def ogg_members(path, skip, count):
    with open(path, "rb") as f, tarfile.open(fileobj=f, mode="r|") as t:
        seen = 0
        for m in t:
            if not m.isfile():
                continue
            blob = t.extractfile(m).read()
            if blob[:4] != b"OggS":
                continue
            seen += 1
            if seen <= skip:
                continue
            yield m.name, blob
            if seen - skip >= count:
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--tar")
    ap.add_argument("--songs", type=int, default=64)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--batch-gb", type=float, default=8.0, help="output budget per batch")
    ap.add_argument("--min-snr", type=float, default=120.0)
    ap.add_argument("--poison", action="store_true", help="decode into NaN-filled output and scratch")
    ap.add_argument("--ragged", action="store_true", help="the ragged output layout (songs packed one after another)")
    ap.add_argument("--fast", action="store_true", help="fast mode (equal to libopus up to float rounding)")
    a = ap.parse_args()
    items = [(p, open(p, "rb").read()) for p in a.files]
    if a.tar:
        items += list(ogg_members(a.tar, a.skip, a.songs))
    budget = a.batch_gb * 1e9 / 4

    batches, cur, longest = [], [], 0
    for name, blob in items:        # batch by the padded size of the output: files x 2 x longest row
        est = len(blob) * 8 // 96000 * 48000 * 12 // 10       # a guess at the length from the size, with slack
        if cur and (len(cur) + 1) * 2 * max(longest, est) > budget:
            batches.append(cur)
            cur, longest = [], 0
        cur.append((name, blob))
        longest = max(longest, est)
    if cur:
        batches.append(cur)

    total = dict(files=0, unsupported=0, length_mismatch=0, differing_files=0, samples=0, differing_samples=0)
    snrs, max_abs, decode_s = [], 0.0, 0.0
    for batch in batches:
        blobs = [b for _, b in batch]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        b = opus_cuda.Batch(blobs, ragged=a.ragged)
        out = b.decode(strict=False, poison=a.poison, fast=a.fast)
        b.close()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        decode_s += dt
        for i, (name, blob) in enumerate(batch):
            total["files"] += 1
            if int(out.status[i]):
                total["unsupported"] += 1
                continue
            ref = pyav_decode(blob)
            n = int(out.lengths[i])
            if ref.shape[1] != n:
                total["length_mismatch"] += 1
                print(json.dumps(dict(length_mismatch=name, ours=n, pyav=int(ref.shape[1]))), flush=True)
                continue
            if a.ragged:
                o = out.offsets[i].tolist()
                rows = torch.stack([out.audio[o[c]:o[c] + n] for c in range(2)])
                if ref.shape[0] == 1 and o[0] != o[1]:
                    raise SystemExit(f"{name}: mono file, but its two channel offsets differ")
            else:
                rows = out.audio[i]
                if bool(rows[:, n:].any()):
                    raise SystemExit(f"{name}: non-zero samples past the file's length")
            ours = rows[:ref.shape[0] if ref.shape[0] == 2 else 1, :n].cpu().numpy()
            if ref.shape[0] == 1 and not torch.equal(rows[0, :n], rows[1, :n]):
                raise SystemExit(f"{name}: mono file, but the two output channels differ")
            if bool(rows[:, :n].isnan().any()):
                raise SystemExit(f"{name}: NaN in the output")
            d = ours.astype(np.float64) - ref.astype(np.float64)
            nd = int(np.count_nonzero(d))
            total["samples"] += d.size
            total["differing_samples"] += nd
            total["differing_files"] += int(nd > 0)
            if nd:
                max_abs = max(max_abs, float(np.abs(d).max()))
                snrs.append(10 * np.log10(float((ref.astype(np.float64) ** 2).sum()) / float((d ** 2).sum())))
            else:
                snrs.append(999.0)
        print(json.dumps(dict(batch_files=len(batch), frames=out.frames, decode_s=round(dt, 4),
                              audio_shape=list(out.audio.shape))), flush=True)
        del out
    snrs = [float(x) for x in snrs]
    ok = bool(total["length_mismatch"] == 0 and (not snrs or min(snrs) >= a.min_snr))
    print(json.dumps(dict(summary=total, max_abs_diff=max_abs, snr_db_min=round(min(snrs), 1) if snrs else None,
                          snr_db_median=round(float(np.median(snrs)), 1) if snrs else None, decode_s=round(decode_s, 3),
                          ok=ok)))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
