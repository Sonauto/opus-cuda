"""Batch Opus decoding on a CUDA GPU, as torch tensors.

    import opus_cuda
    out = opus_cuda.decode([open(p, "rb").read() for p in paths])
    out.audio      # float32 [files, 2, samples] on the GPU, 48 kHz, zero past each file's length
    out.lengths    # int64 [files]: samples per channel, as a decode through FFmpeg (PyAV) outputs them
    out.channels   # int64 [files]: channels in each stream's header (a mono file fills both output channels)
    out.status     # int64 [files]: 0, or the OPUS_CUDA_* bits that say why the file was not decoded

The work splits so a pipeline can overlap it: Batch(files) demuxes on the CPU's threads (it releases the GIL, so it can
run in a thread while the GPU is busy); Batch.upload() copies the batch's inputs to the device on a copy stream of their
own, so the next batch's copy runs beside the current batch's decode; Batch.decode() runs the GPU stages (uploading
first if upload() was not called). decode(files) does all three.

All device memory comes from torch's allocator: the audio tensor is a view of one allocation the library fills in place,
and the library's scratch is another torch allocation, freed when decode() returns. Before allocating, decode() checks
the batch against the free device memory and raises MemoryError rather than let the driver spill into system memory
(which some platforms do silently).

The shared library is build/libopuscuda.so of this repository (`make lib`), or the path in OPUS_CUDA_LIB."""
import ctypes
import os
from typing import NamedTuple, Optional, Sequence

import numpy as np
import torch

NOT_OGG_OPUS, CHANNELS, NOT_CELT, DTX, BAD_PACKET, OGG, EMPTY, STEREO_IN_MONO = 1, 2, 4, 8, 16, 32, 64, 128
STAGES = ("upload", "parse", "energy", "bands", "imdct", "tdac", "comb", "deemph_state", "deemph", "clear_rows")

_lib = None


def _load():
    global _lib
    if _lib is None:
        path = os.environ.get("OPUS_CUDA_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build",
                                                              "libopuscuda.so")
        lib = ctypes.CDLL(path)
        vp, i32, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        lib.opus_cuda_batch_create.restype = vp
        lib.opus_cuda_batch_create.argtypes = [ctypes.POINTER(vp), ctypes.POINTER(ctypes.c_uint64), i32]
        lib.opus_cuda_batch_free.restype = None
        lib.opus_cuda_batch_free.argtypes = [vp]
        lib.opus_cuda_batch_pin.restype = i32
        lib.opus_cuda_batch_pin.argtypes = [vp]
        lib.opus_cuda_batch_layout.restype = i32
        lib.opus_cuda_batch_layout.argtypes = [vp, i32]
        lib.opus_cuda_batch_mode.restype = i32
        lib.opus_cuda_batch_mode.argtypes = [vp, i32]
        lib.opus_cuda_batch_output_offset.restype = i64
        lib.opus_cuda_batch_output_offset.argtypes = [vp, i32, i32]
        lib.opus_cuda_batch_files.restype = i32
        lib.opus_cuda_batch_files.argtypes = [vp]
        for name in ("status", "channels"):
            f = getattr(lib, "opus_cuda_batch_" + name)
            f.restype, f.argtypes = i32, [vp, i32]
        lib.opus_cuda_batch_length.restype = i64
        lib.opus_cuda_batch_length.argtypes = [vp, i32]
        for name in ("frames", "row_samples", "offset", "floats", "scratch_bytes"):
            f = getattr(lib, "opus_cuda_batch_" + name)
            f.restype, f.argtypes = i64, [vp]
        lib.opus_cuda_batch_input_bytes.restype = i64
        lib.opus_cuda_batch_input_bytes.argtypes = [vp]
        lib.opus_cuda_batch_upload.restype = i32
        lib.opus_cuda_batch_upload.argtypes = [vp, i32, vp, vp]
        lib.opus_cuda_batch_decode.restype = i32
        lib.opus_cuda_batch_decode.argtypes = [vp, i32, vp, vp, vp, ctypes.POINTER(ctypes.c_double)]
        lib.opus_cuda_last_error.restype = ctypes.c_char_p
        lib.opus_cuda_last_error.argtypes = []
        _lib = lib
    return _lib


class Decoded(NamedTuple):
    audio: torch.Tensor                  # rows: [n, 2, row]; ragged: the flat output buffer, channels at `offsets`
    lengths: torch.Tensor
    channels: torch.Tensor
    status: torch.Tensor
    frames: int
    stage_seconds: Optional[dict]
    offsets: Optional[torch.Tensor] = None   # ragged: [n, 2] int64, the first output sample of each channel (-1: not decoded)


class UnsupportedStream(ValueError):
    pass


_copy_streams = {}

def _units(n: int) -> int:
    """n rounded up to a whole number of units: a power of two, at least 64 Mi, at most a sixteenth of n. Device
    buffers come in these sizes, so that torch's caching allocator can hand the next batch, usually of a similar size, the
    block the last one freed: without it each slightly larger batch takes a new block while the old one stays cached (and
    on drivers that let device memory spill into system memory, WDDM as under WSL, the cache grows past the device)."""
    unit = 64 << 20
    while unit * 16 <= n:
        unit *= 2
    return max(unit, (n + unit - 1) // unit * unit)


def copy_stream(device="cuda") -> torch.cuda.Stream:
    """The stream Batch.upload() copies on by default: one per device, kept for the process."""
    d = torch.device(device)
    index = d.index if d.index is not None else torch.cuda.current_device()
    if index not in _copy_streams:
        _copy_streams[index] = torch.cuda.Stream(device=index)
    return _copy_streams[index]


def free_device_bytes(device) -> int:
    """Bytes a new torch allocation can take without the driver going past the device's memory: what the driver reports
    free, plus what torch holds cached but unused."""
    index = torch.device(device).index if torch.device(device).index is not None else torch.cuda.current_device()
    free, _ = torch.cuda.mem_get_info(index)
    return free + torch.cuda.memory_reserved(index) - torch.cuda.memory_allocated(index)


class Batch:
    """Ogg Opus files (bytes-like objects), demuxed on the CPU and ready to decode."""

    def __init__(self, files: Sequence, pin: bool = False, ragged: bool = False):
        """pin: pack the batch's inputs into page-locked memory (from a pool the library reuses), so that the upload is
        one asynchronous copy that does not block this thread; needed for the upload to overlap other work.
        ragged: pack the songs one after another (device memory = the sum of their lengths) instead of rows of the longest;
        decode() then returns the flat buffer and per-channel offsets."""
        lib = _load()
        self._lib = lib
        n = len(files)
        views = [np.frombuffer(f, dtype=np.uint8) for f in files]      # no copy; the buffers only need to live through this
        ptrs = (ctypes.c_void_p * n)(*[v.ctypes.data for v in views])
        sizes = (ctypes.c_uint64 * n)(*[v.size for v in views])
        self._h = lib.opus_cuda_batch_create(ptrs, sizes, n)
        if not self._h:
            raise RuntimeError(lib.opus_cuda_last_error().decode())
        if ragged and lib.opus_cuda_batch_layout(self._h, 1) != 0:
            msg = lib.opus_cuda_last_error().decode()
            self.close()
            raise RuntimeError(msg)
        self.ragged = ragged
        if pin and lib.opus_cuda_batch_pin(self._h) != 0:
            msg = lib.opus_cuda_last_error().decode()
            self.close()
            raise RuntimeError(msg)
        self.files = n
        self.status = torch.tensor([lib.opus_cuda_batch_status(self._h, i) for i in range(n)], dtype=torch.int64)
        self.lengths = torch.tensor([lib.opus_cuda_batch_length(self._h, i) for i in range(n)], dtype=torch.int64)
        self.channels = torch.tensor([lib.opus_cuda_batch_channels(self._h, i) for i in range(n)], dtype=torch.int64)
        self.frames = lib.opus_cuda_batch_frames(self._h)
        self.row_samples = lib.opus_cuda_batch_row_samples(self._h)
        self.output_floats = lib.opus_cuda_batch_floats(self._h)
        self.scratch_bytes = lib.opus_cuda_batch_scratch_bytes(self._h)
        self.input_bytes = lib.opus_cuda_batch_input_bytes(self._h)
        self._inputs = None          # the device copy of the inputs, from upload() until a decode uses it
        self._offset = lib.opus_cuda_batch_offset(self._h)
        self.offsets = torch.tensor([[lib.opus_cuda_batch_output_offset(self._h, i, c) for c in (0, 1)] for i in range(n)],
                                    dtype=torch.int64)

    @property
    def device_bytes(self) -> int:
        """Device memory upload() and decode() take: the output, which the caller keeps, and the inputs and the scratch,
        which decode() frees (each rounded up to the allocation unit)."""
        return (4 * _units(self.output_floats) + _units(self.scratch_bytes)
                + _units(self.input_bytes))

    def upload(self, device="cuda", stream: Optional[torch.cuda.Stream] = None, poison: bool = False) -> None:
        """Copy the batch's inputs to the device: enqueued on `stream` (default: copy_stream(device)), not waited for.
        The next decode() waits for the copy on its own stream, and uses it up. With a batch made with pin=True the copy
        does not block this thread, so the next batch's upload can run while the device decodes the current one.
        poison: fill the device buffer with 0xFF bytes before the copy (see decode)."""
        if self._h is None:
            raise RuntimeError("batch already freed")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("opus_cuda decodes on a CUDA device")
        index = device.index if device.index is not None else torch.cuda.current_device()
        dev = torch.device("cuda", index)
        if stream is None:
            stream = copy_stream(dev)
        with torch.cuda.stream(stream):
            inputs = torch.empty(_units(self.input_bytes), dtype=torch.uint8, device=dev)
            if poison:
                inputs.fill_(0xFF)
        if self._lib.opus_cuda_batch_upload(self._h, index, inputs.data_ptr(), stream.cuda_stream) != 0:
            raise RuntimeError(self._lib.opus_cuda_last_error().decode())
        self._inputs = (inputs, stream, index)

    def decode(self, device="cuda", strict: bool = True, timings: bool = False, headroom: int = 512 << 20,
               poison: bool = False, fast: bool = False) -> Decoded:
        """strict: raise UnsupportedStream if any file cannot be decoded (SILK or hybrid packets, DTX frames, more than two
        channels, damaged Ogg). With strict=False such files come back with length 0, an all-zero row and a non-zero
        status, for the caller to decode another way.
        timings: synchronise after every stage and return the seconds each took.
        headroom: device memory to leave free; MemoryError if the batch does not fit with it.
        poison: fill the output and the scratch with NaN bytes first, and the inputs' device buffer too when decode()
        uploads them itself (a test that nothing reads what it did not write).
        fast: fast mode, equal to libopus up to float rounding instead of bit for bit (see opus_cuda_batch_mode).
        The work goes on torch's current stream for the device and is not waited for: the returned audio is ready for
        anything that runs after it on that stream (or after a synchronisation)."""
        if self._h is None:
            raise RuntimeError("batch already freed")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("opus_cuda decodes on a CUDA device")
        index = device.index if device.index is not None else torch.cuda.current_device()
        if strict and bool(self.status.any()):
            bad = {i: int(s) for i, s in enumerate(self.status.tolist()) if s}
            raise UnsupportedStream(f"files that this decoder does not decode (index: status bits): {bad}")
        uploaded = self._inputs is not None and self._inputs[2] == index
        need = self.device_bytes - (_units(self.input_bytes) if uploaded else 0)
        avail = free_device_bytes(index)
        if need + headroom > avail:
            raise MemoryError(f"batch needs {need / 1e9:.2f} GB of device memory plus {headroom / 1e9:.2f} GB "
                              f"headroom, {avail / 1e9:.2f} GB is free: decode fewer or shorter files at a time")
        dev = torch.device("cuda", index)
        current = torch.cuda.current_stream(dev)
        if not uploaded:
            self.upload(dev, current, poison=poison)
        inputs, upload_stream, _ = self._inputs
        if upload_stream != current:
            inputs.record_stream(current)     # freed below, but not reused before this stream has run the decode
        buf = torch.empty(_units(self.output_floats), dtype=torch.float32, device=dev)[:self.output_floats]
        scratch = torch.empty(_units(self.scratch_bytes), dtype=torch.uint8, device=dev)
        if poison:
            buf.fill_(float("nan"))
            scratch.fill_(0xFF)
        seconds = (ctypes.c_double * len(STAGES))() if timings else None
        self._lib.opus_cuda_batch_mode(self._h, 1 if fast else 0)
        rc = self._lib.opus_cuda_batch_decode(self._h, index, buf.data_ptr(), scratch.data_ptr(), current.cuda_stream,
                                              seconds)
        self._inputs = None               # the decode used the upload up
        del scratch, inputs               # reused only by later work on this stream, after the decode
        if rc != 0:
            raise RuntimeError(self._lib.opus_cuda_last_error().decode())
        if self.ragged:
            return Decoded(buf, self.lengths, self.channels, self.status, self.frames,
                           dict(zip(STAGES, seconds)) if timings else None, self.offsets)
        n, row = self.files, self.row_samples
        audio = buf[self._offset:self._offset + 2 * n * row].view(n, 2, row)
        return Decoded(audio, self.lengths, self.channels, self.status, self.frames,
                       dict(zip(STAGES, seconds)) if timings else None)

    def close(self):
        if self._h is not None:
            self._lib.opus_cuda_batch_free(self._h)
            self._h = None

    def __del__(self):
        self.close()


def decode(files: Sequence, device="cuda", strict: bool = True, timings: bool = False, poison: bool = False,
           fast: bool = False) -> Decoded:
    """Batch(files).decode(...): demux and decode in one call."""
    b = Batch(files)
    try:
        return b.decode(device, strict=strict, timings=timings, poison=poison, fast=fast)
    finally:
        b.close()
