# opus-cuda build.
#
#   make cpu          build/opg_bench_cpu   the stages on CPU threads + the libopus reference (any C++17 compiler)
#   make cuda         build/opg_bench       the same harness with the CUDA kernels (nvcc)
#   make test         encode synthetic test files and check the CPU build against libopus
#   make test-cuda    the same checks with the CUDA build
#   make lib          build/libopuscuda.so  the decoder as a shared library (C interface in src/opus_cuda.h; the torch
#                                           binding python/opus_cuda.py loads it)
#   make tables       regenerate src/opg_tables.h from third_party/opus-1.6.1
#
# The reference decoder is libopus 1.6.1: either a system install found by pkg-config, or
#   tools/build_libopus.sh && make ... OPUS_PREFIX=third_party/libopus
#
# Floating-point contraction is off on both sides (-ffp-contract=off, --fmad=false). With it off the decoder performs
# the same IEEE operations as an x86-64 libopus build and its output is bit-identical to that build's.

CXX ?= c++
NVCC ?= nvcc
PYTHON ?= python3
CUDA_ARCH ?=
CXXFLAGS ?= -O3 -std=c++17 -ffp-contract=off
NVCCFLAGS ?= -O3 -std=c++17 --fmad=false -Xcompiler -O3,-ffp-contract=off $(CUDA_ARCH)

ifdef OPUS_PREFIX
OPUS_CFLAGS := -I$(OPUS_PREFIX)/include/opus
OPUS_LIBS := $(OPUS_PREFIX)/lib/libopus.a -lm
else
OPUS_CFLAGS ?= $(shell pkg-config --cflags opus)
OPUS_LIBS ?= $(shell pkg-config --libs opus)
endif

HEADERS := $(wildcard src/*.h)

.PHONY: cpu cuda lib test test-cuda tables clean

cpu: build/opg_bench_cpu
cuda: build/opg_bench
lib: build/libopuscuda.so

build/libopuscuda.so: src/opus_cuda.cu $(HEADERS) Makefile
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fPIC -shared -Isrc src/opus_cuda.cu -lpthread -o $@

build/opg_bench_cpu: bench/opg_bench.cu $(HEADERS) Makefile
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Wno-unused-command-line-argument -Isrc $(OPUS_CFLAGS) -x c++ bench/opg_bench.cu -x none $(OPUS_LIBS) -lpthread -o $@

build/opg_bench: bench/opg_bench.cu $(HEADERS) Makefile
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -Isrc $(OPUS_CFLAGS) bench/opg_bench.cu $(OPUS_LIBS) -lpthread -o $@

test: build/opg_bench_cpu
	tests/run_tests.sh build/opg_bench_cpu --cpu

test-cuda: build/opg_bench
	tests/run_tests.sh build/opg_bench

tables:
	$(PYTHON) tools/gen_tables.py third_party/opus-1.6.1 src/opg_tables.h

clean:
	rm -rf build
