#!/bin/sh
# Build the reference libopus 1.6.1 (static, default float build) into third_party/libopus. The tests and the benchmark
# link it; a system libopus 1.6.1 (pkg-config opus) works as well.
set -eu
cd "$(dirname "$0")/.."
tools/fetch_libopus.sh
ROOT=$(pwd)
cd third_party/opus-1.6.1
./configure --disable-doc --disable-extra-programs --disable-shared --enable-static --with-pic --prefix="$ROOT/third_party/libopus" > "$ROOT/third_party/opus-configure.log" 2>&1
make -j8 > "$ROOT/third_party/opus-make.log" 2>&1
make install > "$ROOT/third_party/opus-install.log" 2>&1
echo "third_party/libopus ready"
