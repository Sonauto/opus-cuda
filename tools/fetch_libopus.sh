#!/bin/sh
# Download the libopus 1.6.1 release tarball into third_party/ (not committed), verify it, and unpack it.
# It is the source the decoder was ported from, the input of tools/gen_tables.py, and the reference the tests compare with.
set -eu
cd "$(dirname "$0")/.."
mkdir -p third_party
cd third_party
SHA=6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1
[ -f opus-1.6.1.tar.gz ] || curl -sSL -o opus-1.6.1.tar.gz https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz
if command -v sha256sum >/dev/null 2>&1; then GOT=$(sha256sum opus-1.6.1.tar.gz | cut -d' ' -f1); else GOT=$(shasum -a 256 opus-1.6.1.tar.gz | cut -d' ' -f1); fi
[ "$GOT" = "$SHA" ] || { echo "opus-1.6.1.tar.gz: sha256 $GOT, expected $SHA" >&2; exit 1; }
[ -d opus-1.6.1 ] || tar -xzf opus-1.6.1.tar.gz
echo "third_party/opus-1.6.1 ready"
