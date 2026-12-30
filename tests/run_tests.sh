#!/bin/sh
# Decode synthetic Opus files with the harness and compare with libopus, packet by packet and sample by sample.
#   tests/run_tests.sh <harness binary> [harness options, e.g. --cpu]
# Needs ffmpeg with the libopus encoder (to make the files) and python3 (to read the harness's JSON lines).
# Passes when, for every file: no final-range mismatch, no libopus error, and an SNR of at least 120 dB against libopus
# (an x86-64 build without FMA is expected to be bit-exact; other platforms differ in float rounding only).
# Every run fills the sample buffer with NaN first (--poison), so reading anything the decoder did not write fails.
# OPG_TEST_EXACT=1 also requires zero differing samples (pass --serial-deemph: the frame-parallel de-emphasis may differ
# in digital silence).
set -eu
BIN=$1
shift
DIR=${OPG_TEST_DIR:-build/test}
HERE=$(dirname "$0")
[ -f "$DIR/mono2p5.opus" ] || "$HERE/make_test_opus.sh" "$DIR" > /dev/null    # the last file it makes
fail=0
for f in "$DIR"/*.opus; do
   out=$("$BIN" "$f" --passes 1 --poison "$@")
   if printf '%s\n' "$out" | python3 -c '
import json, sys
name = sys.argv[1]
check = unsupported = None
for line in sys.stdin:
    if not line.startswith("{"):
        continue
    d = json.loads(line)
    check = d.get("check", check)
    if "survey" in d:
        unsupported = d["survey"]["unsupported_songs"]
if check is None:
    sys.exit(name + ": no check line")
if name.endswith("st32.opus"):
    # 32 kb/s stereo makes libopus emit hybrid packets: the file must be reported as unsupported, not decoded.
    ok = unsupported == 1 and check["songs"] == 0
    print("%-16s %s (hybrid packets: reported unsupported)" % (name.split("/")[-1], "ok  " if ok else "FAIL"))
else:
    ok = (check["songs"] == 1 and check["final_range_mismatches"] == 0 and check["libopus_errors"] == 0
          and check["snr_db_min"] >= 120.0 and (sys.argv[2] != "1" or check["differing_samples"] == 0))
    print("%-16s %s packets %d, final-range mismatches %d, differing samples %.4f%%, max |diff| %.3g, SNR %.1f dB" % (
        name.split("/")[-1], "ok  " if ok else "FAIL", check["packets"], check["final_range_mismatches"],
        check["differing_pct"], check["max_abs_diff"], check["snr_db_min"]))
sys.exit(0 if ok else 1)
' "$f" "${OPG_TEST_EXACT:-0}"; then :; else fail=1; fi
done
[ $fail -eq 0 ] && echo "all tests passed" || { echo "TESTS FAILED"; exit 1; }
