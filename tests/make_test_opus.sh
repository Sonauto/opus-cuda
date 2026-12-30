#!/bin/bash
# Synthetic music-like test signals (plucked harmonic chords, noise-burst drums, a sweep, a silent gap), encoded with libopus
# in several configurations: the inputs of tests/run_tests.sh. Nothing is committed; every file is made at test time.
set -euo pipefail
OUT=${1:-build/test}
mkdir -p "$OUT"
SRC="$OUT/src.wav"
ffmpeg -v error -y -filter_complex "
aevalsrc='0.22*sin(2*PI*220*t)*exp(-4*mod(t,0.5))+0.12*sin(2*PI*440*t)*exp(-5*mod(t,0.5))+0.1*sin(2*PI*660.3*t)*exp(-6*mod(t,0.5))+0.18*sin(2*PI*(329.6+2*sin(2*PI*5*t))*t)*exp(-2*mod(t+0.25,1))|0.2*sin(2*PI*277.2*t)*exp(-4*mod(t+0.1,0.5))+0.12*sin(2*PI*554.4*t)*exp(-5*mod(t+0.1,0.5))+0.15*sin(2*PI*164.8*t)':s=48000:d=40[ton];
anoisesrc=color=white:amplitude=0.5:seed=7:sample_rate=48000:duration=40,volume='if(lt(mod(t,0.25),0.012),1,0)*(0.4+0.6*lt(mod(t,1),0.25))':eval=frame,highpass=f=2000,pan=stereo|c0=c0|c1=0.6*c0[hat];
anoisesrc=color=brown:amplitude=0.8:seed=3:sample_rate=48000:duration=40,volume='if(lt(mod(t,1),0.08),exp(-30*mod(t,1)),0)':eval=frame,lowpass=f=200,pan=stereo|c0=c0|c1=c0[kick];
aevalsrc='0.1*sin(2*PI*(200+900*t)*t)*between(t,20,26)|0.1*sin(2*PI*(300+700*t)*t)*between(t,21,27)':s=48000:d=40[swp];
anoisesrc=color=pink:amplitude=0.05:seed=11:sample_rate=48000:duration=40,pan=stereo|c0=c0|c1=0.3*c0[bed];
[ton][hat][kick][swp][bed]amix=inputs=5,volume='if(between(t,30,31.5),0,5)':eval=frame[o]" -map "[o]" -c:a pcm_s24le "$SRC"
enc() { ffmpeg -v error -y -i "$SRC" -c:a libopus "${@:2}" "$OUT/$1.opus"; }
enc st96  -b:a 96k
enc st128 -b:a 128k
enc st64  -b:a 64k
enc st32  -b:a 32k
enc st256 -b:a 256k
enc cbr96 -b:a 96k -vbr off
enc fd10  -b:a 96k -frame_duration 10
enc fd5   -b:a 128k -frame_duration 5
enc fd2p5 -b:a 160k -frame_duration 2.5
enc mono64 -b:a 64k -ac 1
enc lowdelay -b:a 96k -application lowdelay
enc st16ld -b:a 16k -application lowdelay                 # libopus codes mono frames in the stereo stream
enc mono2p5 -b:a 96k -ac 1 -frame_duration 2.5            # decode programs too large for their frames: parsed again
ls -l "$OUT"/*.opus | awk '{print $5, $9}'
