#!/bin/sh
set -eu
cd "$(dirname "$0")"
base=${1:?absolute path to motion-b-v1/data}
out=${2:?new absolute output directory}
case "$out" in /*) ;; *) exit 2 ;; esac
case "$base" in /*) ;; *) exit 2 ;; esac
test -f "$base/impulse/multi.npz"
mkdir "$out"
py=${PYTHON:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WM_SPLAT="$out/splat.dylib"
clang++ -O3 -std=c++17 -dynamiclib splat.cpp -o "$WM_SPLAT"
"$py" -Bu probe.py
"$py" -Bu fixture6.py "$out/cases"
"$py" -Bu calibrate.py "$base" "$out/control"
PYTHON="$py" sh batch.sh "$base" "$out"
"$py" -Bu evaluate.py "$base" "$out"
"$py" -Bu replay.py "$base" "$out"
