#!/bin/sh
set -eu
cd "$(dirname "$0")"
base=${1:?absolute path to motion-b-v1/data}
out=${2:?new absolute directory}
case "$out" in /*) ;; *) exit 2 ;; esac
case "$base" in /*) ;; *) exit 2 ;; esac
test -f "$base/pair/multi.npz"
mkdir "$out"
py=${PYTHON:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WM_SPLAT="$out/splat.dylib"
export PYTHONPATH="$PWD/../direct"
clang++ -O3 -std=c++17 -dynamiclib ../direct/splat.cpp -o "$WM_SPLAT"
"$py" -Bu cases.py "$out/cases"
"$py" -Bu support.py "$out/cases"
for task in evidence rigid resolution controls; do
    "$py" -Bu "$task.py" "$base" "$out"
done
sh fresh.sh "$py" "$out"
for kind in rigid fine wide static fresh; do
    "$py" -Bu score.py "$base" "$out" "$kind"
done
for kind in early relative; do
    sh order.sh "$py" "$base" "$out" "$kind"
done
"$py" -Bu diagnose.py "$out"
"$py" -Bu check.py "$base" "$out"
