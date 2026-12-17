#!/bin/sh
set -eu
cd "$(dirname "$0")"
py=${PYTHON:-python3}
out=${1:?new absolute output directory}
base=${2:?absolute motion-b-v1 directory with data and fit}
case "$out" in /*) ;; *) exit 2 ;; esac
case "$base" in /*) ;; *) exit 2 ;; esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
mkdir "$out"
"$py" -B controls.py "$base/data" "$out/controls"
"$py" -B challenge.py "$out/controls"
mkdir "$out/baseline"
for scene in left right late touchA touchB split; do
    d="$out/controls/$scene"
    "$py" -B ../motion_b/motion.py "$d/multi.npz" "$out/baseline/$scene.npz" "$d/view0.npz"
done
"$py" -B batch.py "$base/data" "$out/controls" "$out/fits"
"$py" -B temporal.py "$base/data" "$out"
"$py" -B compose.py "$out"
"$py" -B evaluate.py "$base" "$out"
"$py" -B check.py "$out"
"$py" -B verify.py "$out"
