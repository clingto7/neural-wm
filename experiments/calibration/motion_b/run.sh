#!/bin/sh
set -eu
cd "$(dirname "$0")"
py=${PYTHON:-python3}
out=${1:?pass new absolute run directory}
case "$out" in /*) ;; *) exit 2 ;; esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
mkdir "$out"
"$py" -B fixture.py "$out/data"
mkdir "$out/fit"
for scene in velocity impulse still bent pair crossing; do
    d="$out/data/$scene"
    "$py" -B motion.py "$d/mono.npz" "$out/fit/track-$scene-mono.npz" "$d/view0.npz"
    "$py" -B motion.py "$d/multi.npz" "$out/fit/track-$scene-onecam.npz" "$d/view0.npz"
    "$py" -B motion.py "$d/multi.npz" "$out/fit/track-$scene-multi.npz" "$d"/view*.npz
done
"$py" -B dynamics.py "$out/data" "$out/fit"
"$py" -B score.py "$out/data" "$out/fit"
"$py" -B check.py "$out"
