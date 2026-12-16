#!/bin/sh
set -eu
cd "$(dirname "$0")"
py=${PYTHON:-python3}
out=${1:?pass a new absolute output directory}
case "$out" in /*) ;; *) echo "Use an absolute output path" >&2; exit 2 ;; esac
"$py" -B capture.py "$out"
"$py" -B seed.py "$out/single.npz" "$out/static/0.npz"
"$py" -B seed.py "$out/multi.npz" "$out"/static/*.npz
"$py" -B check.py "$out"
