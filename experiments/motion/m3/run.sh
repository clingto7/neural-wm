#!/bin/sh
# From repository root: sh experiments/motion/m3/run.sh
set -eu
cd "$(dirname "$0")"
out=$(mktemp -d "$HOME/Documents/tmp/motion-m3.XXXXXX")
echo "$out"
py="$HOME/Documents/tmp/wm4c/mj/bin/python"
python3 -B example.py > "$out/example.log"
"$py" -Bu scene.py "$out" > "$out/scene.log"
"$py" -Bu check.py "$out" > "$out/check.log"
python3 -Bu learn.py "$out" > "$out/learn.log"
python3 -Bu stream.py "$out" > "$out/stream.log"
shasum -a 256 ./*.py run.sh ../../calibration/spin_probe.py "$out"/*.npz > "$out/versions.log"
