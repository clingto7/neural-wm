#!/bin/sh
# From repository root: sh experiments/motion/m2/run.sh
set -eu
cd "$(dirname "$0")"
base=$(mktemp -d "$HOME/Documents/tmp/motion-m2.XXXXXX")
out="$base/results"
echo "$out"
python3 -Bu learn.py "$out" > "$base/train.log"
mv "$base/train.log" "$out/"
python3 -Bu evaluate.py "$out" > "$out/test.log"
python3 -Bu stress.py "$out" > "$out/stress.log"
python3 -Bu gate.py "$out" > "$out/gate.log"
python3 -Bu repeat.py "$out" > "$out/repeat.log"
python3 -B check.py "$out"
python3 -B -c 'import sys,torch; print(sys.version, torch.__version__)' > "$out/versions.log"
shasum -a 256 ./*.py run.sh >> "$out/versions.log"
