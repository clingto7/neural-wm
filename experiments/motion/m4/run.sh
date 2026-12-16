#!/bin/sh
# sh experiments/motion/m4/run.sh on the local Mac
set -eu
cd "$(dirname "$0")"
out=$(mktemp -d "$HOME/Documents/tmp/motion-m4.XXXXXX")
echo "$out"
py="$HOME/Documents/tmp/wm4c/mj/bin/python"
"$py" -Bu bank.py "$out" > "$out/bank.log"
python3 -B policy.py "$out"
python3 -B check.py "$out" > "$out/check.log"
"$py" -Bu score.py "$out" > "$out/score.log"
"$py" -Bu impulse.py > "$out/impulse.log"
shasum -a 256 ./*.py run.sh ../m3/scene.py ../../calibration/spin_probe.py > "$out/versions.log"
python3 -B compare.py "$out" > "$out/compare.log"
