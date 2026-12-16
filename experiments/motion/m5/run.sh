#!/bin/sh
# From repository root: sh experiments/motion/m5/run.sh [path/to/M4/models.pt]
set -eu
cd "$(dirname "$0")"
py="$HOME/Documents/tmp/wm4c/mj/bin/python"
out=$(mktemp -d "$HOME/Documents/tmp/motion-m5.XXXXXX")
echo "$out"
m4=${1:-"$HOME/Documents/tmp/motion-m4.6YAWCr/models.pt"}
if [ ! -f "$m4" ]; then
    echo "Missing M4 checkpoint. Recreate with sh experiments/motion/m4/run.sh, pass models.pt." >&2
    exit 1
fi
"$py" -Bu experiment.py "$out" > "$out/train.log"
"$py" -Bu calibrate.py "$out" "$m4" > "$out/fit.log"
"$py" -Bu evaluate.py "$out" > "$out/score.log"
"$py" -Bu check.py "$out" > "$out/check.log"
"$py" -Bu noise.py "$out" > "$out/noise.log"
"$py" -Bu align.py "$out" > "$out/align.log"
shasum -a 256 ./*.py run.sh ../m4/bank.py ../m4/policy.py ../m3/scene.py ../../calibration/spin_probe.py "$m4" > "$out/versions.log"
