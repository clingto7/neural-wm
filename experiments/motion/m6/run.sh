#!/bin/sh
# sh experiments/motion/m6/run.sh from repo root
set -eu
cd "$(dirname "$0")"
py="$HOME/Documents/tmp/wm4c/mj/bin/python"
out=$(mktemp -d "$HOME/Documents/tmp/motion-m6.XXXXXX")
echo "$out"
for step in worlds attribution teach learn_m6 replay evaluate_m6 staged check; do
    "$py" -Bu "$step.py" "$out" > "$out/$step.log"
done
shasum -a 256 ./*.py run.sh ../m5/experiment.py ../m4/bank.py ../m3/scene.py ../../calibration/spin_probe.py > "$out/versions.log"
