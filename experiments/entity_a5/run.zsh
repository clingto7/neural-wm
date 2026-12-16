#!/bin/zsh
# Run from experiments/entity_a5. Use a fresh output directory. Blender 5.2.2
# with local interactive-gs 4b8a467. No remote or GPU dependencies.
set -eu
out=${1:?output directory}
assets=$HOME/ws/interactive-gs
blender=/Applications/Blender.app/Contents/MacOS/Blender
py=$HOME/Documents/tmp/wm4c/mj/bin/python
mkdir -p "$out"
for mode in open solid; do
    opts=()
    last=15
    if [[ $mode == solid ]]; then opts=(--solid); last=3; fi
    "$blender" -b --factory-startup -t 5 --python-exit-code 1 -P capture.py -- "${opts[@]}" --static "$assets" "$out"
    for ((i=0;i<=last;i++)); do
        "$blender" -b --factory-startup -t 5 --python-exit-code 1 -P capture.py -- "${opts[@]}" --only "$i" "$assets" "$out"
    done
done
python3 -B prepare.py "$out"
"$py" -B experiment.py "$out"
"$py" -B check.py "$out"
python3 -B replay.py "$out"
# Post-hoc solver sensitivity only. This never updates the frozen model.
for i in 0 1 6 15; do
    "$blender" -b --factory-startup -t 5 --python-exit-code 1 -P capture.py -- --trace --fine --only "$i" "$assets" "$out" | grep TRACE
done > "$out/substeps.txt"
