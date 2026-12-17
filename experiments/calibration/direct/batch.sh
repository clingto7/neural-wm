#!/bin/sh
set -eu
py=${PYTHON:-python3}
base=$1
root=$2
mkdir "$root/motion"
for name in translation still pair impulse bent; do
    src="$base/$name"
    if [ "$name" = translation ]; then src="$root/cases/$name"; fi
    "$py" -Bu motion.py "$src/multi.npz" "$src/view0.npz" "$root/motion/$name"
done
