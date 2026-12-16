#!/bin/sh
# sh experiments/motion/m7/run.sh from repository root
set -eu
cd "$(dirname "$0")"
py="$HOME/Documents/tmp/wm4c/mj/bin/python"
out=$(mktemp -d "$HOME/Documents/tmp/motion-m7.XXXXXX")
echo "$out"
for name in experiment7 stats7 duration7 robust7 check7; do
    "$py" -Bu "$name.py" "$out" > "$out/$name.log"
done
shasum -a 256 ./*.py run.sh > "$out/versions.log"
