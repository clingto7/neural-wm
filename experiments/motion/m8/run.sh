#!/bin/sh
set -eu
cd "$(dirname "$0")"
out=$(mktemp -d "$HOME/Documents/tmp/motion-m8.XXXXXX")
echo "$out"
py="$HOME/Documents/tmp/wm4c/mj/bin/python"
"$py" -Bu experiment8.py "$out" > "$out/run.log"
shasum -a 256 ./*.py ../m7/scene7.py run.sh > "$out/versions.log"
"$py" -Bu check8.py "$out" > "$out/check.log"
