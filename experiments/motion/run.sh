#!/bin/sh
# M1 v1, macOS CPU. Spin v1 ball ID 3, frames 0..30 at 30 Hz.
# Only train.mp4 for fitting. score.py reads 3D poses after fits are frozen.
# Usage from repo root: sh experiments/motion/run.sh
set -eu
cd "$(dirname "$0")"
root="$HOME/Documents/tmp/wm4c"
py="$root/mj/bin/python"
out=$(mktemp -d "$HOME/Documents/tmp/motion-m1.XXXXXX")
echo "$out"
shasum -a 256 ./*.py ../calibration/spin_probe.py "$HOME/ws/interactive-gs/scene.py" "$root/spin/train.mp4" > "$out/versions.log"
"$py" -B -c 'import sys,jax,mujoco,numpy; print(sys.version,jax.__version__,mujoco.__version__,numpy.__version__)' >> "$out/versions.log"
run_probe() {
    log=$1
    shift
    /usr/bin/time -l "$py" -Bu "$@" > "$out/$log.log" 2> "$out/$log.time" || {
        cat "$out/$log.time" >&2
        exit 1
    }
}
run_probe fit motion.py
run_probe prefix motion.py --prefix
run_probe score score.py "$out/fit.log" "$out/prefix.log"
run_probe crossing crossing.py
run_probe control crossing.py --control
run_probe align alignment.py
