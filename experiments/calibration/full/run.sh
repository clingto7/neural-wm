#!/usr/bin/env bash
# Run from the assigned run directory. One visible GPU, no root overlay caches.
set -euo pipefail
base=$(cd ../.. && pwd)
here=$(cd "$(dirname "$0")" && pwd)
export TMPDIR="$base/cache/tmp" CUDA_VISIBLE_DEVICES=6 CUDA_HOME=/usr/local/cuda
export XDG_CACHE_HOME="$base/cache/xdg" TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/cuda" TRITON_CACHE_DIR="$base/cache/triton"
export PYTHONPATH="$base/deps/5f-jax:$base/deps/5f-extra:$PWD/asset"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=4 MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.0
export JAX_ENABLE_X64=True JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$base/cache/jax5f" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export XLA_FLAGS="--xla_gpu_cuda_data_dir=/usr/local/cuda"
py="$base/envs/pwm-first-round/bin/python"
case "$1" in
  all)
    if [[ ! -s outputs/joint.pt ]]; then bash "$here/run.sh" reconstruct; fi
    for stage in prepare train evaluate; do bash "$here/run.sh" "$stage"; done
    ;;
  reconstruct)
    test "$(find data/joint -name '*.npz' | wc -l)" -eq 160
    test "$(find data/joint -name '*.png' | wc -l)" -eq 160
    test ! -f outputs/joint.pt
    "$py" -Bu asset/reconstruct.py joint --steps 2400
    ;;
  serve) exec "$py" -Bu "$here/live.py" "$2" ;;
  train|evaluate|prepare|probe) exec "$py" -Bu "$here/pipeline.py" "$1" ;;
  *) exit 2 ;;
esac
