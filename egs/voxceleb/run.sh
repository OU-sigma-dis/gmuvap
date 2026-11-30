#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# VoxCeleb recipe. See README.md for a description of each stage.
# Usage: ./run.sh [--stage N] [--stop_stage M] [Hydra overrides ...]
set -euo pipefail
cd "$(dirname "$0")"

# Defaults for WSL and ROCm (ignored on CUDA). All can be overridden via environment variables.
export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"
# The rocprofiler bundled with the ROCm build of torch 2.14 cannot enumerate the GPU on WSL and crashes.
export ROCPROFILER_REGISTER_ENABLED="${ROCPROFILER_REGISTER_ENABLED:-0}"
# glibc raises the mmap threshold every time a large region is freed, so DataLoader workers that
# allocate and free the mixture audio per batch fragment the heap and memory grows without bound.
# Pin the threshold to its default value to prevent this.
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-131072}"

stage=1
stop_stage=5
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) stage=$2; shift 2 ;;
    --stop_stage) stop_stage=$2; shift 2 ;;
    *) break ;;
  esac
done
# The remaining arguments are passed to every stage as Hydra overrides (all stages share conf/config.yaml).

in_range() { (( stage <= $1 && $1 <= stop_stage )); }

# uv run re-syncs the environment to the default CUDA build, so on AMD GPUs switch with TORCH_BACKEND=rocm.
uv_run=(uv run)
if [[ "${TORCH_BACKEND:-cuda}" == rocm ]]; then uv_run=(uv run --no-group cuda --group rocm); fi

if in_range 1; then "${uv_run[@]}" python -m pyscripts.bin.download "$@"; fi
if in_range 2; then "${uv_run[@]}" python -m pyscripts.bin.prepare "$@"; fi
if in_range 3; then "${uv_run[@]}" python -m pyscripts.bin.write_shards "$@"; fi
if in_range 4; then "${uv_run[@]}" python -m pyscripts.bin.extract_mimi_latents "$@"; fi
# Disable jaxtyping's runtime checks, since torch.compile does not speed things up while they remain.
if in_range 5; then JAXTYPING_DISABLE=1 "${uv_run[@]}" accelerate launch -m pyscripts.bin.train "$@"; fi
