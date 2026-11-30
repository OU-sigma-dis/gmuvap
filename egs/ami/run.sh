#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# AMI recipe. See README.md for a description of each stage.
# Usage: ./run.sh [--stage N] [--stop_stage M] [Hydra overrides ...]
set -euo pipefail
cd "$(dirname "$0")"

# Defaults for WSL and ROCm (ignored on CUDA). All can be overridden via environment variables.
export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"
# The rocprofiler bundled with the ROCm build of torch 2.14 cannot enumerate WSL GPUs and aborts,
# so disable its registration.
export ROCPROFILER_REGISTER_ENABLED="${ROCPROFILER_REGISTER_ENABLED:-0}"

stage=0
stop_stage=7
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) stage=$2; shift 2 ;;
    --stop_stage) stop_stage=$2; shift 2 ;;
    *) break ;;
  esac
done
# The remaining arguments are passed to all stages as Hydra overrides (all stages share
# conf/config.yaml).

in_range() { (( stage <= $1 && $1 <= stop_stage )); }

# uv run re-syncs the environment to the default CUDA build, so on AMD GPUs switch with
# TORCH_BACKEND=rocm.
uv_run=(uv run)
if [[ "${TORCH_BACKEND:-cuda}" == rocm ]]; then uv_run=(uv run --no-group cuda --group rocm); fi
py() { "${uv_run[@]}" python -m "pyscripts.bin.$1" "${@:2}"; }

# Models to train and evaluate (names of the configs in conf/model/). Defaults to the 5 paper
# models; narrow down with MODELS.
read -r -a models <<< "${MODELS:-muvap gmuvap gmuvap_noface gmuvap_noprof gmuvap_noaug}"

if in_range 0; then py download "$@"; fi
if in_range 1; then local/download_ami.sh "${AMI_ROOT:-data/ami}"; fi
if in_range 2; then py prepare_meetings "$@"; py extract_mimi_latents "$@"; fi
# The official ASD depends on torchaudio, so it runs in a separate environment's Python
# (ASD_PYTHON).
if in_range 3; then "${ASD_PYTHON:?set ASD_PYTHON to the ASD environment}" -m pyscripts.bin.extract_asd "$@"; fi
if in_range 4; then py extract_profiles "$@"; fi
if in_range 5; then
  for name in "${models[@]}"; do
    "${uv_run[@]}" accelerate launch -m pyscripts.bin.train model=$name "$@"
  done
fi
if in_range 6; then
  # The GSE in the loop guide is captured into a CUDA graph, so disable jaxtyping's runtime
  # checking.
  export JAXTYPING_DISABLE=1
  for name in "${models[@]}"; do
    case $name in
      muvap) py evaluate evaluate.name=muvap "$@" ;;
      gmuvap) for guide in oracle loop; do py evaluate evaluate.name=gmuvap evaluate.guide=$guide "$@"; done ;;
      # Ablations use only seed 0 for the dropped-span position.
      *) for guide in oracle loop; do
           py evaluate evaluate.name=$name evaluate.guide=$guide 'evaluate.drop_seeds=[0]' "$@"
         done ;;
    esac
  done
fi
if in_range 7; then py aggregate "$@"; fi
