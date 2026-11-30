#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Reproduce the paper's results from the models in the HF release (nehi-h/gmuvap). Fetches the
# release's models and ASD embeddings, and the annotations and the dev and eval audio from the AMI
# site, builds the meeting shards, computes Mimi latents and oracle profiles, evaluates the models,
# and writes paper.md and paper.json (and results_drop.pdf) to this directory. Each stage skips what is already done, so an interrupted run
# resumes where it left off.
#
# Default: evaluate MuVAP and gMuVAP without face dropping and output TABLE II's Drop 0.0, Before
# T0, Seen, and Unseen.
# --full: evaluate all drop ratios, seeds, and ablations and output all of TABLE II, III and Fig. 2.
#
# Usage: results/reproduce.sh [--full] [Hydra overrides ...]  (on AMD GPUs, set TORCH_BACKEND=rocm)
set -euo pipefail
cd "$(dirname "$0")/.."

full=false
if [[ ${1:-} == --full ]]; then full=true; shift; fi

./run.sh --stage 0 --stop_stage 0 download.release=true 'download.splits=[dev,eval]' "$@"
local/download_ami.sh "${AMI_ROOT:-data/ami}" audio dev eval
./run.sh --stage 2 --stop_stage 2 'meetings.splits=[dev,eval]' 'mimi_latents.splits=[dev,eval]' \
  "$@"
./run.sh --stage 4 --stop_stage 4 'profiles.splits=[dev,eval]' "$@"
if $full; then
  ./run.sh --stage 6 --stop_stage 7 aggregate.output_dir=results "$@"
else
  MODELS="muvap gmuvap" ./run.sh --stage 6 --stop_stage 7 'evaluate.face_drops=[0.0]' \
    aggregate.output_dir=results "$@"
fi
