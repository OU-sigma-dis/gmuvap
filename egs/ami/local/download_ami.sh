#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# From the AMI site, fetch the meeting annotations (participants, word timings and
# camera-to-participant mapping), the Mix-Headset audio of the meetings in conf/splits/, and the
# frontal camera (Closeup1-4, low resolution 352x288) video. To avoid loading the server, files are
# fetched one at a time, and a <name>.done file is placed once a file is fetched (extract_asd reads
# only videos that have .done). If interrupted, rerunning resumes the download.
# Usage: local/download_ami.sh <data_root> [all|audio] [split ...]
#   audio: annotations and audio only, no video (when using the release's ASD embeddings). If split
#   is omitted, all splits.
set -u
shopt -s nullglob
root=$1
what=${2:-all}
shift
[[ $# -gt 0 ]] && shift
splits=("$@")
[[ ${#splits[@]} -eq 0 ]] && splits=(train dev eval)
mirror=https://groups.inf.ed.ac.uk/ami
fetch() {  # fetch <URL> <output path>
  [[ -f "$2.done" ]] && return
  mkdir -p "$(dirname "$2")"
  if curl -sf -C - --retry 5 --retry-delay 10 -o "$2" "$1"; then
    touch "$2.done"
    echo "$(date +%T) $(basename "$2")"
  else
    echo "$(date +%T) FAILED $(basename "$2")"
  fi
}
split_lists="$(dirname "$0")/../conf/splits"
fetch "$mirror/AMICorpusAnnotations/ami_public_manual_1.6.2.zip" "$root/annotations.zip"
[[ -d "$root/annotations" ]] || unzip -q "$root/annotations.zip" -d "$root/annotations"
for split in "${splits[@]}"; do
  while read -r meeting; do
    [[ -n $meeting ]] || continue
    name="$meeting.Mix-Headset.wav"
    fetch "$mirror/AMICorpusMirror/amicorpus/$meeting/audio/$name" "$root/amicorpus/$meeting/audio/$name"
    [[ $what == all ]] || continue
    for camera in Closeup1 Closeup2 Closeup3 Closeup4; do
      name="$meeting.$camera.avi"
      fetch "$mirror/AMICorpusMirror/amicorpus/$meeting/video/$name" "$root/video/low/$name"
    done
  done < "$split_lists/$split.txt"
done
