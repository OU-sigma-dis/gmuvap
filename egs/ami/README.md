# AMI recipe

This recipe trains and evaluates the five models of the paper on the
[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/overview.shtml), and writes the
tables (TABLE II, III) and Fig. 2 of the paper.

| Name (`conf/model/`) | Model in the paper |
|---|---|
| `muvap` | MuVAP (baseline, with face dropout) |
| `gmuvap` | gMuVAP |
| `gmuvap_noface` | gMuVAP w/o face dropout |
| `gmuvap_noprof` | gMuVAP w/o profile dropout |
| `gmuvap_noaug` | gMuVAP w/o both |

```bash
./run.sh [--stage N] [--stop_stage M] [Hydra overrides ...]
```

| Stage | What it does | Needs |
|:-----:|---|---|
| 0 | Downloads the official MuVAP weights. With `download.release=true`, also the released models and ASD embeddings | Hugging Face login |
| 1 | Downloads the annotations, the Mix-Headset audio and the close-up videos from the AMI website (`local/download_ami.sh`) | About 55 GB (audio only: 11 GB) |
| 2 | Builds a shard per meeting (participants and word-level voice activity, [Tips](#meeting-shards)) from the annotations, and encodes the Mix-Headset audio into Mimi latents | GPU |
| 3 | Detects faces and computes the ASD embeddings with the official ASD | A separate environment ([Tips](#the-asd-environment)) |
| 4 | Computes the oracle speaker profiles with the frozen GSE | GPU, the GSE |
| 5 | Trains the five models | GPU, about 1 hour per model on an RTX 4090 |
| 6 | Evaluates the models and saves the readout of every event | GPU, see [Tips](#evaluation-time) |
| 7 | Computes the tables, the permutation tests and Fig. 2 | CPU |

Data and outputs go to `AMI_ROOT` (default `data/ami`). The overrides are passed to every stage.
For AMD GPUs, run with `TORCH_BACKEND=rocm ./run.sh ...`.

## Configuration

| File | Contents |
|---|---|
| [conf/model/_common.yaml](conf/model/_common.yaml) | Training settings shared by the five models |
| `conf/model/<name>.yaml` | Each model: inherits `_common.yaml` and sets only the condition and the dropouts |
| [conf/config.yaml](conf/config.yaml) | Data paths, downloads, profiles, evaluation and aggregation |

The model is selected with `model=<name>`; the default is `gmuvap`.

## Route A: evaluate the released models

This route reproduces the numbers of the paper without the AMI videos or any training.
It downloads the released GSE, the five models and the ASD embeddings, and the annotations and
the dev and eval audio from the AMI website (about 2 GB). It builds the meeting shards from the
annotations and encodes the audio into Mimi latents.

```bash
results/reproduce.sh          # Drop 0.0, Before T0, Seen and Unseen of TABLE II (about 1 hour)
results/reproduce.sh --full   # all of TABLE II and III and Fig. 2 (about 20 hours)
```

[results/reproduce.sh](results/reproduce.sh) runs stage 0 with `download.release=true`,
downloads the annotations and the dev and eval audio
(`local/download_ami.sh <data_root> audio dev eval`), runs stages 2 and 4 on dev and eval only,
then stages 6 and 7, and writes the results into `results/`. By default it evaluates only MuVAP and gMuVAP without face drop
(`MODELS="muvap gmuvap"`, `evaluate.face_drops=[0.0]`), which needs two runs of the self-guided
loop. `--full` evaluates every face-drop ratio and seed and the ablations
([Tips](#evaluation-time)). The script resumes where it stopped when it is run again, and the
default run is reused by `--full`. Times are for an RTX 4090.

## Route B: train everything from scratch

Train the GSE with the [VoxCeleb recipe](../voxceleb/README.md) first, and pass its checkpoint
with `gse_checkpoint=<path to best.pt>`.

<details> <summary>Commands for Route B</summary>

```bash
GSE=/path/to/voxceleb/experiments/gse/best.pt
./run.sh --stage 0 --stop_stage 2
# Stage 3 runs in the ASD environment (see Tips).
ASD_PYTHON=/path/to/asd-env/bin/python ./run.sh --stage 3 --stop_stage 3 asd.code_root=/path/to/MuVAP
./run.sh --stage 4 gse_checkpoint=$GSE
```

</details>

<details> <summary>Commands to train or evaluate a single model</summary>

```bash
uv run accelerate launch -m pyscripts.bin.train model=gmuvap_noprof
# guide=oracle uses the oracle profiles, guide=loop the self-guided loop.
JAXTYPING_DISABLE=1 uv run python -m pyscripts.bin.evaluate evaluate.name=gmuvap_noprof \
  evaluate.guide=loop 'evaluate.drop_seeds=[0]'
```

</details>

## Outputs

```
$AMI_ROOT/experiments/<name>/
├─ best.pt                       # the checkpoint with the lowest dev GVAP + SVAP loss
├─ train.log
└─ evaluation/<guide>/           # guide: asd (MuVAP), oracle or loop (gMuVAP)
   ├─ dev.json                   # readout of the dev events (for the threshold)
   ├─ drop<ratio>_seed<seed>.json
   └─ drop<ratio>_seed<seed>.activity.npz   # voice activity decided by the loop
results/
├─ reproduce.sh                  # Route A
├─ paper.md                      # TABLE II (and III) (%, * for p < 0.05)
├─ paper.json                    # all values and permutation tests
└─ results_drop.pdf              # Fig. 2 (only with more than one face-drop ratio)
```

## 💡 Tips

### Evaluation protocol

- **Events**: the SILENT events of the official MuVAP (a gap of up to 3 s between two 1 s
  single-speaker segments), decided 0.1 s after the gap starts.
- **T0**: the time when every participant has spoken for 13 frames (about 1 s). Faces are dropped
  only after T0, and the main table uses only the events after T0.
- **Face drop**: each participant's face is dropped in one contiguous span covering the given
  ratio of each evaluation window. Ratios 0.1–0.9 pool five seeds of the span positions; 0.0 and
  1.0 do not depend on the positions and use seed 0. The ablations use seed 0 only.
- **Threshold**: the shift threshold of the GVAP F1 is tuned on the dev events after T0, once per
  model and guide, and used for every ratio.
- **Excluded meeting**: TS3003d is excluded from eval. Its participants' faces are visible only
  about 20% of the time, and the voice activity estimated from the ASD has an F1 of about 0.1.
- **Significance**: a paired permutation test over the 15 meetings that enumerates all 2^15 swaps,
  so it involves no randomness.

### Evaluation time

The self-guided loop runs frame by frame for each ratio and seed. On an RTX 4090, one loop over
the eval set takes about 15 minutes: gMuVAP needs 47 of them (about 12 hours) and each ablation 11.
The models are evaluated one after another by `run.sh` (`MODELS="<names>"` selects some of them),
but they are independent: you can evaluate them on separate machines and copy their `evaluation/`
directories into one `experiments/` before stage 7.

### Reproducibility

The windows of training, the face and profile dropouts and the face-drop positions of evaluation
are fixed by seeds. The training windows also depend on `num_workers` (4 in the paper). GPU
kernels are not deterministic, so retrained weights differ slightly between machines.
Re-evaluating the released checkpoints gives the numbers of the paper.

### Meeting shards

Stage 2 writes one WebDataset shard per meeting, `meetings/shards/<split>/<meeting>.tar`, with
`activity.npy` (bool `[speakers, frames]` at 12.5 Hz) and `json` (participants ordered by their
NXT agent letter, the word intervals and the meeting length). Frame `k` of a participant is active
when one of their words overlaps `[80 k, 80 (k + 1))` ms; punctuation and words without a positive
duration are left out. The word times are the forced alignments of the manual transcriptions
distributed with the corpus. The splits in [conf/splits/](conf/splits/) are the full-corpus-ASR
partition (the same meeting IDs as Kaldi `egs/ami/s5/local/split_{train,dev,eval}.orig`).

### Released data

The release contains the ASD embeddings, because computing them needs the videos (44 GB) and a
separate environment. It does not contain the audio or its Mimi latents, which can be decoded back
to the participants' voices: the AMI participants may ask the AMI project to remove parts of their
recordings, and taking the audio from the AMI website follows such removals. The Mimi encoder runs
with fp32 Triton kernels on the GPU; re-encoding on the GPU used for the paper reproduced the
latents bit for bit.

### The ASD environment

The official ASD depends on torchaudio, which does not work with the torch of this environment.
Stage 3 runs in another Python environment given by `ASD_PYTHON`, with torch and torchaudio 2.11,
`transformers<5`, `face-alignment`, `hydra-core` and `soundfile`, and with the official
[MuVAP repository](https://github.com/Haotian-Qi/MuVAP) (commit 0fe3c66) at `asd.code_root`.
