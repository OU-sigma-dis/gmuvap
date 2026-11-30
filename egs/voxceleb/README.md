# VoxCeleb recipe

This recipe trains the guided speaker encoder (GSE) of gMuVAP: a causal frame-level ReDimNet2 from
[FASTDIAR](https://github.com/microsoft/fastdiar) (large configuration) that takes Mimi latents
and a target / non-target guide. It is trained with AAM-softmax speaker classification on
2–4 speaker mixtures of the VoxCeleb1 and VoxCeleb2 development sets.

You only need this recipe to retrain the GSE. The AMI recipe can download the released GSE.

```bash
./run.sh [--stage N] [--stop_stage M] [Hydra overrides ...]
```

| Stage | What it does | Needs |
|:-----:|---|---|
| 1 | Downloads the VoxCeleb audio archives and the VoxCeleb1-O trials | Access request on Hugging Face, about 115 GB |
| 2 | Normalizes the audio to 16 kHz mono FLAC, and makes the manifest and the validation speakers (5%) | `ffmpeg`, CPUs (`prepare.num_workers`) |
| 3 | Packs each split into WebDataset shards | |
| 4 | Mixes 2–4 speakers deterministically (levels equalized as in MuVAP), and encodes the mixtures into Mimi latents with per-speaker voice activity | GPU, about 400 GB |
| 5 | Trains the GSE | GPU, about 5 hours on an A100 |

Data and outputs go to `VOXCELEB_ROOT` (default `data/voxceleb`). All settings are in
[conf/config.yaml](conf/config.yaml), with the values of the paper.
The checkpoint for the AMI recipe is `experiments/gse/best.pt`.
For AMD GPUs, run with `TORCH_BACKEND=rocm ./run.sh ...`.

<details> <summary>Commands</summary>

```bash
hf auth login                 # after the access request to ProgramComputer/voxceleb
./run.sh --stage 1 --stop_stage 4 prepare.num_workers=16
./run.sh --stage 5 --stop_stage 5
```

</details>

## 💡 Tips

### Data distribution

Only this preprocessing code is released, not the VoxCeleb audio or anything derived from it
(the Mimi latents can be decoded back to audio). VoxCeleb licenses only its metadata
(CC BY-SA 4.0); the audio belongs to the owners of the original videos, and the official site no
longer distributes it. Stage 1 downloads it from the
[ProgramComputer/voxceleb](https://huggingface.co/datasets/ProgramComputer/voxceleb) mirror.

### The released GSE

The released GSE contains the encoder only (CC BY-NC-SA 4.0, non-commercial research). The speaker
classifier in `best.pt`, one vector per VoxCeleb identity, is needed only to resume training and
is not released.

### Why Mimi latents

The GSE takes the continuous Mimi latents before quantization, not the tokens, because the VAP of
the official MuVAP (`vap-role-mimi-12hz`) takes the same input, and the AMI comparison feeds the
same input to every method.

### Mimi on mixed speech

The GSE extracts each speaker from Mimi latents of mixtures, so the latents have to keep the
information of overlapping speech. In our preliminary analysis, the overlapping parts of the
mixtures were encoded properly and could be reconstructed through the Mimi decoder. We therefore
judged that the Mimi latents retain the information of mixed speech.

### Reproducibility

The mixtures, the shuffling and the target speakers are fixed by seeds. The order of the training
mixtures also depends on `train.num_workers` (8 in the paper). GPU kernels are not deterministic,
so a retrained GSE differs slightly between machines.
