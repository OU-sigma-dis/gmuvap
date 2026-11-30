# gMuVAP | Guided Speaker Embedding Based Multiparty VAP

This is the official implementation of **gMuVAP**, a multiparty turn-taking model that keeps
track of who is speaking even when faces are occluded or out of view.
gMuVAP extends MuVAP [1] by identifying each participant not only with a visual speaker embedding
but also with a speaker profile from a guided speaker embedding [3], which it updates from its own
voice activity predictions.

![Overview of gMuVAP](assets/proposed_architecture.png)

This repository supports:
- 🔥 The `gmuvap` package: the guided speaker encoder (GSE), the MuVAP fusion with speaker
  profiles, and frame-by-frame self-guided inference
- 🔥 Recipes that train every model of the paper and reproduce its tables and figure, from the
  raw corpora or from the released models

## Differences from the official MuVAP

gMuVAP and the MuVAP baseline of the paper share the frozen VAP and ASD of the official MuVAP
release [5] and the same fusion module. They differ from the official model as follows.

|                         | Official MuVAP [1] | MuVAP (baseline in the paper) | gMuVAP |
|:------------------------|:------------------:|:-----------------------------:|:------:|
| Speaker identifier      | Face (ASD)         | Face (ASD)                    | Face (ASD) + speaker profile (GSE) |
| Blocks before the SVAP head | –              | 2                             | 2 |
| Voice activity head     | –                  | –                             | ✓ (detached from the fusion) |
| Temporal attention      | All past frames    | Last 10 s                     | Last 10 s |
| Face dropout            | –                  | ✓                             | ✓ |
| Speaker profile dropout | –                  | –                             | ✓ |

The speaker profile of each participant is the running mean of the GSE frame embeddings over the
frames where that participant speaks. At inference, gMuVAP predicts who is speaking at frame `t`
from the profiles up to `t - 1`, and uses that prediction as the guide to update the profiles.

## Getting started

### Requirements

- Linux, Python 3.11 and [uv](https://docs.astral.sh/uv/)
- A GPU. NVIDIA (CUDA) is the default; for AMD (ROCm), see below.
- A Hugging Face account logged in with `hf auth login`, to download the official MuVAP weights
  and the released models

```bash
uv sync                                # package and recipes (CUDA)
uv sync --no-group cuda --group rocm   # package and recipes (ROCm); also set TORCH_BACKEND=rocm for run.sh
uv sync --no-default-groups            # package only
```

Tested environments (torch 2.14):

- NVIDIA RTX 4090 and A100 on Linux (CUDA)
- AMD RX 9060 XT on WSL 2 (ROCm 7.2). The ROCm and WSL defaults at the top of each `run.sh`
  are workarounds for this setup and are ignored on CUDA.

All runs used a single GPU; multi-GPU (DDP) training is untested.

### Recipes

Each recipe is a `run.sh` with numbered stages, configured with Hydra. See its README for the
stages, the data it needs and how long it takes.

| Recipe | What it does | When you need it |
|---|---|---|
| [egs/ami](egs/ami/README.md) | Trains and evaluates MuVAP, gMuVAP and the ablations on the AMI Meeting Corpus [6], and writes the tables (TABLE II, III) and Fig. 2 of the paper | To reproduce the paper, from the released models or from scratch |
| [egs/voxceleb](egs/voxceleb/README.md) | Trains the GSE on 2–4 speaker mixtures of VoxCeleb1 and 2 [7, 8] | Only to retrain the GSE |

The quickest way to reproduce the paper is to evaluate the released models with
[egs/ami/results/reproduce.sh](egs/ami/results/reproduce.sh)
([Route A](egs/ami/README.md#route-a-evaluate-the-released-models)): about 1 hour on an RTX 4090
for the main results without face drop, and about 20 hours with `--full` for all tables and the
figure.

### Released models

| Model in the paper | Configuration | Checkpoint in the release | License |
|---|---|---|---|
| GSE | [egs/voxceleb/conf/config.yaml](egs/voxceleb/conf/config.yaml) (`train`) | `experiments/gse/best.pt` | CC BY-NC-SA 4.0 |
| MuVAP | [egs/ami/conf/model/muvap.yaml](egs/ami/conf/model/muvap.yaml) | `experiments/muvap/best.pt` | CC BY 4.0 |
| gMuVAP | [egs/ami/conf/model/gmuvap.yaml](egs/ami/conf/model/gmuvap.yaml) | `experiments/gmuvap/best.pt` | CC BY 4.0 |
| gMuVAP w/o face dropout | [egs/ami/conf/model/gmuvap_noface.yaml](egs/ami/conf/model/gmuvap_noface.yaml) | `experiments/gmuvap_noface/best.pt` | CC BY 4.0 |
| gMuVAP w/o profile dropout | [egs/ami/conf/model/gmuvap_noprof.yaml](egs/ami/conf/model/gmuvap_noprof.yaml) | `experiments/gmuvap_noprof/best.pt` | CC BY 4.0 |
| gMuVAP w/o both | [egs/ami/conf/model/gmuvap_noaug.yaml](egs/ami/conf/model/gmuvap_noaug.yaml) | `experiments/gmuvap_noaug/best.pt` | CC BY 4.0 |

The release is the Hugging Face repository [nehi-h/gmuvap](https://huggingface.co/nehi-h/gmuvap),
laid out like the data directory of the AMI recipe. Each checkpoint also stores the configuration
it was trained with (`config`).

### Use gMuVAP in your own code

The entry points of the package are:

- `gmuvap.transforms.mimi_latents.MimiLatentEncoder`: audio to Mimi latents [4]
- `gmuvap.networks.GuidedFastDiar`: the GSE
- `gmuvap.networks.MuVAP`: the fusion of the VAP with the per-speaker streams
- `gmuvap.streaming.self_guided_profiles`: the self-guided inference loop

Their arguments are documented in the docstrings.
[egs/ami/pyscripts/bin/evaluate.py](egs/ami/pyscripts/bin/evaluate.py) shows how they are
combined with the released checkpoints.

## Citation

If you use this code or the released models, please cite the paper (to appear).

```bibtex
@inproceedings{gmuvap,
  title     = {Guided Speaker Embedding Based Multiparty {VAP}},
  author    = {},
  booktitle = {},
  year      = {},
  pages     = {},
}
```

## Acknowledgements

We thank Haotian Qi and Gabriel Skantze, the authors of MuVAP [1], for releasing their code and
the trained VAP and ASD weights [5], on which gMuVAP and our MuVAP baseline are built, and
Nikita Torgashov and Okan Köpüklü, the authors of FASTDIAR [2], for releasing the frame-level
speaker encoder from which our guided speaker encoder is ported.

## License

The code is released under Apache-2.0. The ReDimNet2 layers are ported from FASTDIAR [2] (MIT),
and `src/gmuvap/third_party/muvap` is copied from the official MuVAP (MIT). See [NOTICE](NOTICE).

The released GSE is trained on VoxCeleb and is released under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for non-commercial
research only. It contains the speaker encoder only; the speaker classifier used in training,
which holds one vector per VoxCeleb identity, is not released. Please cite VoxCeleb [7, 8] when
you use it.

The released AMI models (MuVAP, gMuVAP and the ablations) are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), the same as the AMI Meeting Corpus they
are trained on. They leave out the frozen VAP of the official MuVAP, which is downloaded from its
own release.

Third-party models and data keep their own terms:

| What | Terms | Distributed here |
|---|---|---|
| Official MuVAP weights (`vap-role-mimi-12hz`, `asd-mimi`) [5] | MIT | No. Downloaded from the official release; the released checkpoints leave out the frozen VAP |
| Mimi [4] | CC BY 4.0 | No. Downloaded at a fixed revision |
| AMI Meeting Corpus [6] | CC BY 4.0 | ASD embeddings derived from the videos, in the release. Not the audio or its Mimi latents, which are taken from the AMI website so that removal requests of the participants are followed |
| VoxCeleb1 and VoxCeleb2 [7, 8] | Metadata only, CC BY-SA 4.0; the audio belongs to the owners of the original videos | No. Only the preprocessing code |

## References

1. "MuVAP: Multimodal Multiparty Voice Activity Projection for Turn-taking Prediction in the Wild", H. Qi and G. Skantze, Interspeech 2026
1. "FASTDIAR: Frame-level Speaker Encoder for Streaming Diarization", N. Torgashov and O. Köpüklü, arXiv:2610.02941
1. "Mitigating Non-Target Speaker Bias in Guided Speaker Embedding", S. Horiguchi et al., Interspeech 2025
1. "Moshi: A Speech-Text Foundation Model for Real-Time Dialogue", A. Défossez et al., arXiv 2024 ([kyutai/mimi](https://huggingface.co/kyutai/mimi))
1. Official MuVAP weights, [Haotian-Qi/MuVAP](https://huggingface.co/Haotian-Qi/MuVAP)
1. "The AMI Meeting Corpus: A Pre-announcement", J. Carletta et al., MLMI 2005
1. "VoxCeleb: A Large-Scale Speaker Identification Dataset", A. Nagrani, J. S. Chung and A. Zisserman, Interspeech 2017
1. "VoxCeleb2: Deep Speaker Recognition", J. S. Chung, A. Nagrani and A. Zisserman, Interspeech 2018
