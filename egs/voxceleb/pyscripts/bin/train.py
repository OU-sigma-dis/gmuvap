# SPDX-License-Identifier: Apache-2.0

"""Train GuidedFastDiar on Mimi continuous-latent 2–4 speaker mixtures with an AAM-softmax speaker
classification loss.

At every frame with target speech at or before that time, the frame's embedding is classified as
the target speaker. In validation, the EER over all pairs is computed from the embeddings of the
final frame of held-out speaker mixtures.
"""

import logging
import math
import time
from datetime import timedelta
from pathlib import Path

import hydra
import jaxtyping
import torch
from accelerate import Accelerator, PartialState
from accelerate.utils import gather_object, set_seed
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn
from torch.utils.data import DataLoader

from gmuvap.blocks.redimnet import StageConfig
from gmuvap.networks import EMBEDDING_DIM, GuidedFastDiar
from pyscripts.datasets.latent_mixtures import (
    LatentBatch,
    collate_latents,
    speaker_index,
    train_latent_dataset,
    validation_latent_dataset,
)
from pyscripts.losses.aam_softmax import SpeakerClassifier, aam_softmax_loss
from pyscripts.metrics.verification import equal_error_rate, pairwise_score_histograms

logger = logging.getLogger(__name__)


@jaxtyped(typechecker=beartype)
def build_model(model_config: DictConfig) -> GuidedFastDiar:
    """Build ``GuidedFastDiar`` from the settings in ``train.model``."""

    stages = [StageConfig(*stage) for stage in model_config.stages]
    return GuidedFastDiar(
        model_config.channels, model_config.freq, stages, model_config.out_channels
    )


@jaxtyped(typechecker=beartype)
def learning_rate_factor(step: int, warmup_steps: int) -> float:
    """Return a learning-rate multiplier that is constant after a linear warmup.

    Since there is no decay, the learning rate stays continuous even when resuming with an extended
    ``max_steps``.
    """

    return min((step + 1) / warmup_steps, 1.0)


@jaxtyped(typechecker=beartype)
def margin_at(step: int, margin: float, warmup_steps: int) -> float:
    """Increase the AAM margin linearly from 0 to ``margin`` over ``warmup_steps``."""

    if warmup_steps == 0:
        return margin
    return margin * min(step / warmup_steps, 1.0)


@jaxtyped(typechecker=beartype)
def _embed(model: nn.Module, batch: LatentBatch, device: torch.device) -> tuple[Tensor, Tensor]:
    """Compute per-frame embeddings and the valid mask from Mimi latents."""

    # Transfer pin_memory batches asynchronously.
    features = batch.latents.to(device, non_blocking=True).float()
    return model(features, batch.guides.to(device, non_blocking=True))


@jaxtyped(typechecker=beartype)
def frame_classification_loss(
    model: nn.Module,
    classifier: nn.Module,
    batch: LatentBatch,
    labels: Tensor,
    margin: float,
    scale: float,
    min_target_frames: int,
) -> tuple[Tensor, Tensor]:
    """AAM-softmax loss and accuracy for classifying frames with enough accumulated target frames as
    the target speaker.

    Times with fewer than ``min_target_frames`` target frames up to that time are excluded from the
    loss, because the accumulated statistics carry almost no information for determining the
    speaker.

    Args:
        model: ``GuidedFastDiar`` (may be wrapped by accelerate or torch.compile).
        classifier: ``SpeakerClassifier``.
        batch: Minibatch of mixtures.
        labels: ``[batch]`` target speaker labels.
        margin: AAM margin.
        scale: AAM scale.
        min_target_frames: Number of target frames required up to a time for it to be included in
            the loss.

    Returns:
        Mean loss over the frames included in the loss, and top-1 accuracy over those frames.
    """

    embeddings, _ = _embed(model, batch, labels.device)
    # Note: VoxCeleb utterances are 4 s or longer and are placed whole in the mixture, so the target
    # has about 50 frames or more, and no mixture ends up with zero frames included in the loss.
    # (B, 2, T) -> (B, T)
    target_frames = batch.guides[:, 0].to(labels.device).cumsum(dim=-1)
    selected = target_frames >= min_target_frames
    # (B,) -> (B, T) -> (N_selected,)
    frame_labels = labels[:, None].expand_as(selected)[selected]
    cosine = classifier(embeddings[selected])
    loss = aam_softmax_loss(cosine, frame_labels, margin, scale)
    accuracy = (cosine.argmax(dim=-1) == frame_labels).float().mean()
    return loss, accuracy


@jaxtyped(typechecker=beartype)
def validate(
    model: nn.Module,
    loader: DataLoader,
    accelerator: Accelerator,
    bins: int,
) -> float:
    """Compute the all-pairs speaker verification EER from the final-frame embeddings of held-out
    speaker mixtures.

    Each rank processes mixtures of its own shards, and the embeddings are gathered to the main
    process for computation.

    Args:
        model: ``GuidedFastDiar`` (may be wrapped by accelerate).
        loader: DataLoader of validation mixtures.
        accelerator: ``Accelerator`` used for training.
        bins: Number of bins of the score histogram.

    Returns:
        EER on the main process, ``nan`` otherwise. Also ``nan`` if there are no same-speaker or
        different-speaker pairs.
    """

    # Note: Validation speakers do not overlap with training speakers and the classification loss
    # cannot be computed, so evaluate with EER.
    model.eval()
    embeddings: list[Tensor] = []
    speakers: list[str] = []
    with torch.no_grad():
        for batch in loader:
            frame_embeddings, _ = _embed(model, batch, accelerator.device)
            # The final frame has seen the target speech of the whole mixture.
            # (B, T, 192) -> (B, 192)
            embeddings.extend(frame_embeddings[:, -1].float().cpu())
            speakers.extend(batch.speaker_ids)
    model.train()

    embeddings, speakers = gather_object(embeddings), gather_object(speakers)
    if not accelerator.is_main_process:
        return math.nan
    labels = {speaker: index for index, speaker in enumerate(sorted(set(speakers)))}
    target, nontarget = pairwise_score_histograms(
        torch.stack(embeddings), torch.tensor([labels[speaker] for speaker in speakers]), bins
    )
    try:
        eer = equal_error_rate(target, nontarget)
    except ValueError:
        logger.warning("Validation EER is undefined for %d mixtures", len(speakers))
        return math.nan
    logger.info("Validation EER %.4f over %d mixtures", eer, len(speakers))
    return eer


@jaxtyped(typechecker=beartype)
def _save_checkpoint(path: Path, state: dict[str, object]) -> None:
    # Write to a temporary file and replace, so that a partially written checkpoint is never left.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    torch.save(state, temporary)
    temporary.replace(path)
    logger.info("Saved checkpoint to %s", path)


@jaxtyped(typechecker=beartype)
def train(config: DictConfig) -> Path:
    """Train with the settings in ``config.train`` and return the path of the last checkpoint.

    Training shards are read endlessly with replacement per rank and worker, and cut off at
    ``max_steps``.
    One step is a parameter update that sums the gradients of ``gradient_accumulation_steps``
    batches. The validation EER is computed every ``validation_every_steps`` and at the end; the
    model is saved to ``checkpoints/step_XXXXXXX.pt`` and the one with the best EER to ``best.pt``.

    Args:
        config: Config resolved by Hydra.

    Returns:
        Path of the last saved checkpoint.

    Raises:
        RuntimeError: If ``compile`` is enabled but ``JAXTYPING_DISABLE=1`` is not set.
    """

    settings = config.train
    # Note: If jaxtyping runtime checks remain, most of the model is not compiled and it does not
    # get faster.
    if settings.compile and not jaxtyping.config.jaxtyping_disable:
        raise RuntimeError("train.compile requires JAXTYPING_DISABLE=1")
    # Note: Training on multiple GPUs (DDP) is untested.
    # Compute the fp32 matrix multiplications left outside autocast with TF32 as well.
    torch.set_float32_matmul_precision("high")
    accelerator = Accelerator(mixed_precision=settings.mixed_precision)
    set_seed(settings.seed)
    output_dir = Path(settings.output_dir)
    logger.info("Training configuration:\n%s", OmegaConf.to_yaml(settings))

    speakers = speaker_index(Path(config.data_root) / "manifests" / "voxceleb.jsonl", "development")
    model = build_model(settings.model)
    model.backbone.gradient_checkpointing = settings.gradient_checkpointing
    classifier = SpeakerClassifier(len(speakers), EMBEDDING_DIM)
    parameters = list(model.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=settings.optimizer.lr, weight_decay=settings.optimizer.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: learning_rate_factor(step, settings.optimizer.warmup_steps),
    )
    step, best_eer = 0, math.inf
    # Note: Training data is read endlessly with replacement, so resuming does not restore the data
    # read position.
    if settings.resume_from is not None:
        checkpoint = torch.load(settings.resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        classifier.load_state_dict(checkpoint["classifier"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        step, best_eer = checkpoint["step"], checkpoint["best_eer"]
        logger.info("Resumed from %s at step %d", settings.resume_from, step)
    logger.info("Training %d speakers from step %d", len(speakers), step)
    if settings.compile and settings.gradient_checkpointing:
        # Compiling the whole model would not compile recomputation, so compile per residual block
        # (the state_dict keys do not change).
        for stage in model.backbone.stages:
            for block in stage.blocks:
                block.compile()
    model, classifier, optimizer, scheduler = accelerator.prepare(
        model, classifier, optimizer, scheduler
    )
    # Note: Validation also uses the compiled model. It recompiles once each for eval mode and the
    # final partial batch.
    if settings.compile and not settings.gradient_checkpointing:
        model = torch.compile(model)

    # Training data is read independently per rank, so do not split it with accelerate.
    shards_root = Path(config.mimi_latents.output_root) / "shards"
    pin_memory = accelerator.device.type == "cuda"
    train_loader = DataLoader(
        train_latent_dataset(
            sorted((shards_root / "development").glob("*.tar")),
            buffer_size=settings.buffer_size,
            seed=settings.seed,
        ),
        batch_size=settings.batch_size,
        num_workers=settings.num_workers,
        collate_fn=collate_latents,
        pin_memory=pin_memory,
    )
    validation_loader = DataLoader(
        validation_latent_dataset(sorted((shards_root / "validation").glob("*.tar"))),
        batch_size=settings.validation.batch_size,
        num_workers=settings.num_workers,
        collate_fn=collate_latents,
        pin_memory=pin_memory,
    )

    batches = iter(train_loader)
    start_step, start_time = step, time.monotonic()
    # Sums of loss and frame accuracy and the step count within a log interval. Accumulated on the
    # device to avoid synchronization.
    interval_sums, interval_steps = torch.zeros(2, device=accelerator.device), 0
    checkpoint_path = output_dir / "checkpoints" / f"step_{step:07d}.pt"
    accumulation = settings.gradient_accumulation_steps
    while step < settings.max_steps:
        margin = margin_at(step, settings.loss.margin, settings.loss.margin_warmup_steps)
        # In one step (parameter update), sum the gradients of batch_size × accumulation mixtures.
        # Note: BatchNorm statistics are computed per batch_size mixtures.
        losses, accuracies = [], []
        for _ in range(accumulation):
            batch = next(batches)
            labels = torch.tensor(
                [speakers[speaker] for speaker in batch.speaker_ids], device=accelerator.device
            )
            loss, accuracy = frame_classification_loss(
                model,
                classifier,
                batch,
                labels,
                margin,
                settings.loss.scale,
                settings.loss.min_target_frames,
            )
            if not torch.isfinite(loss):
                logger.error("Non-finite loss %s at step %d", loss.item(), step)
                raise RuntimeError(f"non-finite loss at step {step}")
            accelerator.backward(loss / accumulation)
            losses.append(loss.detach())
            accuracies.append(accuracy.detach())
        loss, accuracy = torch.stack(losses).mean(), torch.stack(accuracies).mean()
        accelerator.clip_grad_norm_(parameters, settings.optimizer.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        interval_sums += torch.stack([loss.detach(), accuracy.detach()])
        interval_steps += 1

        if step % settings.log_every_steps == 0:
            # Average over the log interval across all ranks.
            mean_loss, mean_accuracy = accelerator.reduce(interval_sums / interval_steps, "mean")
            interval_sums.zero_()
            interval_steps = 0
            elapsed = time.monotonic() - start_time
            # Estimate the remaining time from the average speed including validation and saving
            # time.
            rate = (step - start_step) / elapsed
            logger.info(
                "step=%d/%d (%.1f%%) loss=%.4f frame_accuracy=%.4f lr=%.3e margin=%.3f "
                "%.2f step/s elapsed=%s eta=%s",
                step,
                settings.max_steps,
                100 * step / settings.max_steps,
                mean_loss.item(),
                mean_accuracy.item(),
                scheduler.get_last_lr()[0],
                margin,
                rate,
                timedelta(seconds=round(elapsed)),
                timedelta(seconds=round((settings.max_steps - step) / rate)),
            )
        if step % settings.validation_every_steps == 0 or step == settings.max_steps:
            eer = validate(model, validation_loader, accelerator, settings.validation.score_bins)
            checkpoint_path = output_dir / "checkpoints" / f"step_{step:07d}.pt"
            accelerator.wait_for_everyone()
            if not accelerator.is_main_process:
                continue
            improved = eer < best_eer
            best_eer = eer if improved else best_eer
            state = {
                # Unless the compile wrapper is removed, keys get an _orig_mod. prefix and the
                # checkpoint cannot be loaded into an uncompiled model.
                "model": accelerator.unwrap_model(model, keep_torch_compile=False).state_dict(),
                "classifier": accelerator.unwrap_model(classifier).state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "eer": eer,
                "best_eer": best_eer,
                "config": OmegaConf.to_container(settings, resolve=True),
            }
            _save_checkpoint(checkpoint_path, state)
            if improved:
                _save_checkpoint(output_dir / "best.pt", state)
    return checkpoint_path


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Train with the settings in ``config.train``.

    Logs are emitted only by the main process and also appended to ``output_dir/train.log``.
    Processes other than main emit only warnings and above.

    Args:
        config: Config resolved by Hydra.
    """

    if PartialState().is_main_process:
        log_path = Path(config.train.output_dir) / "train.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path)
        # Use the same format as the console output set up by Hydra.
        handler.setFormatter(logging.getLogger().handlers[0].formatter)
        logging.getLogger().addHandler(handler)
        logger.info("Logging to %s", log_path)
    else:
        logging.getLogger().setLevel(logging.WARNING)
    train(config)


if __name__ == "__main__":
    main()
