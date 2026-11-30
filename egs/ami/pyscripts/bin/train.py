# SPDX-License-Identifier: Apache-2.0

"""Train MuVAP or gMuVAP (``train.condition``) on AMI meetings.

Each window consists of the prefix as VAP context, the span where the loss is computed, and
``LOOKAHEAD_FRAMES`` for the future labels at the last time of the span. The loss is the sum of
MuVAP's GVAP and SVAP, plus the current-utterance BCE for gMuVAP. The gMuVAP profile is read with
teacher forcing from the profile accumulated from the start of the meeting, guided by the
ground-truth speech segments, and saved (``extract_profiles``). During training, faces are dropped
per window (face dropout), and for gMuVAP the profiles of some speakers are disabled from the start
of the window up to a point partway through (speaker profile dropout).
"""

import logging
import math
import time
from datetime import timedelta
from pathlib import Path

import hydra
import torch
from accelerate import Accelerator, PartialState
from accelerate.utils import set_seed
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn
from torch.utils.data import DataLoader

from pyscripts.augmentation.face_drop import drop_faces, training_drops
from pyscripts.augmentation.profile_drop import training_profile_drops
from pyscripts.datasets.meetings import (
    TrainWindows,
    ValidationWindows,
    WindowBatch,
    collate_windows,
    load_meetings,
)
from pyscripts.losses.vap import LOOKAHEAD_FRAMES, muvap_loss
from pyscripts.networks.conditions import build_model, set_train_mode, trained_weights, uses_gse

logger = logging.getLogger(__name__)


@jaxtyped(typechecker=beartype)
def with_dropped_faces(batch: WindowBatch, dropped: Tensor) -> WindowBatch:
    """Batch with faces dropped at times in ``dropped`` (``[batch, speakers, frames]``)."""

    asd, visible = drop_faces(batch.asd, batch.visible, batch.blank, dropped)
    return batch._replace(asd=asd, visible=visible)


@jaxtyped(typechecker=beartype)
def model_inputs(
    batch: WindowBatch, device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build the ``MuVAP`` inputs and loss labels from a minibatch.

    Args:
        batch: Minibatch of windows. For MuVAP, ``profiles`` is ``None``.
        device: Device to compute on.

    Returns:
        ``[batch, frames, 512]`` latents, ``[batch, speakers, frames, dim]`` per-speaker streams
        (concatenation of ASD embeddings and profiles, in that order), ``[batch, speakers, frames]``
        speakers read by intra-frame attention, ``[batch, speakers, frames]`` speech segments, and
        ``[batch, speakers]`` present speakers.
    """

    # Transfer a pin_memory batch asynchronously.
    latents = batch.latents.to(device, non_blocking=True).float()
    activity = batch.activity.to(device, non_blocking=True)
    present = batch.present.to(device, non_blocking=True)
    streams = batch.asd.to(device, non_blocking=True).float()
    mask = batch.visible.to(device, non_blocking=True) & present[:, :, None]
    if batch.profiles is not None:
        # The profile at times when the speaker has not yet spoken is 0, and is also excluded from
        # intra-frame attention.
        valid = batch.profile_valid.to(device, non_blocking=True) & present[:, :, None]
        profiles = batch.profiles.to(device, non_blocking=True).float() * valid[..., None]
        streams = torch.cat([streams, profiles], dim=-1)
        mask = mask | valid
    return latents, streams, mask, activity, present


@jaxtyped(typechecker=beartype)
def compute_losses(
    model: nn.Module, batch: WindowBatch, device: torch.device, prefix: int
) -> dict[str, Tensor]:
    """Compute ``total`` (the loss to backpropagate), ``gvap``, ``svap``, and ``bce`` for one
    minibatch.

    Args:
        model: Model from ``build_model``.
        batch: Minibatch of windows of ``prefix + segment + LOOKAHEAD_FRAMES`` frames.
        device: Device to compute on.
        prefix: Number of leading frames not used for the loss.
    """

    latents, streams, mask, activity, present = model_inputs(batch, device)
    global_logits, speaker_logits, activity_logits = model(latents, streams, mask)
    total, gvap, svap, bce = muvap_loss(
        global_logits, speaker_logits, activity_logits, activity, present, start=prefix
    )
    return {"total": total, "gvap": gvap, "svap": svap, "bce": bce}


@jaxtyped(typechecker=beartype)
def validate(
    model: nn.Module, loader: DataLoader, device: torch.device, prefix: int
) -> dict[str, float]:
    """Compute the batch mean of each loss over evaluation windows (no face dropping).

    Leaves the model in eval mode (does not switch back to training mode).
    """

    model.eval()
    totals: dict[str, float] = {}
    batches = 0
    with torch.no_grad():
        for batch in loader:
            for name, value in compute_losses(model, batch, device, prefix).items():
                totals[name] = totals.get(name, 0.0) + value.item()
            batches += 1
    averages = {name: value / max(batches, 1) for name, value in totals.items()}
    logger.info("Validation %s", " ".join(f"{k}={v:.4f}" for k, v in averages.items()))
    return averages


@jaxtyped(typechecker=beartype)
def _save_checkpoint(path: Path, state: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    torch.save(state, temporary)
    temporary.replace(path)
    logger.info("Saved checkpoint to %s", path)


@jaxtyped(typechecker=beartype)
def train(config: DictConfig) -> Path:
    """Train with the settings in ``config.train`` and return the path of the last checkpoint.

    One step is a parameter update from the summed gradients of ``gradient_accumulation_steps``
    batches. Every ``validation_every_steps`` and at the end, compute the loss on the dev windows
    and save to ``checkpoints/step_XXXXXXX.pt``, and save the one with the best dev ``gvap + svap``
    as ``best.pt``.

    Args:
        config: Hydra-resolved config.

    Returns:
        Path of the last saved checkpoint.

    Raises:
        RuntimeError: If the loss becomes non-finite.
    """

    settings = config.train
    torch.set_float32_matmul_precision("high")
    accelerator = Accelerator(mixed_precision=settings.mixed_precision)
    # Note: Window selection and how faces and profiles are dropped are determined by the seed, but
    # GPU computation (bf16, attention backward, etc.) is nondeterministic, so even with the same
    # seed the weights vary slightly across compute environments.
    set_seed(settings.seed)
    output_dir = Path(settings.output_dir)
    logger.info("Training configuration:\n%s", OmegaConf.to_yaml(settings))

    model, frozen = build_model(settings, Path(config.vap_weights))
    prefix = settings.prefix_frames
    segment = settings.segment_frames
    frames = prefix + segment + LOOKAHEAD_FRAMES
    logger.info("Window: prefix=%d segment=%d lookahead=%d", prefix, segment, LOOKAHEAD_FRAMES)

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=settings.optimizer.lr, weight_decay=settings.optimizer.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / settings.optimizer.warmup_steps, 1.0)
    )
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    core = accelerator.unwrap_model(model)

    shards_root = Path(config.meetings.root) / "shards"
    latents_root, asd_root = Path(config.mimi_latents.root), Path(config.asd.root)
    profiles_root = Path(config.profiles.root) if uses_gse(settings.condition) else None
    pin_memory = accelerator.device.type == "cuda"
    train_loader = DataLoader(
        TrainWindows(
            sorted((shards_root / "train").glob("*.tar")),
            latents_root,
            asd_root,
            frames,
            settings.max_speakers,
            profiles_root,
        ),
        batch_size=settings.batch_size,
        num_workers=settings.num_workers,
        collate_fn=collate_windows,
        pin_memory=pin_memory,
    )
    dev_meetings = load_meetings(
        sorted((shards_root / "dev").glob("*.tar")), latents_root, asd_root, profiles_root
    )
    validation_loader = DataLoader(
        ValidationWindows(dev_meetings, frames, segment, settings.max_speakers),
        batch_size=settings.batch_size,
        collate_fn=collate_windows,
        pin_memory=pin_memory,
    )

    batches = iter(train_loader)
    step, best_vap = 0, math.inf
    start_time = time.monotonic()
    checkpoint_path = output_dir / "checkpoints" / f"step_{step:07d}.pt"
    set_train_mode(model, frozen)
    accumulation = settings.gradient_accumulation_steps
    # Sum of each loss and the number of steps within the log interval.
    interval: dict[str, float] = {}
    interval_steps = 0
    while step < settings.max_steps:
        for _ in range(accumulation):
            batch = next(batches)
            # For each window, choose between dropping some speakers' faces at all times, dropping
            # short spans, or dropping nothing.
            drop = settings.face_drop
            dropped = training_drops(
                batch.present,
                batch.visible.shape[-1],
                drop.short_prob,
                drop.subset_prob,
                tuple(drop.short_count),
                tuple(drop.short_seconds),
            )
            batch = with_dropped_faces(batch, dropped)
            if batch.profiles is not None and settings.profile_drop > 0:
                # Zero the profiles of some speakers from the start of the window to a point partway
                # through, and also clear the validity mask. The end of the span is chosen from the
                # loss span, so that the loss span always contains times with no profile.
                dropped = training_profile_drops(
                    batch.present,
                    batch.profiles.shape[2],
                    settings.profile_drop,
                    (prefix + 1, prefix + segment),
                )
                batch = batch._replace(
                    profiles=batch.profiles * ~dropped[..., None],
                    profile_valid=batch.profile_valid & ~dropped,
                )
            losses = compute_losses(core, batch, accelerator.device, prefix)
            if not torch.isfinite(losses["total"]):
                logger.error("Non-finite loss %s at step %d", losses["total"].item(), step)
                raise RuntimeError(f"non-finite loss at step {step}")
            accelerator.backward(losses["total"] / accumulation)
            for name, value in losses.items():
                interval[name] = interval.get(name, 0.0) + value.item() / accumulation
        accelerator.clip_grad_norm_(parameters, settings.optimizer.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        interval_steps += 1

        if step % settings.log_every_steps == 0:
            elapsed = time.monotonic() - start_time
            logger.info(
                "step=%d/%d %s lr=%.3e elapsed=%s eta=%s",
                step,
                settings.max_steps,
                " ".join(
                    f"{name}={value / interval_steps:.4f}" for name, value in interval.items()
                ),
                scheduler.get_last_lr()[0],
                timedelta(seconds=round(elapsed)),
                timedelta(seconds=round(elapsed / step * (settings.max_steps - step))),
            )
            interval, interval_steps = {}, 0
        if step % settings.validation_every_steps == 0 or step == settings.max_steps:
            metrics = validate(core, validation_loader, accelerator.device, prefix)
            set_train_mode(model, frozen)
            checkpoint_path = output_dir / "checkpoints" / f"step_{step:07d}.pt"
            vap = metrics["gvap"] + metrics["svap"]
            improved = vap < best_vap
            best_vap = min(best_vap, vap)
            state = {
                "model": trained_weights(core),
                "step": step,
                "metrics": metrics,
                "config": OmegaConf.to_container(settings, resolve=True),
            }
            _save_checkpoint(checkpoint_path, state)
            if improved:
                _save_checkpoint(output_dir / "best.pt", state)
    return checkpoint_path


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Train with the settings in ``config.train``. Logs are also appended to
    ``output_dir/train.log``.

    Args:
        config: Hydra-resolved config.
    """

    if PartialState().is_main_process:
        log_path = Path(config.train.output_dir) / "train.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path)
        # Use the same format as the console output set by Hydra.
        handler.setFormatter(logging.getLogger().handlers[0].formatter)
        logging.getLogger().addHandler(handler)
        logger.info("Logging to %s", log_path)
    else:
        logging.getLogger().setLevel(logging.WARNING)
    train(config)


if __name__ == "__main__":
    main()
