# SPDX-License-Identifier: Apache-2.0

"""Compute the numbers and tests for the paper's tables (TABLE II, III) and figure (Fig. 2) from the
``evaluate`` outputs.

The target is the SILENT events of eval (meetings other than ``evaluate.exclude_meetings``). The
shift threshold is chosen per model and guide using events after T0 in dev.

- ``overall``: metrics for events after T0, per face-drop ratio (``evaluate.face_drops``). Ratios
  0.1–0.9 pool the events of all seeds. Adds meeting-level permutation tests of gMuVAP (loop,
  oracle) − MuVAP and the F1 of the loop's speech segments (after T0, only participants that are
  speakers).
- ``before_t0``: events before T0 with no face dropping.
- ``seen`` / ``unseen``: among events after T0 with no face dropping, those where the face of the
  previous or next speaker is not visible at the decision point. If every such speaker had spoken
  for at least ``start_frames`` frames with the face visible by the decision point, the event
  is seen; otherwise, unseen.
- ``ablation``: metrics of the ablated models (face and/or profile dropout removed), pooling the
  events of all ratios (seed 0), and tests of each ablated model − gMuVAP. Omitted if the
  ablations have not been evaluated.

The results are saved to ``aggregate.output_dir/paper.json``, and the tables are printed as
Markdown. If there are multiple ratios, the figure is drawn to ``results_drop.pdf``.
"""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from beartype import beartype
from jaxtyping import jaxtyped
from omegaconf import DictConfig

from pyscripts.datasets.meetings import Meeting, load_meetings
from pyscripts.metrics.turn_taking import (
    METRICS,
    event_statistics,
    metrics,
    permutation_test,
    profile_start_frame,
    tune_threshold,
    vad_f1,
)

logger = logging.getLogger(__name__)

# Methods in the tables and their (experiment name, guide).
METHODS = {
    "MuVAP": ("muvap", "asd"),
    "gMuVAP (loop)": ("gmuvap", "loop"),
    "gMuVAP (oracle)": ("gmuvap", "oracle"),
}
ABLATIONS = {
    "gMuVAP": "gmuvap",
    "w/o face dropout": "gmuvap_noface",
    "w/o profile dropout": "gmuvap_noprof",
    "w/o both": "gmuvap_noaug",
}
# Number of participants that are speakers (max_speakers in training).
MAX_SPEAKERS = 4


class Runs:
    """Read the per-experiment outputs and turn them into per-meeting sufficient statistics."""

    @jaxtyped(typechecker=beartype)
    def __init__(
        self,
        root: Path,
        dev: list[Meeting],
        meetings: list[Meeting],
        start_frames: int,
        seeds: list[int],
    ) -> None:
        """
        Args:
            root: Experiment directory (``<root>/<experiment name>/evaluation``).
            dev: Dev meetings (their T0 is used to choose the threshold).
            meetings: Eval meetings (order of the statistics rows).
            start_frames: Number of frames of each speaker's speech that determines T0.
            seeds: Seeds for face-drop ratios 0.1–0.9.
        """

        self.root, self.seeds = root, seeds
        self.names = [meeting.name for meeting in meetings]
        self.meetings = {meeting.name: meeting for meeting in meetings}

        def t0(meeting: Meeting) -> int:
            activity = torch.from_numpy(np.array(meeting.activity))
            return profile_start_frame(activity, MAX_SPEAKERS, start_frames)

        self.dev_t0 = {meeting.name: t0(meeting) for meeting in dev}
        self.t0 = {meeting.name: t0(meeting) for meeting in meetings}
        # Cumulative number of frames up to that time that each participant spoke with the face
        # visible.
        self.seen_frames = {
            meeting.name: np.cumsum(np.array(meeting.visible) & np.array(meeting.activity), axis=1)
            for meeting in meetings
        }
        self.start_frames = start_frames
        self.thresholds: dict[tuple[str, str], float] = {}

    def directory(self, experiment: str, guide: str) -> Path:
        return self.root / experiment / "evaluation" / guide

    def threshold(self, experiment: str, guide: str) -> float:
        """Shift threshold chosen using events after T0 in dev."""

        if (experiment, guide) not in self.thresholds:
            path = self.directory(experiment, guide) / "dev.json"
            records = json.loads(path.read_text(encoding="utf-8"))["records"]
            self.thresholds[experiment, guide] = tune_threshold(
                [r for r in records if r["frame"] >= self.dev_t0[r["meeting"]]]
            )
        return self.thresholds[experiment, guide]

    def seeds_of(self, drop: float) -> list[int]:
        return [0] if drop in (0.0, 1.0) else self.seeds

    def statistics(
        self, experiment: str, guide: str, drop: float, seed: int, part: str
    ) -> tuple[np.ndarray, list[tuple[str, int]]]:
        """Per-meeting sufficient statistics of the events in ``part`` and the events' (meeting,
        decision point).

        ``part`` is ``post`` (after T0), ``pre`` (before T0), ``seen``, or ``unseen``. For the loop,
        append 3 columns at the end for true positives, false positives, and false negatives of
        speech segments after T0 (0 for others).
        """

        directory = self.directory(experiment, guide)
        records = json.loads(
            (directory / f"drop{drop}_seed{seed}.json").read_text(encoding="utf-8")
        )["records"]
        selected = [r for r in records if self._selected(r, part)]
        rows = event_statistics(selected, self.threshold(experiment, guide), self.names)
        vad = np.zeros((len(self.names), 3))
        if guide == "loop" and part == "post":
            activity = np.load(directory / f"drop{drop}_seed{seed}.activity.npz")
            for index, name in enumerate(self.names):
                first = self.t0[name]
                truth = np.array(self.meetings[name].activity)[:MAX_SPEAKERS, first:]
                predicted = activity[name][:MAX_SPEAKERS, first:]
                vad[index] = [
                    (predicted & truth).sum(),
                    (predicted & ~truth).sum(),
                    (~predicted & truth).sum(),
                ]
        keys = [(r["meeting"], r["frame"]) for r in selected]
        return np.concatenate([rows, vad], axis=1), keys

    def _selected(self, record: dict[str, object], part: str) -> bool:
        name, frame = record["meeting"], record["frame"]
        after = frame >= self.t0[name]
        if part == "post":
            return after
        if part == "pre":
            return not after
        visible = np.array(self.meetings[name].visible)
        missing = [k for k in (record["previous"], record["following"]) if not visible[k, frame]]
        if not after or not missing:
            return False
        seen = all(self.seen_frames[name][k, frame] >= self.start_frames for k in missing)
        return seen == (part == "seen")


def measure(statistics: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the 5 metrics and the speech-segment F1 from sufficient statistics (metric columns
    and the 3 speech-segment columns)."""

    return {**metrics(statistics[..., :-3]), "vad": vad_f1(statistics[..., -3:])}


def summarize(pooled: dict[str, np.ndarray], baseline: str) -> dict[str, object]:
    """Collect per-method metrics and permutation tests of each method − ``baseline`` (metrics
    without values are skipped)."""

    table = {
        name: {key: float(value) for key, value in measure(rows.sum(0)).items()}
        for name, rows in pooled.items()
    }
    tests = {}
    for name, rows in pooled.items():
        if name != baseline:
            result = permutation_test(pooled[baseline], rows, measure)
            tests[f"{name} - {baseline}"] = {
                key: value for key, value in result.items() if np.isfinite(value[0])
            }
    return {"table": table, "tests": tests}


@jaxtyped(typechecker=beartype)
def aggregate(config: DictConfig) -> dict[str, object]:
    """Compute and save the numbers for the paper's tables and figure.

    Args:
        config: Hydra-resolved config.

    Returns:
        Contents saved to ``paper.json``.

    Raises:
        ValueError: If the events of the methods being compared do not match.
    """

    settings = config.aggregate
    shards = Path(config.meetings.root) / "shards"
    latents, asd = Path(config.mimi_latents.root), Path(config.asd.root)
    excluded = set(config.evaluate.exclude_meetings)

    def meetings_of(split: str) -> list[Meeting]:
        loaded = load_meetings(sorted((shards / split).glob("*.tar")), latents, asd)
        return [meeting for meeting in loaded if meeting.name not in excluded]

    runs = Runs(
        Path(settings.experiments_root),
        meetings_of("dev"),
        meetings_of("eval"),
        config.evaluate.start_frames,
        list(config.evaluate.drop_seeds),
    )

    def pooled(
        sources: dict[str, tuple[str, str]],
        drops: list[float],
        part: str,
        seeds: list[int] | None = None,
    ) -> tuple[dict[str, np.ndarray], int]:
        rows: dict[str, np.ndarray] = {}
        keys: dict[str, list] = {}
        for name, (experiment, guide) in sources.items():
            for drop in drops:
                for seed in seeds or runs.seeds_of(drop):
                    statistics, events = runs.statistics(experiment, guide, drop, seed, part)
                    rows[name] = rows.get(name, 0) + statistics
                    keys.setdefault(name, []).extend(events)
        reference = next(iter(keys.values()))
        if any(events != reference for events in keys.values()):
            raise ValueError(f"methods do not share the same events ({part}, {drops})")
        return rows, len(reference)

    drops = [round(float(drop), 1) for drop in config.evaluate.face_drops]
    results: dict[str, object] = {"overall": {}}
    for drop in drops:
        rows, events = pooled(METHODS, [drop], "post")
        summary = summarize(rows, "MuVAP")
        results["overall"][str(drop)] = {"seeds": runs.seeds_of(drop), "events": events, **summary}
        logger.info("drop %s: %d events", drop, events)
    for part in ("pre", "seen", "unseen"):
        rows, events = pooled(METHODS, [0.0], part)
        results[{"pre": "before_t0"}.get(part, part)] = {
            "events": events,
            **summarize(rows, "MuVAP"),
        }
    results["ablation"] = {}
    for guide in ("oracle", "loop"):
        sources = {name: (experiment, guide) for name, experiment in ABLATIONS.items()}
        if not all(runs.directory(*source).exists() for source in sources.values()):
            logger.info("Skipping the ablation (%s): not evaluated", guide)
            continue
        rows, events = pooled(sources, drops, "post", seeds=[0])
        results["ablation"][guide] = {"events": events, **summarize(rows, "gMuVAP")}

    output_dir = Path(settings.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "paper.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (output_dir / "paper.md").write_text(markdown(results), encoding="utf-8")
    if len(drops) > 1:
        plot(results, drops, output_dir / "results_drop.pdf")
    logger.info("Saved the results to %s", output_dir)
    return results


def _cell(summary: dict[str, object], name: str, key: str, baseline_test: bool) -> str:
    value = f"{100 * summary['table'][name][key]:.1f}"
    test = summary["tests"].get(f"{name} - MuVAP" if baseline_test else f"{name} - gMuVAP")
    if test is not None and key in test and test[key][1] < 0.05:
        value += "*"
    return value


@jaxtyped(typechecker=beartype)
def markdown(results: dict[str, object]) -> str:
    """Render the paper's 2 tables as Markdown (values in %, ``*``: permutation test p < 0.05)."""

    lines = ["## Overall (TABLE II)", ""]
    sections = [
        (f"Drop {drop}", results["overall"][str(drop)])
        for drop in (0.0, 0.5, 1.0)
        if str(drop) in results["overall"]
    ]
    sections += [
        (f"Before T0 ({results['before_t0']['events']} events)", results["before_t0"]),
        (f"Seen ({results['seen']['events']} events)", results["seen"]),
        (f"Unseen ({results['unseen']['events']} events)", results["unseen"]),
    ]
    for title, summary in sections:
        lines += [
            f"### {title}",
            "",
            "| Method | F1 | Cur. | S/H (Shift/Hold) |",
            "|---|---|---|---|",
        ]
        for name in METHODS:
            f1, current = _cell(summary, name, "f1", True), _cell(summary, name, "cur", True)
            sh = _cell(summary, name, "sh", True)
            shift, hold = _cell(summary, name, "shift", True), _cell(summary, name, "hold", True)
            lines.append(f"| {name} | {f1} | {current} | {sh} ({shift}/{hold}) |")
        lines.append("")
    if results["ablation"]:
        pooled = ", ".join(results["overall"])
        lines += [f"## Ablation of profile dropouts (TABLE III, drops {pooled} pooled)", ""]
    for guide, summary in results["ablation"].items():
        lines += [
            f"### {guide} ({summary['events']} events)",
            "",
            "| Model | " + " | ".join(METRICS) + " | VAD F1 |",
            "|---" * (len(METRICS) + 2) + "|",
        ]
        for name in ABLATIONS:
            cells = [_cell(summary, name, key, False) for key in METRICS]
            vad = _cell(summary, name, "vad", False) if guide == "loop" else "-"
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {vad} |")
        lines.append("")
    return "\n".join(lines)


@jaxtyped(typechecker=beartype)
def plot(results: dict[str, object], drops: list[float], path: Path) -> None:
    """Draw and save the 3 metrics versus the face-drop ratio (Fig. 2) at single-column width."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Colors, markers, and line styles. Markers make them distinguishable in black-and-white
    # printing.
    styles = {
        "MuVAP": ("#2a78d6", "o", "-"),
        "gMuVAP (loop)": ("#eb6834", "s", "-"),
        "gMuVAP (oracle)": ("#1baf7a", "^", "--"),
    }
    panels = [("f1", "(a) GVAP F1"), ("cur", "(b) Current Spk."), ("sh", "(c) S/H Acc.")]
    plt.rcParams.update(
        {"font.family": "serif", "font.size": 6.5, "axes.linewidth": 0.6, "pdf.fonttype": 42}
    )
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.3), sharey=True)
    for ax, (key, title) in zip(axes, panels, strict=True):
        for name, (color, marker, line) in styles.items():
            values = [results["overall"][str(drop)]["table"][name][key] for drop in drops]
            ax.plot(drops, values, color=color, marker=marker, ls=line, lw=0.9, ms=2.5, label=name)
        ax.set_title(title, fontsize=6.5, pad=3)
        ax.set_xlabel("Drop ratio", labelpad=1)
        ax.tick_params(length=2, pad=1.5)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
        ax.grid(color="#e1e0d9", lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylim(0.2, 1.0)
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
        handlelength=2.2,
        columnspacing=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.6)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
@jaxtyped(typechecker=beartype)
def main(config: DictConfig) -> None:
    """Aggregate with the settings in ``config.aggregate``.

    Args:
        config: Hydra-resolved config.
    """

    aggregate(config)


if __name__ == "__main__":
    main()
