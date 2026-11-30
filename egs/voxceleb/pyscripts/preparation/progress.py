# SPDX-License-Identifier: Apache-2.0

"""Log iteration progress at info level at regular time intervals instead of using tqdm."""

import logging
import time
from collections.abc import Iterable, Iterator
from datetime import timedelta
from typing import TypeVar

from beartype import beartype
from jaxtyping import jaxtyped

logger = logging.getLogger(__name__)

T = TypeVar("T")


@jaxtyped(typechecker=beartype)
def log_progress(
    items: Iterable[T],
    description: str,
    unit: str,
    total: int | None = None,
    interval_seconds: float = 60.0,
) -> Iterator[T]:
    """Return ``items`` unchanged while logging progress every ``interval_seconds`` and at the end.

    Args:
        items: Sequence to iterate over.
        description: Name of the processing step prefixed to the log.
        unit: Unit of one element (used for displaying speed).
        total: Number of elements. If ``None``, the fraction and remaining time are not shown.
        interval_seconds: Interval between logs [s].

    Yields:
        Each element of ``items``.
    """

    start = last = time.monotonic()
    done = 0
    for item in items:
        yield item
        done += 1
        now = time.monotonic()
        if now - last >= interval_seconds:
            last = now
            _log(description, unit, done, total, now - start)
    _log(description, unit, done, total, time.monotonic() - start)


def _log(description: str, unit: str, done: int, total: int | None, elapsed: float) -> None:
    rate = done / elapsed if elapsed > 0 else 0.0
    if total is None:
        logger.info(
            "%s: %d %s %.1f %s/s elapsed=%s",
            description,
            done,
            unit,
            rate,
            unit,
            timedelta(seconds=round(elapsed)),
        )
        return
    remaining = (total - done) / rate if rate > 0 else 0.0
    logger.info(
        "%s: %d/%d %s (%.1f%%) %.1f %s/s elapsed=%s eta=%s",
        description,
        done,
        total,
        unit,
        100 * done / total if total else 100.0,
        rate,
        unit,
        timedelta(seconds=round(elapsed)),
        timedelta(seconds=round(remaining)),
    )
