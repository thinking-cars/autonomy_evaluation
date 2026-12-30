# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Temporal logic over the samples of a sequence: for how long a proposition holds, and whether it may.

Many requirements on a system are not about single samples, but about how long
a condition lasts, e.g. that no safety-critical object is missed for longer than
the downstream system tolerates. Signal temporal logic (STL, Maler and
Nickovic 2004) states them unambiguously. With the past operator *historically*,
``H[0,T] p`` holds at a time if ``p`` held throughout the last ``T`` seconds, and
with *always* ``G``, the requirement that ``p`` never persists for longer than
``T`` reads::

    G not H[0,T] p

A proposition is only known at the samples, so it is taken to hold from a sample
until the next one, the usual reading of a sampled signal in STL, and for one
sampling period after the last sample of the sequence. The times at which ``p``
holds then form episodes (:func:`episodes`), and the requirement is violated once
per episode that lasts longer than ``T`` (:func:`persisting`). A gap in the
samples prolongs the episode before it, as nothing shows that ``p`` ceased to
hold. The longest episode is the smallest ``T`` the requirement holds for, so ``T``
less its duration is the margin in seconds by which the requirement is satisfied
or, if negative, violated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

# Share of the sampling period by which an episode must exceed a duration to last longer than it, which absorbs the jitter
# of the stamps, e.g. of the 2 Hz key frames of a dataset
_JITTER = 0.25


@dataclass(frozen=True)
class Episode:
    """Time span over consecutive samples at which a proposition holds.

    Attributes:
        first, last: Positions of the first and the last sample within the sequence.
        duration: Seconds from the first sample until the one after the last.
    """

    first: int
    last: int
    duration: float


def episodes(holds: Sequence[int], stamps: Sequence[float], period: float) -> List[Episode]:
    """Join the consecutive samples at which a proposition holds into episodes.

    Args:
        holds: Positions of the samples at which the proposition holds within
            the sequence, in ascending order.
        stamps: Stamps of all samples of the sequence in seconds.
        period: Sampling period of the sequence in seconds, for which the last
            sample holds.

    Returns:
        The episodes in the order of time.

    >>> episodes([1, 2, 4], stamps=[0.0, 0.5, 1.0, 1.5, 2.0], period=0.5)
    [Episode(first=1, last=2, duration=1.0), Episode(first=4, last=4, duration=0.5)]
    """
    joined: List[Episode] = []
    first: Optional[int] = None
    for index, position in enumerate(holds):
        if first is None:
            first = position
        if index + 1 == len(holds) or holds[index + 1] != position + 1:
            end = stamps[position + 1] if position + 1 < len(stamps) else stamps[position] + period
            joined.append(Episode(first, position, end - stamps[first]))
            first = None
    return joined


def persisting(found: Sequence[Episode], tolerance: float, period: float) -> List[Episode]:
    """Select the episodes that violate ``G not H[0,tolerance] p``, i.e. that last longer than tolerated.

    Args:
        found: Episodes of the proposition ``p``.
        tolerance: Seconds for which ``p`` may hold.
        period: Sampling period of the sequence in seconds, whose jitter is
            absorbed by a quarter of it.

    Returns:
        The episodes lasting longer than ``tolerance``.
    """
    return [episode for episode in found if episode.duration > tolerance + _JITTER * period]
