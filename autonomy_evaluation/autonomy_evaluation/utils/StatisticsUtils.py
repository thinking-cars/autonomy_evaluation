# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Utility helpers bounding rates and shares by the evidence that was observed.

A measured rate or share is only as good as the number of observations behind
it: no failure in one hour does not show that there is none in a thousand.
The helpers compute exact one-sided confidence bounds, which hold for any
number of observations, also for none:

- **Events over time** (``max_expected_events``): largest expected number of
  Poisson distributed events, following Garwood (1936). Without any event at a
  confidence of 95 %, it is the 3.0 of the rule of three.
- **Shares** (``min_share``): smallest share of successes in independent
  trials, following Clopper and Pearson (1934).
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

# Halvings of the interval a bound is searched in, which resolve it to the precision of a float
_BISECTIONS = 100


class StatisticsUtils:
    """Static helpers computing exact one-sided confidence bounds, see the module docstring."""

    @staticmethod
    def max_expected_events(num_events: int, confidence: float) -> float:
        """Compute the largest expected number of events that the observed number is still plausible for.

        The bound is the mean ``m`` of the Poisson distribution under which at
        most the observed number of events occurs with a probability of
        ``1 - confidence``. Divided by the time observed, it bounds the rate of
        the events.

        Args:
            num_events: Observed number of events.
            confidence: Confidence of the bound, e.g. ``0.95``.

        Returns:
            The upper bound on the expected number of events.
        """
        counts = np.arange(num_events + 1)
        log_factorials = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, num_events + 1)))])

        def is_plausible(mean: float) -> bool:
            return _log_sum(counts * math.log(mean) - mean - log_factorials) > math.log(1.0 - confidence)

        upper = num_events + 1.0
        while is_plausible(upper):
            upper *= 2.0
        return _largest(is_plausible, upper)

    @staticmethod
    def min_share(num_successes: int, num_trials: int, confidence: float) -> float:
        """Compute the smallest share of successes that the observed number is still plausible for.

        The bound is the share ``p`` under which at least the observed number
        of successes occurs in the trials with a probability of
        ``1 - confidence``.

        Args:
            num_successes: Observed number of successes.
            num_trials: Number of independent trials, at least 1.
            confidence: Confidence of the bound, e.g. ``0.95``.

        Returns:
            The lower bound on the share, 0 without any success.
        """
        if num_successes == 0:
            return 0.0
        num_failures = num_trials - num_successes
        # logarithms of the binomial coefficients of 0 to num_failures failures
        failures = np.arange(num_failures + 1)
        log_coefficients = np.concatenate([[0.0], np.cumsum(np.log(num_trials - failures[:-1]) - np.log(failures[1:]))])

        def is_plausible(failure_share: float) -> bool:
            log_probabilities = (
                log_coefficients + failures * math.log(failure_share) + (num_trials - failures) * math.log1p(-failure_share)
            )
            return _log_sum(log_probabilities) > math.log(1.0 - confidence)

        return 1.0 - _largest(is_plausible, 1.0)


def _log_sum(log_values: np.ndarray) -> float:
    """Return the logarithm of the sum of values given by their logarithms, without leaving the range of a float."""
    largest = float(log_values.max())
    return largest + math.log(float(np.exp(log_values - largest).sum()))


def _largest(is_plausible: Callable[[float], bool], upper: float) -> float:
    """Find the largest plausible value between 0 and an implausible upper limit by bisection."""
    lower = 0.0
    for _ in range(_BISECTIONS):
        middle = 0.5 * (lower + upper)
        if not lower < middle < upper:
            break
        if is_plausible(middle):
            lower = middle
        else:
            upper = middle
    return upper
