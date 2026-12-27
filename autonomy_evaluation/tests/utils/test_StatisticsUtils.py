# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the exact confidence bounds of rates and shares.

The expected values are those of the quantiles of the chi-squared and the beta distribution the bounds are usually computed
from, i.e. ``scipy.stats.chi2.ppf(c, 2 * (n + 1)) / 2`` and ``scipy.stats.beta.ppf(1 - c, k, n - k + 1)``.
"""

from __future__ import annotations

import math

import pytest
from autonomy_evaluation.utils.StatisticsUtils import StatisticsUtils


class TestMaxExpectedEvents:
    """Tests the upper bound on the expected number of events."""

    @pytest.mark.parametrize(
        "num_events, confidence, bound",
        [
            (0, 0.95, 2.9957322735539895),  # the rule of three
            (0, 0.5, 0.6931471805599455),
            (1, 0.95, 4.743864518390577),
            (5, 0.95, 10.513034908741535),
            (5, 0.99, 13.108483652767926),
            (100, 0.95, 118.07927278209706),
        ],
    )
    def test_is_the_exact_poisson_bound(self, num_events, confidence, bound):
        """The bound is that of Garwood."""
        assert StatisticsUtils.max_expected_events(num_events, confidence) == pytest.approx(bound, rel=1e-9)

    def test_holds_for_many_events(self):
        """The probabilities of thousands of events stay within the range of a float, near the normal approximation."""
        assert StatisticsUtils.max_expected_events(20000, 0.95) == pytest.approx(20000 + 1.645 * math.sqrt(20000), rel=1e-3)


class TestMinShare:
    """Tests the lower bound on a share."""

    @pytest.mark.parametrize(
        "num_successes, num_trials, confidence, bound",
        [
            (59, 59, 0.95, 0.9504923901117731),  # 59 successes in a row show 95 % with a confidence of 95 %
            (10, 10, 0.95, 0.7411344491069478),
            (8, 10, 0.95, 0.49309869893679764),
            (990, 1000, 0.95, 0.9830968248794375),
            (1, 2, 0.5, 0.2928932188134526),
        ],
    )
    def test_is_the_exact_binomial_bound(self, num_successes, num_trials, confidence, bound):
        """The bound is that of Clopper and Pearson."""
        assert StatisticsUtils.min_share(num_successes, num_trials, confidence) == pytest.approx(bound, rel=1e-9)

    def test_no_success_shows_nothing(self):
        """Without any success, the share may be 0."""
        assert StatisticsUtils.min_share(0, 5, 0.95) == 0.0
