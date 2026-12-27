# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the temporal logic over the samples of a sequence."""

from __future__ import annotations

import random

import pytest
from autonomy_evaluation.evaluations.temporal_logic import Episode, episodes, persisting


class TestEpisodes:
    """Tests joining the samples at which a proposition holds into episodes."""

    def test_joins_consecutive_samples(self):
        """An episode lasts from its first sample until the one after its last."""
        found = episodes([1, 2, 4], stamps=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5], period=0.5)

        assert found == [Episode(first=1, last=2, duration=1.0), Episode(first=4, last=4, duration=0.5)]

    def test_last_sample_holds_for_a_sampling_period(self):
        """Nothing follows the last sample of a sequence, so it holds for one sampling period like any other."""
        assert episodes([1, 2], stamps=[0.0, 0.5, 1.0], period=0.5) == [Episode(first=1, last=2, duration=1.0)]

    def test_gap_prolongs_the_episode_before_it(self):
        """Without samples, nothing shows that the proposition ceased to hold."""
        assert episodes([0], stamps=[0.0, 2.0], period=0.5) == [Episode(first=0, last=0, duration=2.0)]

    def test_proposition_that_never_holds_has_no_episode(self):
        """No sample, no episode."""
        assert episodes([], stamps=[0.0, 0.5], period=0.5) == []


class TestPersisting:
    """Tests selecting the episodes that violate the requirement that a proposition does not persist."""

    @pytest.mark.parametrize("num_samples, violates", [(5, False), (6, True)])
    def test_an_episode_may_last_as_long_as_tolerated(self, num_samples, violates):
        """At 10 Hz, five samples last the tolerated 0.5 s, six last longer."""
        stamps = [0.1 * index for index in range(20)]

        found = episodes(range(3, 3 + num_samples), stamps, period=0.1)

        assert bool(persisting(found, tolerance=0.5, period=0.1)) == violates

    def test_absorbs_the_jitter_of_the_stamps(self):
        """The stamps of a 2 Hz dataset jitter by some hundredths of a second, which makes no episode last longer."""
        stamps = [0.0, 0.55, 1.05, 1.5]

        assert persisting(episodes([0], stamps, period=0.5), tolerance=0.5, period=0.5) == []
        assert len(persisting(episodes([0, 1], stamps, period=0.5), tolerance=0.5, period=0.5)) == 1

    def test_agrees_with_the_semantics_of_signal_temporal_logic(self):
        """The requirement is violated if and only if ``H[0,T] p`` holds at some time, i.e. ``p`` held for the last ``T``.

        The semantics are evaluated literally on a fine grid of times, on which ``p`` holds from each sample until the next one.
        """
        rng = random.Random(17)
        outcomes = []
        for _ in range(300):
            holds = [rng.random() < 0.7 for _ in range(12)]
            tolerance = rng.choice([0.05, 0.15, 0.25, 0.35, 0.55])  # between the multiples of the period
            stamps = [index / 10 for index in range(len(holds))]
            signal = [holds[step // 10] for step in range(10 * len(holds))]  # in steps of 10 ms
            window = round(100 * tolerance)
            violated = any(all(signal[step - window : step + 1]) for step in range(window, len(signal)))

            found = episodes([index for index, value in enumerate(holds) if value], stamps, period=0.1)

            assert bool(persisting(found, tolerance, period=0.1)) == violated
            outcomes.append(violated)
        assert 0 < sum(outcomes) < len(outcomes)
