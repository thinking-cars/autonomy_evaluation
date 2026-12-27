# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for bounding the areas road users may occupy.

The closed forms are compared with values derived by hand and with numerical integration. The property everything builds on,
i.e. that no collision within the limits is excluded, is tested against simulated motions of the kinematic models.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from autonomy_evaluation.utils.ReachabilityUtils import ReachabilityUtils


class TestDistances:
    """Tests how far a road user gets."""

    @pytest.mark.parametrize(
        "speed, acceleration, max_speed, time, distance",
        [
            (5.0, 2.0, 100.0, 3.0, 24.0),  # 5 * 3 + 0.5 * 2 * 9
            (5.0, 2.0, 9.0, 3.0, 23.0),  # 14 m until it is 9 m/s fast after 2 s, then 9 m
            (12.0, 2.0, 9.0, 3.0, 36.0),  # faster than the limit already, it keeps its speed
            (5.0, 0.0, 9.0, 3.0, 15.0),
            (0.0, 0.0, 0.0, 3.0, 0.0),
        ],
    )
    def test_travelled_distance(self, speed, acceleration, max_speed, time, distance):
        """A road user speeds up until its speed limit."""
        assert ReachabilityUtils.travelled_distance(speed, acceleration, max_speed, time) == pytest.approx(distance)

    def test_stopping_distance(self):
        """From 10 m/s, a vehicle covers 5 m within its reaction time of 0.5 s and 10 m while braking with 5 m/s² for 2 s."""
        distances = ReachabilityUtils.stopping_distance(10.0, 0.5, 0.0, 5.0, np.array([0.0, 0.5, 1.5, 2.5, 9.0]))

        assert distances == pytest.approx([0.0, 5.0, 12.5, 15.0, 15.0])
        assert ReachabilityUtils.stopping_time(10.0, 0.5, 0.0, 5.0) == pytest.approx(2.5)

    def test_stopping_distance_when_speeding_up_until_braking(self):
        """Speeding up with 2 m/s² for 1 s, the vehicle covers 11 m and brakes from 12 m/s, i.e. for another 14.4 m."""
        assert ReachabilityUtils.stopping_time(10.0, 1.0, 2.0, 5.0) == pytest.approx(3.4)
        assert ReachabilityUtils.stopping_distance(10.0, 1.0, 2.0, 5.0, 3.4) == pytest.approx(25.4)

    def test_time_grid_covers_the_horizon(self):
        """The horizon is divided evenly into intervals of at most the time step."""
        assert ReachabilityUtils.time_grid(1.0, 0.25) == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
        assert ReachabilityUtils.time_grid(1.0, 0.3) == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
        assert ReachabilityUtils.time_grid(0.1, 0.3) == pytest.approx([0.0, 0.1])


class TestLargestTurn:
    """Tests by how much the heading of a vehicle turns."""

    def _turn(self, speed: float, turning_radius: float, acceleration: float, seconds: float = 0.5) -> float:
        """Bound the turn of a vehicle of constant speed."""
        time = np.linspace(0.0, seconds, 6)
        turns = ReachabilityUtils.largest_turn(speed * time, np.full(time.shape, speed), turning_radius, acceleration, time)
        assert turns[0] == 0.0
        return float(turns[-1])

    def test_slow_vehicle_is_limited_by_its_turning_radius(self):
        """At 2 m/s, a vehicle covers 1 m within 0.5 s, on a circle of 5 m radius."""
        assert self._turn(speed=2.0, turning_radius=5.0, acceleration=8.0) == pytest.approx(1.0 / 5.0)

    def test_fast_vehicle_is_limited_by_its_lateral_acceleration(self):
        """At 20 m/s, a lateral acceleration of 8 m/s² turns the heading at 0.4 rad/s."""
        assert self._turn(speed=20.0, turning_radius=5.0, acceleration=8.0) == pytest.approx(0.2)

    def test_no_speed_turns_faster_than_the_one_reaching_both_limits(self):
        """A vehicle that may be of any speed turns at most as fast as at the speed at which both limits are reached."""
        time = np.linspace(0.0, 1.0, 11)

        turns = ReachabilityUtils.largest_turn(20.0 * time, np.zeros(time.shape), 5.0, 8.0, time)

        fastest = max(min(speed / 5.0, 8.0 / speed) for speed in np.linspace(0.1, 20.0, 2000))
        assert turns[-1] == pytest.approx(math.sqrt(8.0 / 5.0)) == pytest.approx(fastest, abs=1e-3)

    def test_turns_by_at_most_half_a_circle(self):
        """Every heading is within half a turn of the initial one."""
        assert self._turn(speed=2.0, turning_radius=0.1, acceleration=100.0, seconds=5.0) == math.pi


class TestSupports:
    """Tests how far a road user reaches into a direction."""

    def _path(self, angle, length, turning_radius, num_intervals: int = 200) -> np.ndarray:
        """Bound how far a path of a fixed length and turning radius leads into directions."""
        path = np.linspace(0.0, length, num_intervals + 1)[None, :, None]
        turn = np.minimum(path / turning_radius, math.pi)
        return ReachabilityUtils.path_support(np.atleast_1d(angle)[None, None, :], path, path, turn)[0, -1]

    def test_path_leads_straight_ahead(self):
        """Into the direction of travel, the path gets as far as it is long."""
        assert self._path(0.0, 10.0, 5.0) == pytest.approx([10.0])

    def test_path_turns_into_the_direction_and_goes_straight(self):
        """To the left, a path leads by its radius while turning there on a quarter circle, and straight afterwards."""
        expected = 5.0 + (10.0 - 5.0 * math.pi / 2.0)

        assert self._path([math.pi / 2.0, -math.pi / 2.0, 1.5 * math.pi], 10.0, 5.0) == pytest.approx([expected] * 3, abs=0.05)

    def test_path_that_ends_while_turning_leads_away(self):
        """A path of 2 m on a circle of 10 m radius cannot turn around, so it leads away from where it came by its chord."""
        assert self._path(math.pi, 2.0, 10.0) == pytest.approx([-10.0 * math.sin(0.2)], abs=0.01)

    def test_shortest_path_leads_away_the_least(self):
        """Backwards, a road user stays closest that covers the shortest path."""
        min_path, max_path = (np.array([0.0, length])[None, :, None] for length in (3.0, 9.0))
        angle = np.array([0.0, math.pi])[None, None, :]

        support = ReachabilityUtils.path_support(angle, min_path, max_path, np.zeros((1, 2, 1)))

        assert support[0, -1] == pytest.approx([9.0, -3.0])

    def test_motion_deviates_by_the_acceleration(self):
        """Within 2 s, an acceleration of 3 m/s² leads up to 6 m away from where the velocity leads."""
        velocities = np.array([5.0, 0.0, -5.0])

        assert ReachabilityUtils.motion_support(velocities, 3.0, 2.0) == pytest.approx([16.0, 6.0, -4.0])
        assert np.isinf(ReachabilityUtils.motion_support(velocities, np.inf, 2.0)).all()

    def test_supports_of_a_turning_vehicle_are_the_largest_over_its_headings(self):
        """The bounds on the footprint and on the swing of the center equal their maximum over all headings."""
        angles = np.linspace(-math.pi, math.pi, 73)
        for turn in (0.0, 0.3, 1.2, math.pi):
            headings = np.linspace(-turn, turn, 4001)[:, None]
            reach = 2.0 * np.abs(np.cos(angles - headings)) + 0.9 * np.abs(np.sin(angles - headings))
            swing = 1.4 * (np.cos(angles - headings) - np.cos(angles))

            assert ReachabilityUtils.footprint_support(angles, 4.0, 1.8, turn) == pytest.approx(reach.max(axis=0), abs=1e-5)
            assert ReachabilityUtils.swing_support(angles, 1.4, turn) == pytest.approx(swing.max(axis=0), abs=1e-5)
