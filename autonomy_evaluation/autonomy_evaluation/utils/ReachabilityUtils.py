# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Utility helpers bounding where road users can be, given only limits on how they move.

The area a road user may occupy at a time is the union of its footprints over
all motions within its limits. It is bounded here by its support function
``h(n)``, i.e. by how far it reaches at most into a direction ``n``:

- **Path** (``path_support``): a path of which the shortest and the longest
  length and the largest turn are known at every time.
- **Motion** (``motion_support``): an acceleration of a largest magnitude in
  any direction, i.e. the friction circle.
- **Swing** (``swing_support``): the center of a vehicle, which swings out as
  the vehicle turns, since it is the rear axle that follows the heading.
- **Footprint** (``footprint_support``): a rectangle whose heading deviates by
  an angle at most.

A road user keeps all of its limits at once, so it gets no farther into a
direction than the smaller one of the bounds on its path and its motion allows.
Two road users cannot collide at a time if a direction separates the areas they
may occupy then (``separation``). Every bound only ever overestimates the area,
so a separation that is found is certain, while a missing one does not prove that
a collision is possible. The derivations are given in ``docs/DETECTION_SAFETY.md``.

All helpers are vectorized with numpy over broadcastable arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# Number of directions, evenly spaced over the full circle, in which a separation is searched. Two points a distance d apart
# are separated in one of them by at least d * cos(pi / 36), i.e. by 99.6 % of d.
_NUM_DIRECTIONS = 36


@dataclass(frozen=True)
class Reach:
    """Road users and how far they may move until the times of a grid.

    A road user is either a vehicle as the kinematic single-track model describes
    it, i.e. its rear axle moves along its heading and its center lies ahead of
    it, or it moves its center into any direction, e.g. a pedestrian, which is a
    heading that may turn by ``pi`` at once.

    The states are arrays of shape ``(n,)`` or scalars, the paths and turns
    arrays of shape ``(n, k + 1)`` over the times or broadcastable to it, in
    ascending order and starting at the time 0.

    Attributes:
        x, y: BEV positions of the geometric centers in meters.
        yaw: Yaw angles of the footprints in radians.
        length, width: Extents of the footprints in meters.
        axle_offset: Largest distances of the geometric centers to the rear
            axles in meters, 0 for a road user without.
        vx, vy: Velocities in m/s, those of the rear axle for vehicles.
        acceleration: Largest magnitudes of the acceleration in any direction
            in m/s²; ``inf`` for a road user of unknown velocity, whose motion
            only its path bounds.
        direction: Directions of travel in radians.
        min_path, max_path: Shortest and longest path covered until each time in meters.
        turn: Largest angle by which the heading may have turned until each time in radians.
        opposite_path, opposite_turn: ``max_path`` and ``turn`` of a road user
            that may also set off against its direction, e.g. a parked vehicle;
            0 for one that does not.
    """

    x: Any
    y: Any
    yaw: Any
    length: Any
    width: Any
    axle_offset: Any
    vx: Any
    vy: Any
    acceleration: Any
    direction: Any
    min_path: Any
    max_path: Any
    turn: Any
    opposite_path: Any = 0.0
    opposite_turn: Any = 0.0


class ReachabilityUtils:
    """Static helpers bounding the areas road users may occupy, see the module docstring."""

    # ------------------------------------------------------------------
    # How far a road user gets and how much it turns
    # ------------------------------------------------------------------

    @staticmethod
    def travelled_distance(speed: Any, acceleration: Any, max_speed: Any, time: Any) -> np.ndarray:
        """Compute the distance a road user covers that speeds up until it reaches a speed limit.

        Args:
            speed: Initial speeds in m/s, at least 0.
            acceleration: Accelerations in m/s², at least 0.
            max_speed: Speeds in m/s beyond which the road user speeds up no
                further; a road user that is faster already keeps its speed.
            time: Times in seconds.

        Returns:
            The distances in meters.
        """
        speed, acceleration, time = (np.asarray(value, dtype=float) for value in (speed, acceleration, time))
        top_speed = np.maximum(max_speed, speed)
        gain = np.minimum(speed + acceleration * time, top_speed) - speed
        # distance at the top speed, less what is lost while speeding up towards it
        return (speed + gain) * time - 0.5 * gain * _divide(gain, acceleration, 0.0)

    @staticmethod
    def stopping_distance(speed: Any, reaction_time: float, acceleration: float, deceleration: Any, time: Any) -> np.ndarray:
        """Compute the distance a road user covers that speeds up during its reaction time and then brakes to a stop.

        Args:
            speed: Initial speeds in m/s, at least 0.
            reaction_time: Seconds until the road user starts to brake.
            acceleration: Acceleration during the reaction time in m/s².
            deceleration: Decelerations while braking in m/s², positive.
            time: Times in seconds.

        Returns:
            The distances in meters, constant once the road user stands still.
        """
        time = np.asarray(time, dtype=float)
        reacting = np.minimum(time, reaction_time)
        speed_at_braking = speed + acceleration * reaction_time
        braking = np.clip(time - reaction_time, 0.0, speed_at_braking / deceleration)
        return speed * reacting + 0.5 * acceleration * reacting**2 + speed_at_braking * braking - 0.5 * deceleration * braking**2

    @staticmethod
    def stopping_time(speed: float, reaction_time: float, acceleration: float, deceleration: float) -> float:
        """Compute the seconds until a road user stands still, see :meth:`stopping_distance`."""
        return reaction_time + (speed + acceleration * reaction_time) / deceleration

    @staticmethod
    def largest_turn(max_path: Any, min_speed: Any, turning_radius: Any, acceleration: Any, time: Any) -> np.ndarray:
        """Bound the angle by which the heading of a vehicle turns until the times of a grid.

        At a speed ``v``, the heading turns at a rate of at most ``v / R``, by
        the turning radius, and of at most ``a / v``, by the lateral
        acceleration, so at any speed of at most ``sqrt(a / R)``.

        Args:
            max_path: Longest path covered until each time in meters, of shape ``(n, k + 1)``.
            min_speed: Lowest speed at each time in m/s, not increasing, of shape ``(n, k + 1)``.
            turning_radius: Smallest turning radii in meters, positive, of shape ``(n, 1)``.
            acceleration: Largest lateral accelerations in m/s², of shape ``(n, 1)``.
            time: Times in seconds, of shape ``(k + 1,)``.

        Returns:
            The largest turn until each time in radians, at most ``pi``, of shape ``(n, k + 1)``.
        """
        elapsed = np.diff(time)
        by_radius = np.diff(max_path) / turning_radius
        by_acceleration = _divide(acceleration * elapsed, np.asarray(min_speed)[..., 1:], np.inf)
        at_any_speed = np.sqrt(acceleration / turning_radius) * elapsed
        turns = np.minimum(np.minimum(by_radius, by_acceleration), at_any_speed)
        return np.minimum(_accumulate(turns, axis=-1), np.pi)

    # ------------------------------------------------------------------
    # How far a road user reaches into a direction
    # ------------------------------------------------------------------

    @staticmethod
    def path_support(angle: Any, min_path: Any, max_path: Any, turn: Any) -> np.ndarray:
        """Bound how far a path has led into directions at the times of a grid.

        A path whose heading has turned by at most ``b`` leads by at most
        ``cos(max(a - b, 0))`` per meter into a direction at the angle ``a``.
        While that is positive, the longest path gets farthest into it, while it
        is negative, i.e. while the path still leads away, the shortest one. The
        largest turn of each time interval is that at its end.

        Args:
            angle: Angles between the directions and the initial heading of the
                path in radians, of shape ``(n, 1, d)``.
            min_path, max_path: Shortest and longest path covered until each
                time in meters, of shape ``(n, k + 1, 1)``.
            turn: Largest turn until each time in radians, of shape ``(n, k + 1, 1)``.

        Returns:
            The largest distances in meters the path has led into the directions,
            of shape ``(n, k + 1, d)``.
        """
        towards = np.cos(np.maximum(_absolute(angle) - np.asarray(turn)[..., 1:, :], 0.0))
        return _accumulate(np.maximum(np.diff(max_path, axis=-2) * towards, np.diff(min_path, axis=-2) * towards), axis=-2)

    @staticmethod
    def motion_support(velocity: Any, acceleration: Any, time: Any) -> np.ndarray:
        """Bound how far a road user of limited acceleration has got into a direction.

        Whatever its motion, a road user whose acceleration never exceeds ``a``
        is within ``a * t² / 2`` of where its initial velocity would have taken
        it at the time ``t``.

        Args:
            velocity: Initial velocities into the direction in m/s.
            acceleration: Largest magnitudes of the acceleration in m/s², ``inf`` without limit.
            time: Times in seconds.

        Returns:
            The largest distances in meters the road user has got into the direction.
        """
        limited = np.where(np.isfinite(acceleration), acceleration, 0.0)
        return np.where(np.isfinite(acceleration), velocity * time + 0.5 * limited * time**2, np.inf)

    @staticmethod
    def swing_support(angle: Any, axle_offset: Any, turn: Any) -> np.ndarray:
        """Bound how far the center of a vehicle swings into a direction as the vehicle turns about its rear axle.

        The center lies ``d`` ahead of the rear axle. If the heading has turned
        by at most ``b``, the center has got by at most
        ``d * (cos(max(a - b, 0)) - cos(a))`` farther into a direction at the
        angle ``a`` than the rear axle.

        Args:
            angle: Angles between the direction and the initial heading in radians.
            axle_offset: Largest distances of the center to the rear axle in meters.
            turn: Largest turns of the heading in radians.

        Returns:
            The largest distances in meters the center swings into the direction.
        """
        angle = _absolute(angle)
        return axle_offset * (np.cos(np.maximum(angle - turn, 0.0)) - np.cos(angle))

    @staticmethod
    def footprint_support(angle: Any, length: Any, width: Any, turn: Any) -> np.ndarray:
        """Compute how far a rectangle reaches into a direction from its center, if its heading may have turned.

        Args:
            angle: Angles between the direction and the initial heading of the rectangle in radians.
            length, width: Extents of the rectangle in meters.
            turn: Largest turns of the heading in radians.

        Returns:
            The largest distances in meters the rectangle reaches into the direction.
        """

        def reach(deviated: np.ndarray) -> np.ndarray:
            return 0.5 * length * np.abs(np.cos(deviated)) + 0.5 * width * np.abs(np.sin(deviated))

        # The reach is largest, i.e. half the diagonal, if a corner points into the direction. Rectangles look the same after
        # half a turn, so angles are compared modulo pi.
        corner = np.arctan2(width, length)
        to_corner = np.minimum(
            np.abs((angle - corner + 0.5 * np.pi) % np.pi - 0.5 * np.pi),
            np.abs((angle + corner + 0.5 * np.pi) % np.pi - 0.5 * np.pi),
        )
        largest = np.maximum(reach(angle - turn), reach(angle + turn))
        return np.where(to_corner <= turn, 0.5 * np.hypot(length, width), largest)

    # ------------------------------------------------------------------
    # Whether two road users can collide
    # ------------------------------------------------------------------

    @staticmethod
    def time_grid(horizon: float, time_step: float) -> np.ndarray:
        """Divide a time horizon into intervals of at most a time step.

        Args:
            horizon: Seconds to divide, positive.
            time_step: Largest length of an interval in seconds.

        Returns:
            The times in seconds between the intervals, from 0 to ``horizon``.
        """
        return np.linspace(0.0, horizon, max(1, math.ceil(horizon / time_step - 1e-9)) + 1)

    @staticmethod
    def separation(ego: Reach, objects: Reach, time: np.ndarray) -> np.ndarray:
        """Bound the distance the ego vehicle keeps from each object, whatever both do within their limits.

        During each time interval, the areas the ego vehicle and an object may
        occupy are apart by at least the largest gap any direction shows
        between them. A gap that is positive separates both areas for certain.

        Args:
            ego: The ego vehicle, a single road user.
            objects: The ``n`` objects.
            time: The times of the grid in seconds, of shape ``(k + 1,)``.

        Returns:
            The smallest gap over the time intervals in meters, of shape
            ``(n,)``. An object of a positive gap cannot collide with the ego
            vehicle within its limits; a gap of zero or less means that a
            collision cannot be excluded.
        """
        x, y, yaw = (np.asarray(value, dtype=float) for value in (objects.x, objects.y, objects.yaw))
        # the normals of both rectangles are among the directions, which makes the gap exact as long as nobody has moved
        around = float(ego.yaw) + np.arange(_NUM_DIRECTIONS) * (2.0 * np.pi / _NUM_DIRECTIONS)
        normals = yaw[:, None] + np.arange(4) * (0.5 * np.pi)
        angle = np.concatenate([np.broadcast_to(around, (x.size, _NUM_DIRECTIONS)), normals], axis=1)[:, None, :]
        apart = (x[:, None, None] - float(ego.x)) * np.cos(angle) + (y[:, None, None] - float(ego.y)) * np.sin(angle)
        gaps = apart - _occupancy_support(ego, angle, time) - _occupancy_support(objects, angle + np.pi, time)
        return gaps.max(axis=-1).min(axis=-1)


def _occupancy_support(reach: Reach, angle: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Bound how far the areas road users may occupy during time intervals reach into directions, from their positions.

    Args:
        reach: The road users, one or as many as the first axis of ``angle`` holds.
        angle: Directions in radians, of shape ``(n, 1, d)``.
        time: The ``k + 1`` times between the intervals in seconds.

    Returns:
        The bounds in meters, of shape ``(n, k, d)``.
    """

    def per_object(value: Any) -> np.ndarray:
        return np.asarray(value, dtype=float).reshape(-1, 1, 1)

    def per_time(value: Any) -> np.ndarray:
        value = np.atleast_2d(np.asarray(value, dtype=float))
        return np.broadcast_to(value, (value.shape[0], time.size))[..., None]

    def during_intervals(at_times: np.ndarray) -> np.ndarray:
        # a road user that gets farther away from a direction first and closer to it later is closest to it at an end of an
        # interval, which holds for the bounds on its path and its motion
        return np.maximum(at_times[:, :-1], at_times[:, 1:])

    to_travel = angle - per_object(reach.direction)
    along_path = during_intervals(
        ReachabilityUtils.path_support(to_travel, per_time(reach.min_path), per_time(reach.max_path), per_time(reach.turn))
    )
    opposite_path, opposite_turn = per_time(reach.opposite_path), per_time(reach.opposite_turn)
    against_travel = during_intervals(
        ReachabilityUtils.path_support(to_travel + np.pi, np.zeros_like(opposite_path), opposite_path, opposite_turn)
    )
    along_path = np.where(opposite_path[:, -1:] > 0.0, np.maximum(along_path, against_travel), along_path)
    velocity = per_object(reach.vx) * np.cos(angle) + per_object(reach.vy) * np.sin(angle)
    by_motion = during_intervals(ReachabilityUtils.motion_support(velocity, per_object(reach.acceleration), time[None, :, None]))
    to_heading = angle - per_object(reach.yaw)
    turn = np.maximum(per_time(reach.turn), opposite_turn)[:, 1:]
    swing = ReachabilityUtils.swing_support(to_heading, per_object(reach.axle_offset), turn)
    footprint = ReachabilityUtils.footprint_support(to_heading, per_object(reach.length), per_object(reach.width), turn)
    return np.minimum(along_path, by_motion) + swing + footprint


def _absolute(angle: Any) -> np.ndarray:
    """Return the magnitudes of angles, wrapped to at most ``pi``."""
    return np.abs((np.asarray(angle, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi)


def _divide(dividend: Any, divisor: Any, by_zero: float) -> np.ndarray:
    """Divide by divisors of at least 0, returning a value of choice where they are 0."""
    dividend, divisor = np.broadcast_arrays(np.asarray(dividend, dtype=float), np.asarray(divisor, dtype=float))
    return np.divide(dividend, divisor, out=np.full(dividend.shape, by_zero), where=divisor > 0.0)


def _accumulate(steps: np.ndarray, axis: int) -> np.ndarray:
    """Sum up the steps of consecutive time intervals to the values at the times between them, starting with 0."""
    start = np.zeros_like(np.take(steps, [0], axis=axis))
    return np.concatenate([start, np.cumsum(steps, axis=axis)], axis=axis)
