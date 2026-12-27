# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Simulated motions of road users within the limits of the safety zone, to validate the zone against.

Vehicles, among them the ego vehicle, move as the kinematic single-track model describes, all others into any direction. Their
controls are drawn at random, mostly at the limits, and change once, as the motions that get farthest have few such changes.
All motions start at the origin with a heading of 0; their poses are those of the geometric centers, as arrays of shape
``(3, k + 1, n)`` holding ``x``, ``y`` and ``yaw`` of ``n`` motions at the times ``0, STEP, ..., k * STEP``. The validation in
``docs/validation`` uses them, too.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Tuple

import numpy as np

#: Seconds between two poses of a simulated motion.
STEP = 0.02


def simulate_ego(
    rng: np.random.Generator,
    limits: Dict[str, float],
    reaction_time: float,
    speed: float,
    length: float,
    seconds: float,
    number: int,
) -> np.ndarray:
    """Simulate an ego vehicle that speeds up, keeps its speed or brakes until its reaction time is over, then brakes.

    Args:
        rng: Generator of the random controls.
        limits: Limits of the ego vehicle, see ``safety_zone.zone_defaults``.
        reaction_time: Seconds until it brakes at the latest.
        speed: Initial speed in m/s.
        length: Length of the vehicle in meters.
        seconds: Duration of the motions.
        number: Number of motions.

    Returns:
        The poses of the motions.
    """
    reacting = rng.choice([limits["max_acceleration"], 0.0, -limits["deceleration"]], number, p=[0.6, 0.2, 0.2])

    def accelerate(step: int, _: np.ndarray) -> np.ndarray:
        is_reacting = (step + 1) * STEP <= reaction_time + 1e-9
        return reacting if is_reacting else np.full(number, -limits["deceleration"])

    return drive(
        rng,
        np.full(number, speed),
        accelerate,
        lambda _: limits["max_lateral_acceleration"],
        limits["min_turning_radius"],
        rng.uniform(0.2, 0.5, number) * length,
        int(seconds / STEP),
    )


def simulate_vehicles(
    rng: np.random.Generator, limits: Dict[str, float], speed: np.ndarray, length: float, seconds: float
) -> np.ndarray:
    """Simulate vehicles that speed up, brake and steer within their friction circle; standing ones may back up.

    Args:
        rng: Generator of the random controls.
        limits: Limits of vehicles, see ``safety_zone.zone_defaults``.
        speed: Initial speed of each vehicle in m/s.
        length: Length of the vehicles in meters.
        seconds: Duration of the motions.

    Returns:
        The poses of the motions.
    """
    number, num_steps = speed.size, int(seconds / STEP)
    reverses = (speed < 0.5) & (rng.random(number) < 0.5) & (limits["max_reverse_speed"] > 0.0)
    top_speed = np.maximum(np.where(reverses, limits["max_reverse_speed"], limits["max_speed"]), speed)
    largest = limits["max_total_acceleration"]
    chosen = rng.choice([limits["max_acceleration"], 0.0, -largest], (2, number), p=[0.6, 0.2, 0.2])
    switch = rng.integers(0, num_steps + 1, number)

    def accelerate(step: int, current: np.ndarray) -> np.ndarray:
        return np.minimum(np.where(step < switch, chosen[0], chosen[1]), (top_speed - current) / STEP)

    def lateral_limit(acceleration: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(largest**2 - acceleration**2, 0.0))

    offset = rng.uniform(0.2, 0.5, number) * length
    offset = np.where(reverses, -offset, offset)
    x, y, yaw = drive(rng, speed, accelerate, lateral_limit, limits["min_turning_radius"], offset, num_steps)
    # driven backwards, a vehicle moves like one whose rear axle lies ahead of its center, turned around
    return np.where(reverses, np.array([-x, -y, yaw]), np.array([x, y, yaw]))


def simulate_walks(rng: np.random.Generator, limits: Dict[str, float], speed: np.ndarray, seconds: float) -> np.ndarray:
    """Simulate road users that speed up into any direction and turn their footprint any way, e.g. pedestrians.

    Args:
        rng: Generator of the random controls.
        limits: Limits of the type of road user, see ``safety_zone.zone_defaults``.
        speed: Initial speed of each road user in m/s.
        seconds: Duration of the motions.

    Returns:
        The poses of the motions.
    """
    number, num_steps = speed.size, int(seconds / STEP)
    directions = rng.uniform(-math.pi, math.pi, (2, number))
    switch = rng.integers(0, num_steps + 1, number)
    top_speed = np.maximum(limits["max_speed"], speed)
    velocity, position = np.array([speed, np.zeros(number)]), np.zeros((2, number))
    poses = [(*position, np.zeros(number))]
    for step in range(num_steps):
        direction = np.where(step < switch, directions[0], directions[1])
        change = limits["max_total_acceleration"] * STEP * np.array([np.cos(direction), np.sin(direction)])
        next_velocity = velocity + change
        next_velocity = next_velocity * np.minimum(top_speed / np.maximum(np.hypot(*next_velocity), 1e-9), 1.0)
        position = position + 0.5 * (velocity + next_velocity) * STEP
        velocity = next_velocity
        poses.append((*position, rng.uniform(-math.pi, math.pi, number)))
    return np.moveaxis(np.array(poses), 1, 0)


def turned(poses: np.ndarray, yaw: Any) -> np.ndarray:
    """Turn motions about the origin, i.e. into another initial heading."""
    cos, sin = np.cos(yaw), np.sin(yaw)
    return np.array([cos * poses[0] - sin * poses[1], sin * poses[0] + cos * poses[1], yaw + poses[2]])


def drive(
    rng: np.random.Generator,
    speed: np.ndarray,
    accelerate: Callable[[int, np.ndarray], np.ndarray],
    lateral_limit: Callable[[np.ndarray], Any],
    turning_radius: float,
    offset: np.ndarray,
    num_steps: int,
) -> np.ndarray:
    """Simulate vehicles as kinematic single-track models, steering mostly at full lock.

    Args:
        rng: Generator of the random steering.
        speed: Initial speeds in m/s.
        accelerate: Accelerations in m/s² at a step, given the step and the current speeds.
        lateral_limit: Largest lateral accelerations in m/s², given the accelerations.
        turning_radius: Smallest turning radius of the rear axles in meters.
        offset: Distances of the centers to the rear axles in meters, negative if the axle lies ahead.
        num_steps: Number of steps.

    Returns:
        The poses of the motions.
    """
    steering, switch = _steering(rng, speed.size, num_steps)
    x, y, yaw = -offset, np.zeros_like(offset), np.zeros_like(offset)
    poses = [(x + offset, y, yaw)]
    for step in range(num_steps):
        acceleration = accelerate(step, speed)
        next_speed = np.maximum(speed + acceleration * STEP, 0.0)
        mean_speed = 0.5 * (speed + next_speed)
        sharpest = np.minimum(1.0 / turning_radius, lateral_limit(acceleration) / np.maximum(mean_speed, 1e-9) ** 2)
        next_yaw = yaw + np.where(step < switch, steering[0], steering[1]) * sharpest * mean_speed * STEP
        heading = 0.5 * (yaw + next_yaw)
        x, y = x + mean_speed * np.cos(heading) * STEP, y + mean_speed * np.sin(heading) * STEP
        yaw, speed = next_yaw, next_speed
        poses.append((x + offset * np.cos(yaw), y + offset * np.sin(yaw), yaw))
    return np.moveaxis(np.array(poses), 1, 0)


def _steering(rng: np.random.Generator, number: int, num_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    """Draw the curvature before and after a random step, as share of the sharpest one, and that step."""
    return rng.choice([-1.0, 1.0, 0.0, 0.4], (2, number), p=[0.4, 0.4, 0.1, 0.1]), rng.integers(0, num_steps + 1, number)
