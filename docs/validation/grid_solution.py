#!/usr/bin/env python3
# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Compare a safety zone solved on a grid with simulated motions, to show what the resolution of the grid costs.

Topan et al., "Interaction-Dynamics-Aware Perception Zones for Obstacle Detection Safety Evaluation" (IV 2022), compute the
safety zone by solving a Hamilton-Jacobi reachability problem on a grid over the relative position and heading and the speeds
of both vehicles. This script solves it for their case of two vehicles driving towards each other at 5 m/s (Fig. 4a), with
the toolbox they used and their parameters (Table II), on grids of different spacings, and compares the zone with the positions
from which simulated motions within the same limits collide. Any of these positions the zone leaves out is an error of the grid.

Requires ``pip install hj-reachability``, prints the table of ``docs/DETECTION_SAFETY.md`` and takes some ten minutes::

    PYTHONPATH=autonomy_evaluation python3 docs/validation/grid_solution.py
"""

from __future__ import annotations

import math
from typing import Callable, Tuple

import hj_reachability as hj
import jax.numpy as jnp
import numpy as np
from occupancy import CELL, cell_positions, colliding_positions
from tests.evaluations.perception.object_detection.motions import drive, STEP, turned

SPEED = 5.0  # of both vehicles
MAX_SPEED = 20.0
REACTION_TIME = 0.5
DECELERATION = 3.5  # of the ego vehicle, once it has reacted
ACCELERATION = 4.5  # of the other vehicle, in both directions
WHEELBASE = 3.0
MAX_CURVATURE = math.tan(math.radians(10.0)) / WHEELBASE
SIZE = (4.5, 2.5)
AXLE_OFFSET = 0.5 * WHEELBASE  # the overhangs at the front and the rear are taken as equal

# Spacing of the relative position in meters and number of relative headings
GRIDS = ((5.0, 20), (2.5, 20), (1.25, 36))
# Region of the relative position in the frame of the rear axle of the ego vehicle, which holds the zone of this case
LOWER, UPPER = (-15.0, -25.0), (40.0, 25.0)


class RelativeDynamics(hj.ControlAndDisturbanceAffineDynamics):
    """Motion of the other vehicle relative to the ego vehicle, both steered towards a collision (Eq. 4 of the paper)."""

    def __init__(self, ego_acceleration: float) -> None:
        """Set the acceleration of the ego vehicle, and the limits of the curvature of both and of the other's acceleration."""
        ego = hj.sets.Box(jnp.array([-MAX_CURVATURE, ego_acceleration]), jnp.array([MAX_CURVATURE, ego_acceleration]))
        other = hj.sets.Box(jnp.array([-MAX_CURVATURE, -ACCELERATION]), jnp.array([MAX_CURVATURE, ACCELERATION]))
        super().__init__("min", "min", ego, other)

    def open_loop_dynamics(self, state: jnp.ndarray, _: float) -> jnp.ndarray:
        """Return the change of the state while both drive straight on at constant speed."""
        _, _, yaw, ego_speed, speed = state
        return jnp.array([speed * jnp.cos(yaw) - ego_speed, speed * jnp.sin(yaw), 0.0, 0.0, 0.0])

    def control_jacobian(self, state: jnp.ndarray, _: float) -> jnp.ndarray:
        """Return the effect of the curvature and the acceleration of the ego vehicle."""
        x, y, _, ego_speed, _ = state
        return jnp.array([[y * ego_speed, 0.0], [-x * ego_speed, 0.0], [-ego_speed, 0.0], [0.0, 1.0], [0.0, 0.0]])

    def disturbance_jacobian(self, state: jnp.ndarray, _: float) -> jnp.ndarray:
        """Return the effect of the curvature and the acceleration of the other vehicle."""
        return jnp.array([[0.0, 0.0], [0.0, 0.0], [state[4], 0.0], [0.0, 0.0], [0.0, 1.0]])


def signed_distance(x: np.ndarray, y: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Compute the distance of the footprints of both vehicles, negative by their penetration if they overlap.

    Args:
        x, y, yaw: Pose of the rear axle of the other vehicle relative to that of the ego vehicle.
    """

    def corners(center_x: np.ndarray, center_y: np.ndarray, heading: np.ndarray) -> np.ndarray:
        along, across = 0.5 * SIZE[0] * np.array([1, -1, -1, 1]), 0.5 * SIZE[1] * np.array([1, 1, -1, -1])
        cos, sin = np.cos(heading)[..., None], np.sin(heading)[..., None]
        return np.stack([center_x[..., None] + along * cos - across * sin, center_y[..., None] + along * sin + across * cos], -1)

    def to_rectangle(points: np.ndarray, center: Tuple[np.ndarray, np.ndarray], heading: np.ndarray) -> np.ndarray:
        dx, dy = points[..., 0] - center[0][..., None], points[..., 1] - center[1][..., None]
        cos, sin = np.cos(heading)[..., None], np.sin(heading)[..., None]
        beyond = np.abs(cos * dx + sin * dy) - 0.5 * SIZE[0], np.abs(cos * dy - sin * dx) - 0.5 * SIZE[1]
        return np.hypot(np.maximum(beyond[0], 0.0), np.maximum(beyond[1], 0.0)).min(-1)

    zero = np.zeros_like(x)
    ego_center, center = (zero + AXLE_OFFSET, zero), (x + AXLE_OFFSET * np.cos(yaw), y + AXLE_OFFSET * np.sin(yaw))
    ego_corners, other_corners = corners(*ego_center, zero), corners(*center, yaw)
    gaps = []
    for normal in (zero, zero + 0.5 * np.pi, yaw, yaw + 0.5 * np.pi):
        direction = np.stack([np.cos(normal), np.sin(normal)], -1)[..., None, :]
        of_ego, of_other = (ego_corners * direction).sum(-1), (other_corners * direction).sum(-1)
        gaps.append(np.maximum(of_other.min(-1) - of_ego.max(-1), of_ego.min(-1) - of_other.max(-1)))
    separation = np.max(gaps, axis=0)
    distance = np.minimum(to_rectangle(other_corners, ego_center, zero), to_rectangle(ego_corners, center, yaw))
    return np.where(separation > 0.0, distance, separation)


def solve(spacing: float, num_headings: int) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Solve the reachability problem on a grid, backwards in time over the braking and then the reaction of the ego vehicle.

    Returns:
        The value function over the relative position of the rear axles at the heading and the speeds of the case.
    """
    shape = tuple(round((upper - lower) / spacing) + 1 for lower, upper in zip(LOWER, UPPER))
    grid = hj.Grid.from_lattice_parameters_and_boundary_conditions(
        hj.sets.Box(np.array([*LOWER, -np.pi, 0.0, 0.0]), np.array([*UPPER, np.pi, 6.25, 15.0])),
        (*shape, num_headings, 6, 13),
        periodic_dims=2,
    )
    settings = hj.SolverSettings.with_accuracy("high", hamiltonian_postprocessor=hj.solver.backwards_reachable_tube)
    relative = np.asarray(grid.states)[..., 0, 0, :3]
    values = signed_distance(relative[..., 0], relative[..., 1], relative[..., 2])[..., None, None]
    values = jnp.asarray(np.broadcast_to(values, grid.shape), dtype=jnp.float32)

    # the ego vehicle brakes for as long as its speed takes to come to a stop, so each speed is read at a time of its own
    braked, elapsed = np.array(values), 0.0
    ego_speeds = np.asarray(grid.coordinate_vectors[3])
    for index, ego_speed in enumerate(ego_speeds):
        stopping_time = float(ego_speed) / DECELERATION
        if stopping_time > elapsed:
            values = hj.step(
                settings, RelativeDynamics(-DECELERATION), grid, -elapsed, values, -stopping_time, progress_bar=False
            )
            elapsed = stopping_time
        braked[..., index, :] = np.asarray(values)[..., index, :]
    reacted = hj.step(settings, RelativeDynamics(0.0), grid, 0.0, jnp.asarray(braked), -REACTION_TIME, progress_bar=False)

    # the heading of the case, half a turn, and both speeds are nodes of the grid
    speeds = np.asarray(grid.coordinate_vectors[4])
    at_case = np.asarray(reacted)[:, :, 0, int(np.argmin(abs(ego_speeds - SPEED))), int(np.argmin(abs(speeds - SPEED)))]
    axes = [np.asarray(grid.coordinate_vectors[axis]) for axis in (0, 1)]

    def interpolate(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        along_y = np.array([np.interp(y, axes[1], row, left=np.nan, right=np.nan) for row in at_case])
        return np.array([np.interp(value, axes[0], along_y[:, i], left=np.nan, right=np.nan) for i, value in enumerate(x)])

    return interpolate


def simulate(number: int = 40000) -> np.ndarray:
    """Find the positions of the center of the other vehicle from which simulated motions of both vehicles collide."""
    rng = np.random.default_rng(2026)
    seconds = REACTION_TIME + SPEED / DECELERATION
    num_steps, speed, offset = int(seconds / STEP), np.full(number, SPEED), np.full(number, AXLE_OFFSET)
    chosen = rng.choice([ACCELERATION, 0.0, -ACCELERATION], (2, number), p=[0.6, 0.2, 0.2])
    switch = rng.integers(0, num_steps + 1, number)

    def respond(step: int, _: np.ndarray) -> np.ndarray:
        return np.full(number, 0.0 if (step + 1) * STEP <= REACTION_TIME + 1e-9 else -DECELERATION)

    def approach(step: int, current: np.ndarray) -> np.ndarray:
        return np.minimum(np.where(step < switch, chosen[0], chosen[1]), (MAX_SPEED - current) / STEP)

    ego, other = (
        drive(rng, speed, accelerate, lambda _: math.inf, 1.0 / MAX_CURVATURE, offset, num_steps)
        for accelerate in (respond, approach)
    )
    return colliding_positions(ego, SIZE, turned(other, math.pi), SIZE)


def main() -> None:
    """Solve the case on all grids and print what they leave out."""
    collides = simulate()
    x, y = cell_positions()
    # the rear axle of the other vehicle, which drives towards the ego vehicle, lies behind its center
    axle_x, axle_y = x[collides] + 2.0 * AXLE_OFFSET, y[collides]
    print(f"Simulated motions collide from {collides.sum() * CELL**2:.0f} m²\n")
    print("| Spacing | Grid points | Left out |")
    print("| --- | --- | --- |")
    for spacing, num_headings in GRIDS:
        values = solve(spacing, num_headings)(axle_x, axle_y)
        points = [*(round((upper - lower) / spacing) + 1 for lower, upper in zip(LOWER, UPPER)), num_headings, 6, 13]
        left_out = float((values > 0.0).mean())
        print(f"| {spacing} m, {360 // num_headings}° | {'×'.join(map(str, points))} | {left_out:.0%} |", flush=True)


if __name__ == "__main__":
    main()
