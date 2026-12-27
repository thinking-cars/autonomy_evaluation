# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Positions from which simulated motions of two road users collide, the reference of the validation of the safety zone.

The footprints of all motions are rasterized at each time. Both road users collide if they start at positions relative to each
other for which the occupied cells overlap at some time, which their cross-correlation tells for all positions at once.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

#: Edge length in meters of the cells the footprints are rasterized into.
CELL = 0.5
#: Number of cells along both axes of the ground plane.
NUM_CELLS = 416


def occupied_cells(poses: np.ndarray, size: Tuple[float, float]) -> np.ndarray:
    """Find the cells whose centers the footprints of motions cover at a time.

    Args:
        poses: Poses ``(x, y, yaw)`` of the motions, of shape ``(3, n)``.
        size: Length and width of the footprint in meters.

    Returns:
        1 for each cell of the ground plane that is covered, else 0, with the origin in the middle.
    """
    reach = math.ceil(0.5 * math.hypot(*size) / CELL) + 1
    column, row = (steps.ravel() for steps in np.mgrid[-reach : reach + 1, -reach : reach + 1])
    columns, rows = (np.rint(poses[axis] / CELL).astype(int)[:, None] + steps for axis, steps in ((0, column), (1, row)))
    dx, dy = columns * CELL - poses[0][:, None], rows * CELL - poses[1][:, None]
    cos, sin = np.cos(poses[2])[:, None], np.sin(poses[2])[:, None]
    is_covered = (np.abs(cos * dx + sin * dy) <= 0.5 * size[0]) & (np.abs(cos * dy - sin * dx) <= 0.5 * size[1])
    columns, rows = columns[is_covered] + NUM_CELLS // 2, rows[is_covered] + NUM_CELLS // 2
    is_inside = (columns >= 0) & (columns < NUM_CELLS) & (rows >= 0) & (rows < NUM_CELLS)
    cells = np.zeros((NUM_CELLS, NUM_CELLS), dtype=np.float32)
    cells[columns[is_inside], rows[is_inside]] = 1.0
    return cells


def colliding_positions(
    ego: np.ndarray, ego_size: Tuple[float, float], motions: np.ndarray, size: Tuple[float, float], stride: int = 3
) -> np.ndarray:
    """Find the positions of an object relative to the ego vehicle from which any motion of it collides with any of the ego.

    Args:
        ego: Poses of the motions of the ego vehicle from the origin on, of shape ``(3, k + 1, n)``.
        ego_size: Length and width of the ego vehicle in meters.
        motions: Poses of the motions of the object from the origin on.
        size: Length and width of the object in meters.
        stride: Number of poses between two times that are compared; the last pose always is.

    Returns:
        Whether the motions collide for each cell of the ground plane the object may start in.
    """
    collides = np.zeros((NUM_CELLS, NUM_CELLS), dtype=bool)
    shape = (2 * NUM_CELLS, 2 * NUM_CELLS)
    last = ego.shape[1] - 1
    for step in {*range(0, last, stride), last}:
        of_ego = np.fft.rfft2(occupied_cells(ego[:, step], ego_size), shape)
        of_object = np.fft.rfft2(occupied_cells(motions[:, step], size), shape)
        overlap = np.fft.irfft2(of_ego * np.conj(of_object), shape)
        collides |= np.roll(overlap, (NUM_CELLS // 2, NUM_CELLS // 2), axis=(0, 1))[:NUM_CELLS, :NUM_CELLS] > 0.5
    return collides


def cell_positions() -> Tuple[np.ndarray, np.ndarray]:
    """Return the positions ``(x, y)`` of all cells of the ground plane in meters."""
    at = (np.arange(NUM_CELLS) - NUM_CELLS // 2) * CELL
    return tuple(np.meshgrid(at, at, indexing="ij"))
