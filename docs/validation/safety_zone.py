#!/usr/bin/env python3
# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Compare the safety zone with simulated motions, the reference it is validated against.

For the ego vehicle and an object of a heading and speed, the reference holds every position of the object from which a
simulated motion of it collides with a simulated motion of the ego vehicle. As simulated motions are a sample of all possible
ones, the exact zone is at least that large. The safety zone has to hold all of it, and should not be much larger.

Prints the table and writes the figure of ``docs/DETECTION_SAFETY.md``. Requires matplotlib besides the dependencies of the
package, whose tests hold the simulation of the motions, and takes some minutes::

    PYTHONPATH=autonomy_evaluation:$PYTHONPATH python3 docs/validation/safety_zone.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

import numpy as np
from autonomy_evaluation.evaluations.perception.object_detection.safety_zone import EgoMotion, separations, zone_defaults
from autonomy_evaluation.utils.ReachabilityUtils import ReachabilityUtils
from occupancy import CELL, cell_positions, colliding_positions
from tests.evaluations.perception.object_detection.motions import (
    simulate_ego,
    simulate_vehicles,
    simulate_walks,
    turned,
)

_FIGURE = Path(__file__).resolve().parents[1] / "assets" / "safety-zone.png"

# Number of simulated motions of each road user
NUM_MOTIONS = 20000
# Number of cells between two positions of the object that are compared
SPACING = 2

EGO_SIZE = (4.5, 2.0)
TOLERANCE = 0.5


class Case(NamedTuple):
    """Ego vehicle and object to compute the zone for, speeds in m/s and the heading of the object in radians."""

    name: str
    ego_speed: float
    road_user: str
    size: Tuple[float, float]
    yaw: float
    speed: float


CASES = (
    Case("Oncoming car", 30 / 3.6, "vehicle", (4.5, 2.0), math.pi, 30 / 3.6),
    Case("Crossing cyclist", 30 / 3.6, "cyclist", (1.8, 0.7), math.pi / 2.0, 18 / 3.6),
    Case("Crossing pedestrian", 30 / 3.6, "pedestrian", (0.6, 0.6), math.pi / 2.0, 5 / 3.6),
    Case("Car ahead", 30 / 3.6, "vehicle", (4.5, 2.0), 0.0, 30 / 3.6),
    Case("Parked car", 30 / 3.6, "vehicle", (4.5, 2.0), 0.0, 0.0),
    Case("Oncoming car", 15 / 3.6, "vehicle", (4.5, 2.0), math.pi, 15 / 3.6),
    Case("Crossing cyclist", 15 / 3.6, "cyclist", (1.8, 0.7), math.pi / 2.0, 18 / 3.6),
    Case("Crossing pedestrian", 15 / 3.6, "pedestrian", (0.6, 0.6), math.pi / 2.0, 5 / 3.6),
)


def simulated_zone(case: Case, zone: Dict[str, Any]) -> np.ndarray:
    """Find the positions of the object, relative to the ego vehicle, from which simulated motions of both collide."""
    rng = np.random.default_rng(2026)
    limits = zone["ego"]
    reaction_time = limits["reaction_time"] + TOLERANCE
    response = reaction_time, limits["max_acceleration"], limits["deceleration"]
    seconds = ReachabilityUtils.stopping_time(case.ego_speed, *response)
    ego = simulate_ego(rng, limits, reaction_time, case.ego_speed, EGO_SIZE[0], seconds, NUM_MOTIONS)
    speed = np.full(NUM_MOTIONS, case.speed)
    if case.road_user == "vehicle":
        motions = simulate_vehicles(rng, zone[case.road_user], speed, case.size[0], seconds)
    else:
        motions = simulate_walks(rng, zone[case.road_user], speed, seconds)
    collides = colliding_positions(ego, EGO_SIZE, turned(motions, case.yaw), case.size)
    return collides[::SPACING, ::SPACING]


def safety_zone(case: Case, zone: Dict[str, Any], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bound the separation of the ego vehicle from the object at each position."""
    ego = EgoMotion(0.0, 0.0, 0.0, *EGO_SIZE, case.ego_speed)
    name = {"vehicle": "car", "cyclist": "bicycle", "pedestrian": "pedestrian"}[case.road_user]
    record = {"classes": (name,), "yaw": case.yaw, "length": case.size[0], "width": case.size[1], "velocity_set": True}
    record.update(vx=case.speed * math.cos(case.yaw), vy=case.speed * math.sin(case.yaw))
    positions = list(zip(x.ravel().tolist(), y.ravel().tolist()))
    gaps = [
        separations(ego, [{**record, "x": x, "y": y} for x, y in positions[start : start + 500]], zone, TOLERANCE)
        for start in range(0, len(positions), 500)
    ]
    return np.concatenate(gaps).reshape(x.shape)


def stopping_radius(case: Case, zone: Dict[str, Any]) -> float:
    """Compute the radius of a circular zone, i.e. the stopping distance of the ego vehicle and both half diagonals."""
    limits = zone["ego"]
    response = limits["reaction_time"] + TOLERANCE, limits["max_acceleration"], limits["deceleration"]
    distance = ReachabilityUtils.stopping_distance(case.ego_speed, *response, math.inf)
    return float(distance) + 0.5 * (math.hypot(*EGO_SIZE) + math.hypot(*case.size))


def draw(panels: list, zone: Dict[str, Any], x: np.ndarray, y: np.ndarray) -> None:
    """Draw the zones of a few cases next to each other, at the same scale."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch, Rectangle

    ink, muted, hairline, blue, light_blue = "#191919", "#666666", "#e4e4e4", "#257de0", "#b6d5f8"
    reference_line = {"color": muted, "linewidth": 1.5, "linestyle": (0, (6, 4))}
    pyplot.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": ink, "axes.labelcolor": muted})
    figure, axes = pyplot.subplots(1, len(panels), figsize=(9.6, 4.4), sharex=True, sharey=True, facecolor="white")
    for axis, (case, collides, gaps) in zip(axes, panels):
        axis.set_axisbelow(True)
        axis.grid(color=hairline, linewidth=0.8)
        axis.contourf(x, y, collides, levels=[0.5, 1.5], colors=[light_blue], zorder=2)
        axis.add_patch(Circle((0.0, 0.0), stopping_radius(case, zone), fill=False, zorder=3, **reference_line))
        axis.contour(x, y, gaps, levels=[0.0], colors=[blue], linewidths=2.0, zorder=4)
        axis.add_patch(Rectangle((-0.5 * EGO_SIZE[0], -0.5 * EGO_SIZE[1]), *EGO_SIZE, color=ink, zorder=5))
        axis.set_title(f"{case.name}, {3.6 * case.speed:.0f} km/h", fontsize=10, color=ink, loc="left")
        axis.set_xlabel("Position ahead of the ego vehicle in m")
        axis.set_aspect("equal")
        axis.set(xlim=(-50, 108), ylim=(-90, 90), xticks=range(0, 101, 50), yticks=range(-50, 51, 50))
        axis.tick_params(colors=muted, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Position to its left in m")
    handles = [
        Line2D([], [], color=blue, linewidth=2.0, label="Safety zone"),
        Patch(color=light_blue, label="Simulated motions collide"),
        Line2D([], [], label="Stopping distance of the ego vehicle", **reference_line),
        Patch(color=ink, label=f"Ego vehicle, {3.6 * panels[0][0].ego_speed:.0f} km/h to the right"),
    ]
    figure.legend(handles=handles, loc="lower center", ncols=4, frameon=False, handlelength=2.2, columnspacing=2.0)
    figure.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    figure.savefig(_FIGURE, dpi=160)


def main() -> None:
    """Compute the zones of all cases, print the table and draw the figure."""
    zone = zone_defaults()
    x, y = (positions[::SPACING, ::SPACING] for positions in cell_positions())
    panels = []
    print("| Ego vehicle | Object | Simulated | Safety zone | Ratio | Left out | Left out by the circle |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for case in CASES:
        collides, gaps = simulated_zone(case, zone), safety_zone(case, zone, x, y)
        is_critical, in_circle = gaps <= 0.0, np.hypot(x, y) <= stopping_radius(case, zone)
        areas = [np.count_nonzero(positions) * (SPACING * CELL) ** 2 for positions in (collides, is_critical)]
        left_out = [np.count_nonzero(collides & ~kept) / np.count_nonzero(collides) for kept in (is_critical, in_circle)]
        speeds = f"| {3.6 * case.ego_speed:.0f} km/h | {case.name}, {3.6 * case.speed:.0f} km/h |"
        sizes = f" {areas[0]:.0f} m² | {areas[1]:.0f} m² | {areas[1] / areas[0]:.2f} |"
        print(f"{speeds}{sizes} {left_out[0]:.1%} | {left_out[1]:.0%} |", flush=True)
        panels.append((case, collides, gaps))
    draw(panels[:3], zone, x, y)


if __name__ == "__main__":
    main()
