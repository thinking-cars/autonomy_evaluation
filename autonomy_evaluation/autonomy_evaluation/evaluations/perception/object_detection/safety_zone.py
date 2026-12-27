# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Safety zone of the ego vehicle: the objects it could collide with before it comes to a stop.

An object is safety-critical if a collision with it cannot be excluded while the
ego vehicle reacts and brakes to a standstill, whatever the object does within
the limits of its motion and wherever the ego vehicle steers. This is the
perception zone of Topan et al., "Interaction-Dynamics-Aware Perception Zones
for Obstacle Detection Safety Evaluation" (IV 2022). An object outside of it does
not need to be perceived yet, as the ego vehicle can still stop in time once it
is; a ghost object outside of it cannot force the ego vehicle to brake harder
than it is assumed to.

In that zone, both road users may seek the collision, i.e. an object is critical
if *any* pair of their motions collides. Their motions do not depend on each
other, so that is the case if and only if the areas both may occupy overlap at
some time. Instead of solving a partial differential equation on a grid over the
five states of both, the zone is therefore decided per object by bounding both
areas in closed form over short time intervals (see
:class:`~autonomy_evaluation.utils.ReachabilityUtils.ReachabilityUtils`). As the
bounds only ever overestimate the areas, the zone is complete: no object that
could collide within the assumed limits is left out. It is not sound: it may
hold objects that could not. The derivation, the sources of the default limits
and the validation are documented in ``docs/DETECTION_SAFETY.md``.

Assumed limits, configured under ``safety_zone``:

- The ego vehicle may speed up during its reaction time, then brakes with the
  assumed ``deceleration`` to a standstill, and may steer all along.
- An object may speed up, brake and steer. Its limits are those of its type of
  road user (:data:`ROAD_USER_TYPES`). An object that may be of several types is
  critical if it is as any of them, and one of no such type, e.g. an animal or an
  unclassified object, may be of any.
- A vehicle moves as the kinematic single-track model describes, i.e. its rear
  axle moves along its heading. One that stands may set off forwards or
  backwards.
- An object whose velocity is not known, e.g. of a dataset or a detector that
  gives none, may have any speed up to that of its type.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from autonomy_evaluation.evaluations.Metric import Sample
from autonomy_evaluation.evaluations.perception.object_detection.matching import footprints
from autonomy_evaluation.utils.PerceptionMsgsUtils import PerceptionMsgsUtils
from autonomy_evaluation.utils.ReachabilityUtils import Reach, ReachabilityUtils
from autonomy_evaluation.utils.TfUtils import TfUtils
from perception_msgs_utils.state_getters import get_vel_lon, get_x, get_y, get_yaw
from perception_msgs_utils.state_index import index_vel_lon

#: Types of road users with limits of their own, and the classes of ``perception_msgs/ObjectClassification`` they hold.
ROAD_USER_TYPES: Dict[str, Tuple[str, ...]] = {
    "vehicle": ("motorcycle", "car", "utility", "bus"),
    "cyclist": ("bicycle", "micro"),
    "pedestrian": ("pedestrian", "vru"),
}

# Speed in m/s below which a vehicle stands, as far as the noise of its velocity tells, and may set off either way
_STANDING_SPEED = 0.5

# Distance of the rear axle of a vehicle to its geometric center as share of its length. No message tells it, but the axle lies
# within the footprint, so half the length is the most it can be; about 0.3 is usual for a car.
_AXLE_OFFSET = 0.5


@dataclass(frozen=True)
class EgoMotion:
    """Footprint and speed of the ego vehicle at a sample, in the frame of the labels.

    Attributes:
        x, y: BEV position of the geometric center in meters.
        yaw: Yaw angle in radians.
        length, width: Extent in meters.
        speed: Longitudinal velocity in m/s, negative when reversing.
    """

    x: float
    y: float
    yaw: float
    length: float
    width: float
    speed: float

    @property
    def rectangle(self) -> Tuple[float, float, float, float, float]:
        """Footprint as ``(x, y, yaw, length, width)``."""
        return self.x, self.y, self.yaw, self.length, self.width


def zone_defaults() -> Dict[str, Any]:
    """Declare the configuration of the safety zone with its default values.

    Returns:
        ``time_step``: seconds between the times the areas both road users may
        occupy are compared at.
        ``ego``: ``reaction_time`` in seconds until the ego vehicle brakes once
        it perceives an object, the ``deceleration`` it then brakes with, the
        ``max_acceleration`` until then and the ``max_lateral_acceleration`` of
        its path in m/s², and the ``min_turning_radius`` of its rear axle in
        meters.
        Per type of road user: ``max_speed`` and, for one that stands,
        ``max_reverse_speed`` in m/s, ``max_acceleration`` when speeding up and
        ``max_total_acceleration`` in any direction in m/s², and
        ``min_turning_radius`` of the rear axle in meters, 0 for a road user that
        turns on the spot and thus moves into any direction.
    """
    return {
        "time_step": 0.1,
        "ego": {
            "reaction_time": 0.5,
            "deceleration": 3.5,
            "max_acceleration": 2.0,
            "max_lateral_acceleration": 3.0,
            "min_turning_radius": 4.0,
        },
        "vehicle": {
            "max_speed": 20.0,
            "max_reverse_speed": 3.0,
            "max_acceleration": 4.5,
            "max_total_acceleration": 8.0,
            "min_turning_radius": 2.5,
        },
        "cyclist": {
            "max_speed": 12.0,
            "max_reverse_speed": 0.0,
            "max_acceleration": 3.5,
            "max_total_acceleration": 3.5,
            "min_turning_radius": 0.0,
        },
        "pedestrian": {
            "max_speed": 3.0,
            "max_reverse_speed": 0.0,
            "max_acceleration": 2.0,
            "max_total_acceleration": 2.0,
            "min_turning_radius": 0.0,
        },
    }


def check_zone(config: Dict[str, Any]) -> None:
    """Check the configured limits of the safety zone.

    Args:
        config: Configuration with the entries of :func:`zone_defaults`.

    Raises:
        ValueError: A limit is negative, or one that has to be positive is zero.
    """
    positive = {"time_step", "ego.deceleration", "ego.min_turning_radius"}
    positive.update(f"{road_user}.{key}" for road_user in ROAD_USER_TYPES for key in ("max_speed", "max_total_acceleration"))
    entries = {"time_step": config["time_step"]}
    for section in ("ego", *ROAD_USER_TYPES):
        entries.update({f"{section}.{key}": value for key, value in config[section].items()})
    for name, value in entries.items():
        if value < 0.0 or (value == 0.0 and name in positive):
            expected = "positive" if name in positive else "zero or positive"
            raise ValueError(f"expects 'safety_zone.{name}' to be {expected}, not {value!r}")


def ego_motion(sample: Sample) -> Optional[EgoMotion]:
    """Read the footprint and the speed of the ego vehicle from the ``ego_data`` of a sample.

    Args:
        sample: Sample holding the ``ego_data`` and ``label`` messages.

    Returns:
        The state of the ego vehicle in the frame of the labels, ``None`` if its
        velocity is not set.

    Raises:
        ValueError: The ego vehicle cannot be transformed into the frame of the labels.
    """

    def read() -> Optional[EgoMotion]:
        ego_data = sample["ego_data"]
        speed = PerceptionMsgsUtils.entry(ego_data, get_vel_lon, index_vel_lon)
        if speed is None:
            return None
        yaw = get_yaw(ego_data)
        x, y = PerceptionMsgsUtils.geometric_center(ego_data.state, get_x(ego_data), get_y(ego_data), yaw)
        # looked up at the stamp of the ego data, at which it holds where the ego vehicle is as seen from its own sensors
        transform = TfUtils.planar_transform(
            sample.tf_buffer, ego_data.header.frame_id, sample["label"].header.frame_id, ego_data.header.stamp, "The ego vehicle"
        )
        x, y = TfUtils.transform_points(x, y, transform)
        return EgoMotion(float(x), float(y), yaw + transform[2], float(ego_data.length), float(ego_data.width), speed)

    return sample.memo("ego_motion", read)


def fixed_positions(sample: Sample, records: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """Express objects in the frame of the ego data, which usually is fixed, to follow them over the samples.

    Args:
        sample: Sample holding the ``ego_data`` and ``label`` messages.
        records: Objects in the frame of the labels.

    Returns:
        ``(positions, velocities)`` in the frame of the ego data, each of shape
        ``(n, 2)``; the velocity of an object that has none set is zero.

    Raises:
        ValueError: The labels cannot be transformed into the frame of the ego data.
    """
    label = sample["label"]
    transform = TfUtils.planar_transform(
        sample.tf_buffer, label.header.frame_id, sample["ego_data"].header.frame_id, label.header.stamp, "The labels"
    )
    x, y = (np.array([record[key] for record in records], dtype=float) for key in ("x", "y"))
    vx, vy = (np.array([record[key] * record["velocity_set"] for record in records], dtype=float) for key in ("vx", "vy"))
    positions = TfUtils.transform_points(x, y, transform)
    velocities = TfUtils.transform_points(vx, vy, (0.0, 0.0, transform[2]))
    return np.stack(positions, axis=1), np.stack(velocities, axis=1)


def separations(ego: EgoMotion, records: List[Dict[str, Any]], zone: Dict[str, Any], tolerance: float = 0.0) -> np.ndarray:
    """Bound the distance the ego vehicle keeps from each object until it stands still, whatever the object does.

    Args:
        ego: State of the ego vehicle.
        records: Objects in the frame of the ego vehicle's state.
        zone: Configuration of the safety zone, see :func:`zone_defaults`.
        tolerance: Seconds that may pass before the ego vehicle perceives an
            object, which add to its reaction time.

    Returns:
        A lower bound on the distance to each object in meters. An object is
        safety-critical if its bound is not positive, i.e. if a collision cannot
        be excluded.
    """
    if not records:
        return np.empty(0)
    limits = zone["ego"]
    speed = abs(ego.speed)
    response = (limits["reaction_time"] + tolerance, limits["max_acceleration"], limits["deceleration"])
    time = ReachabilityUtils.time_grid(ReachabilityUtils.stopping_time(speed, *response), zone["time_step"])
    max_path = ReachabilityUtils.stopping_distance(speed, *response, time)
    min_speed = np.maximum(speed - limits["deceleration"] * time, 0.0)
    ego_reach = Reach(
        x=ego.x,
        y=ego.y,
        yaw=ego.yaw,
        length=ego.length,
        width=ego.width,
        axle_offset=_AXLE_OFFSET * ego.length,
        vx=ego.speed * math.cos(ego.yaw),
        vy=ego.speed * math.sin(ego.yaw),
        acceleration=math.hypot(max(limits["deceleration"], limits["max_acceleration"]), limits["max_lateral_acceleration"]),
        direction=ego.yaw if ego.speed >= 0.0 else ego.yaw + math.pi,
        # the ego vehicle may also brake at once
        min_path=ReachabilityUtils.stopping_distance(speed, 0.0, 0.0, limits["deceleration"], time),
        max_path=max_path,
        turn=ReachabilityUtils.largest_turn(
            max_path, min_speed, limits["min_turning_radius"], limits["max_lateral_acceleration"], time
        ),
    )
    # an object is evaluated as every type of road user it may be, and the smallest separation counts
    types = [road_user_types(record["classes"]) for record in records]
    as_types = [(record, zone[name]) for record, names in zip(records, types) for name in names]
    of_types = ReachabilityUtils.separation(ego_reach, _object_reach(as_types, time), time)
    first = np.cumsum([0, *(len(names) for names in types[:-1])])
    return np.minimum.reduceat(of_types, first)


def road_user_types(classes: Sequence[str]) -> Tuple[str, ...]:
    """Look up the types of road users an object may be of.

    Args:
        classes: Possible classes of the object, none for one without evaluated class.

    Returns:
        The names of the types in :data:`ROAD_USER_TYPES`; all of them if a
        class is of no type, e.g. for an animal, or if there is no class.
    """
    known = {member for members in ROAD_USER_TYPES.values() for member in members}
    if not classes or not known.issuperset(classes):
        return tuple(ROAD_USER_TYPES)
    return tuple(name for name, members in ROAD_USER_TYPES.items() if not set(members).isdisjoint(classes))


def _object_reach(objects: List[Tuple[Dict[str, Any], Dict[str, float]]], time: np.ndarray) -> Reach:
    """Bound how far objects may move until the times of a grid.

    Args:
        objects: ``(record, limits)`` per object, the limits those of a type of road user.
        time: Times in seconds.

    Returns:
        The reach of the objects.
    """
    records = [record for record, _ in objects]
    max_speed, max_reverse_speed, max_acceleration, max_total_acceleration, turning_radius = (
        np.array([limits[key] for _, limits in objects], dtype=float)[:, None]
        for key in ("max_speed", "max_reverse_speed", "max_acceleration", "max_total_acceleration", "min_turning_radius")
    )
    x, y, yaw, length, width = footprints(records)
    vx, vy = (np.array([record[key] * record["velocity_set"] for record in records], dtype=float) for key in ("vx", "vy"))
    is_known = np.array([record["velocity_set"] for record in records], dtype=bool)[:, None]
    # a road user that turns on the spot moves into any direction, any other is a vehicle, whose rear axle follows the heading
    is_vehicle = turning_radius[:, 0] > 0.0
    along_heading = vx * np.cos(yaw) + vy * np.sin(yaw)
    vx, vy = np.where(is_vehicle, along_heading * np.cos(yaw), vx), np.where(is_vehicle, along_heading * np.sin(yaw), vy)
    speed = np.hypot(vx, vy)[:, None]
    stands = ~is_known | (speed < _STANDING_SPEED)

    # an object of unknown velocity may already travel at its top speed, or stand
    max_path = ReachabilityUtils.travelled_distance(np.where(is_known, speed, max_speed), max_acceleration, max_speed, time)
    min_path = ReachabilityUtils.stopping_distance(np.where(stands, 0.0, speed), 0.0, 0.0, max_total_acceleration, time)
    min_speed = np.maximum(np.where(stands, 0.0, speed) - max_total_acceleration * time, 0.0)
    reverse_path = ReachabilityUtils.travelled_distance(
        np.where(is_known, speed, max_reverse_speed), max_acceleration, max_reverse_speed, time
    )
    reverse_path = np.where(stands & (max_reverse_speed > 0.0), reverse_path, 0.0)

    def turn(path: np.ndarray) -> np.ndarray:
        radius = np.where(turning_radius > 0.0, turning_radius, 1.0)
        turns = ReachabilityUtils.largest_turn(path, min_speed, radius, max_total_acceleration, time)
        return np.where(turning_radius > 0.0, turns, np.pi)

    return Reach(
        x=x,
        y=y,
        yaw=yaw,
        length=length,
        width=width,
        axle_offset=np.where(is_vehicle, _AXLE_OFFSET * length, 0.0),
        vx=vx,
        vy=vy,
        acceleration=np.where(is_known, max_total_acceleration, np.inf),
        direction=np.where(~stands[:, 0] & (along_heading < 0.0), yaw + np.pi, yaw),
        min_path=min_path,
        max_path=max_path,
        turn=turn(max_path),
        opposite_path=reverse_path,
        opposite_turn=turn(reverse_path),
    )
