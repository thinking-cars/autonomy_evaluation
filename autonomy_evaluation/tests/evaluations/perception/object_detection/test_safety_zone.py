# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the safety zone of the ego vehicle.

Its completeness, i.e. that no object is left out that could collide with the ego vehicle within the assumed limits, is
tested by simulating motions of both within these limits and placing the object such that they collide. How far the zone
reaches is tested where the exact distance follows from the stopping distances.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from autonomy_evaluation.evaluations.Metric import Sample
from autonomy_evaluation.evaluations.perception.object_detection.safety_zone import (
    check_zone,
    ego_motion,
    EgoMotion,
    fixed_positions,
    road_user_types,
    separations,
    zone_defaults,
)
from autonomy_evaluation.utils.PlanarUtils import PlanarUtils
from autonomy_evaluation.utils.ReachabilityUtils import ReachabilityUtils
from tests.evaluations.driving_behavior.messages import ego_data, static_tf_buffer
from tests.evaluations.perception.object_detection.messages import object_list
from tests.evaluations.perception.object_detection.motions import simulate_ego, simulate_vehicles, simulate_walks, turned

ZONE = zone_defaults()
# length and width of a road user of each type
SIZES = {"vehicle": (4.5, 2.0), "cyclist": (1.8, 0.7), "pedestrian": (0.6, 0.6)}
CLASSES = {"vehicle": "car", "cyclist": "bicycle", "pedestrian": "pedestrian"}


def _ego(speed: float, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> EgoMotion:
    """Describe an ego vehicle of the size of a car."""
    return EgoMotion(x, y, yaw, 4.5, 2.0, speed)


def _object(
    road_user: str, x: float, y: float = 0.0, yaw: float = 0.0, speed: float = 0.0, velocity_set: bool = True, **entries: Any
) -> Dict[str, Any]:
    """Describe an object like ``matching`` extracts it, by default of the size and class of its type of road user."""
    length, width = SIZES[road_user]
    record = {"classes": (CLASSES[road_user],), "x": x, "y": y, "yaw": yaw, "length": length, "width": width}
    record.update(vx=speed * math.cos(yaw), vy=speed * math.sin(yaw), velocity_set=velocity_set)
    return {**record, **entries}


def _separation(ego: EgoMotion, record: Dict[str, Any], zone: Dict[str, Any] = ZONE, tolerance: float = 0.0) -> float:
    """Bound the distance the ego vehicle keeps from a single object."""
    return float(separations(ego, [record], zone, tolerance)[0])


class TestExtent:
    """Tests how far the zone reaches where the exact distance is known.

    The zone reaches at least that far, and somewhat farther: the headings of both may have turned, by which a corner of a
    footprint may be closest, while the distance is bounded as if both drove straight on.
    """

    def test_reaches_as_far_as_both_vehicles_drive_towards_each_other(self):
        """An oncoming vehicle is critical if both cover the distance between them until the ego vehicle stands.

        From 10 m/s, the ego vehicle speeds up to 11 m/s within 0.5 s, covering 5.25 m, and stops after another 22/7 s and
        121/7 m. The oncoming vehicle, 10 m/s fast, speeds up to 20 m/s within 20/9 s and keeps that speed.
        """
        seconds = 0.5 + 22.0 / 7.0
        ego_distance = 5.25 + 121.0 / 7.0
        oncoming_distance = 15.0 * 20.0 / 9.0 + 20.0 * (seconds - 20.0 / 9.0)
        critical_distance = ego_distance + oncoming_distance + 4.5

        for margin in (-0.1, 0.0, 0.5, 5.0):
            oncoming = _object("vehicle", critical_distance + margin, yaw=math.pi, speed=10.0)
            assert margin - 0.5 < _separation(_ego(10.0), oncoming) <= margin + 1e-9

    def test_reaches_as_far_as_a_pedestrian_walks(self):
        """A pedestrian in front of the standing ego vehicle is critical if both setting off can meet.

        The ego vehicle speeds up to 1 m/s within 0.5 s and stops after another 2/7 s, covering 0.25 m and 1/7 m. The
        pedestrian covers the distance of 2 m/s² meanwhile, and may turn a corner of its footprint towards the ego vehicle.
        """
        critical_distance = (0.25 + 1.0 / 7.0) + 0.5 * 2.0 * (0.5 + 2.0 / 7.0) ** 2 + 2.25 + 0.3 * math.sqrt(2.0)

        assert 0.0 < _separation(_ego(0.0), _object("pedestrian", critical_distance + 0.1)) <= 0.1
        assert _separation(_ego(0.0), _object("pedestrian", critical_distance)) <= 0.0

    def test_parked_vehicle_may_set_off_in_reverse(self):
        """A car parked in front may back up towards the ego vehicle, up to its top speed in reverse."""
        seconds = 0.5 + 2.0 / 7.0
        critical_distance = (0.25 + 1.0 / 7.0) + 4.5 + 3.0 * seconds - 3.0**2 / (2.0 * 4.5)
        without_reverse = copy.deepcopy(ZONE)
        without_reverse["vehicle"]["max_reverse_speed"] = 0.0
        parked = _object("vehicle", critical_distance)

        assert -1.0 < _separation(_ego(0.0), parked) <= 0.0
        assert _separation(_ego(0.0), parked, without_reverse) > 0.5
        # a vehicle that is driving off already does not
        assert _separation(_ego(0.0), {**parked, "vx": 5.0}) > 0.5

    def test_zone_of_a_reversing_ego_vehicle_lies_behind_it(self):
        """The ego vehicle collides with what lies in its direction of travel."""
        behind, ahead = _object("pedestrian", -10.0), _object("pedestrian", 10.0)

        assert _separation(_ego(-5.0), behind) < 0.0 < _separation(_ego(-5.0), ahead)
        assert _separation(_ego(5.0), ahead) < 0.0 < _separation(_ego(5.0), behind)

    def test_tolerance_adds_to_the_reaction_time(self):
        """An object that is perceived late leaves the ego vehicle less time to react."""
        slower = copy.deepcopy(ZONE)
        slower["ego"]["reaction_time"] += 0.7
        record = _object("cyclist", 30.0, 12.0, yaw=-2.0, speed=4.0)

        assert _separation(_ego(8.0), record, tolerance=0.7) == pytest.approx(_separation(_ego(8.0), record, slower))
        assert _separation(_ego(8.0), record, tolerance=0.7) < _separation(_ego(8.0), record)

    def test_does_not_depend_on_the_frame(self):
        """Moving and turning the whole scene changes no separation."""
        dx, dy, dyaw = 120.0, -45.0, 2.1

        def moved(x: float, y: float) -> Tuple[float, float]:
            return dx + x * math.cos(dyaw) - y * math.sin(dyaw), dy + x * math.sin(dyaw) + y * math.cos(dyaw)

        for road_user, x, y, yaw, speed in (("vehicle", 20.0, 9.0, -1.2, 6.0), ("pedestrian", 25.0, -6.0, 1.5, 1.0)):
            original = _separation(_ego(8.0), _object(road_user, x, y, yaw, speed))
            in_other_frame = _separation(
                _ego(8.0, *moved(0.0, 0.0), dyaw), _object(road_user, *moved(x, y), yaw + dyaw, speed=speed)
            )
            assert in_other_frame == pytest.approx(original)

    def test_no_objects(self):
        """Without objects, there is nothing to separate."""
        assert separations(_ego(5.0), [], ZONE).shape == (0,)


class TestObjects:
    """Tests what an object may do, by what is known about it."""

    @pytest.mark.parametrize("road_user", list(SIZES))
    def test_object_of_unknown_velocity_may_have_any(self, road_user):
        """The zone of an object of unknown velocity holds that of every velocity up to its top speed."""
        ego = _ego(7.0)
        for x, y, yaw in ((30.0, 5.0, 2.5), (15.0, -20.0, 0.4), (-10.0, 12.0, -1.0)):
            unknown = _separation(ego, _object(road_user, x, y, yaw, speed=1.0, velocity_set=False))
            speeds = np.linspace(0.0, ZONE[road_user]["max_speed"], 9)

            assert unknown <= min(_separation(ego, _object(road_user, x, y, yaw, speed)) for speed in speeds) + 1e-9

    def test_object_of_several_possible_types_is_critical_as_any_of_them(self):
        """A label that may be a car or a bicycle is as close as the closer one of both, and an animal as any road user."""
        ego, record = _ego(8.0), _object("vehicle", 35.0, 14.0, yaw=-2.2, speed=4.0)
        as_type = {road_user: _separation(ego, {**record, "classes": (name,)}) for road_user, name in CLASSES.items()}

        assert len(set(as_type.values())) == len(as_type)
        both = _separation(ego, {**record, "classes": ("bicycle", "car")})
        assert both == min(as_type["vehicle"], as_type["cyclist"])
        for classes in ((), ("animal",), ("pedestrian", "animal")):
            assert _separation(ego, {**record, "classes": classes}) == min(as_type.values())

    @pytest.mark.parametrize(
        "classes, types",
        [
            (("utility",), ("vehicle",)),
            (("bicycle", "micro"), ("cyclist",)),
            (("pedestrian", "vru"), ("pedestrian",)),
            (("motorcycle", "car", "utility", "bus", "micro"), ("vehicle", "cyclist")),
            (("animal",), ("vehicle", "cyclist", "pedestrian")),
            ((), ("vehicle", "cyclist", "pedestrian")),
        ],
    )
    def test_types_of_road_users(self, classes, types):
        """Every class belongs to a type of road user, except for an animal, which may move like any."""
        assert road_user_types(classes) == types

    def test_each_object_is_evaluated_on_its_own(self):
        """The separation from an object does not depend on the others."""
        ego = _ego(8.0)
        records = [
            _object("vehicle", 35.0, 14.0, yaw=-2.2, speed=4.0),
            _object("pedestrian", 12.0, 3.0, classes=()),
            _object("cyclist", -8.0, 2.0, speed=6.0, velocity_set=False),
        ]

        assert separations(ego, records, ZONE).tolist() == pytest.approx([_separation(ego, record) for record in records])


class TestCompleteness:
    """Tests that no object is left out that could collide with the ego vehicle within the assumed limits."""

    _TOLERANCE = 0.5

    def _collisions(self, rng, road_user: str, ego_speed: float, number: int = 250) -> List[Dict[str, Any]]:
        """Place objects such that simulated motions of them and of the ego vehicle collide, barely touching each other."""
        limits = ZONE["ego"]
        reaction_time = limits["reaction_time"] + self._TOLERANCE
        response = reaction_time, limits["max_acceleration"], limits["deceleration"]
        seconds = ReachabilityUtils.stopping_time(ego_speed, *response)
        speed = rng.uniform(0.0, ZONE[road_user]["max_speed"], number) * (rng.random(number) < 0.7)
        length, width = SIZES[road_user]
        ego = simulate_ego(rng, limits, reaction_time, ego_speed, 4.5, seconds, number)
        if road_user == "vehicle":
            other = simulate_vehicles(rng, ZONE[road_user], speed, length, seconds)
        else:
            other = simulate_walks(rng, ZONE[road_user], speed, seconds)
        yaw = rng.uniform(-math.pi, math.pi, number)
        other = turned(other, yaw)

        # they collide at some time, mostly when the ego vehicle comes to a stop, by when both may have got farthest
        last = ego.shape[1] - 1
        when = np.where(rng.random(number) < 0.5, last, rng.integers(0, last + 1, number))
        ego_pose, other_pose = (poses[:, when, np.arange(number)] for poses in (ego, other))
        side = rng.uniform(-math.pi, math.pi, number)
        near, far = np.zeros(number), np.full(number, 10.0)
        for _ in range(40):
            distance = 0.5 * (near + far)
            overlaps = PlanarUtils.rectangles_overlap(
                (np.zeros(number), np.zeros(number), ego_pose[2], np.full(number, 4.5), np.full(number, 2.0)),
                (
                    distance * np.cos(side),
                    distance * np.sin(side),
                    other_pose[2],
                    np.full(number, length),
                    np.full(number, width),
                ),
            )
            near, far = np.where(overlaps, distance, near), np.where(overlaps, far, distance)
        x = ego_pose[0] + near * np.cos(side) - other_pose[0]
        y = ego_pose[1] + near * np.sin(side) - other_pose[1]
        return [_object(road_user, *values) for values in zip(x.tolist(), y.tolist(), yaw.tolist(), speed.tolist())]

    @pytest.mark.parametrize("road_user", list(SIZES))
    def test_every_possible_collision_is_critical(self, road_user):
        """However both move within their limits, an object that collides with the ego vehicle was critical before."""
        rng = np.random.default_rng(2026)
        closest = []
        for ego_speed in (0.0, 1.5, 3.0, 5.0, 8.3, 11.0, 13.9, 20.0):
            records = self._collisions(rng, road_user, ego_speed)
            closest += separations(_ego(ego_speed), records, ZONE, self._TOLERANCE).tolist()

        assert max(closest) <= 0.0
        # the zone is not vacuously large either: some of the simulated collisions happen near its boundary
        assert max(closest) > -1.0


class TestConfiguration:
    """Tests checking the configured limits."""

    def test_accepts_the_defaults(self):
        """The default limits are valid."""
        check_zone(zone_defaults())

    @pytest.mark.parametrize(
        "section, key, value, error",
        [
            (None, "time_step", 0.0, "'safety_zone.time_step' to be positive"),
            ("ego", "deceleration", 0.0, "'safety_zone.ego.deceleration' to be positive"),
            ("ego", "min_turning_radius", 0.0, "'safety_zone.ego.min_turning_radius' to be positive"),
            ("ego", "reaction_time", -0.1, "'safety_zone.ego.reaction_time' to be zero or positive"),
            ("cyclist", "max_speed", 0.0, "'safety_zone.cyclist.max_speed' to be positive"),
            ("vehicle", "max_reverse_speed", -1.0, "'safety_zone.vehicle.max_reverse_speed' to be zero or positive"),
        ],
    )
    def test_rejects_limits_out_of_range(self, section, key, value, error):
        """A limit that makes no sense is reported by its name."""
        zone = zone_defaults()
        (zone[section] if section else zone)[key] = value

        with pytest.raises(ValueError, match=error):
            check_zone(zone)

    @pytest.mark.parametrize("key", ["reaction_time", "max_acceleration", "max_lateral_acceleration"])
    def test_limits_of_the_ego_vehicle_may_be_zero(self, key):
        """An ideal ego vehicle that brakes at once, speeds up no more or drives straight on still has a zone."""
        zone = zone_defaults()
        zone["ego"][key] = 0.0
        check_zone(zone)

        separation = _separation(_ego(8.0), _object("pedestrian", 12.0), zone)

        assert math.isfinite(separation)
        assert _separation(_ego(8.0), _object("pedestrian", 12.0)) <= separation


class TestStates:
    """Tests reading the states of the ego vehicle and the objects from the messages."""

    def test_reads_the_ego_vehicle_in_the_frame_of_the_labels(self):
        """The ego vehicle, given by its rear axle in the map, is transformed into the vehicle frame of the labels."""
        ego = ego_data(x=100.0, y=50.0, yaw=math.pi / 2.0, vel_lon=8.0, translation_to_geometric_center=(1.4, 0.0))
        tf_buffer = static_tf_buffer("map", "base_link", 100.0, 50.0, math.pi / 2.0)
        sample = Sample({"ego_data": ego, "label": object_list([], "base_link")}, tf_buffer=tf_buffer)

        motion = ego_motion(sample)

        assert [motion.x, motion.y, motion.yaw, motion.speed] == pytest.approx([1.4, 0.0, 0.0, 8.0])
        assert (motion.length, motion.width) == (ego.length, ego.width)

    def test_ego_vehicle_without_velocity_has_no_zone(self):
        """Without velocity, nothing is known about how far the ego vehicle gets."""
        assert ego_motion(Sample({"ego_data": ego_data(), "label": object_list([], "map")})) is None

    def test_rejects_an_ego_vehicle_that_cannot_be_transformed(self):
        """Without transform, the ego vehicle cannot be compared with the objects."""
        sample = Sample({"ego_data": ego_data(vel_lon=1.0), "label": object_list([], "base_link")})

        with pytest.raises(ValueError, match="The ego vehicle in frame 'map' cannot be transformed into frame 'base_link'"):
            ego_motion(sample)

    def test_expresses_objects_in_the_fixed_frame(self):
        """Positions and velocities are transformed from the vehicle frame into the map; an unknown velocity is zero."""
        tf_buffer = static_tf_buffer("map", "base_link", 100.0, 50.0, math.pi / 2.0)
        sample = Sample({"ego_data": ego_data(), "label": object_list([], "base_link")}, tf_buffer=tf_buffer)
        records = [_object("vehicle", 10.0, 2.0, speed=5.0), _object("vehicle", 0.0, speed=5.0, velocity_set=False)]

        positions, velocities = fixed_positions(sample, records)

        assert positions.tolist() == [pytest.approx([98.0, 60.0]), pytest.approx([100.0, 50.0])]
        assert velocities.tolist() == [pytest.approx([0.0, 5.0]), pytest.approx([0.0, 0.0])]
        assert [entries.shape for entries in fixed_positions(sample, [])] == [(0, 2), (0, 2)]
