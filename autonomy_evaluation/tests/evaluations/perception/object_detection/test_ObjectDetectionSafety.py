# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the safety evaluation of the 3D object detection.

Most tests let the ego vehicle drive along the x axis of the map at 8 m/s, sampled at 10 Hz, and give the objects around it in
its own frame, as datasets publish them. A car driving 15 m ahead is critical then, as it may brake harder than the ego
vehicle, while one 300 m away is not.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence

import pytest
from autonomy_evaluation.evaluations.driving_behavior.criticality.Criticality import Criticality
from autonomy_evaluation.evaluations.Evaluation import merged_inputs
from autonomy_evaluation.evaluations.Metric import CONTEXT, EVALUATED, REFERENCE
from autonomy_evaluation.evaluations.perception.object_detection.ObjectDetection3D import ObjectDetection3D
from autonomy_evaluation.evaluations.perception.object_detection.ObjectDetectionSafety import ObjectDetectionSafety
from autonomy_evaluation.utils.StatisticsUtils import StatisticsUtils
from perception_msgs.msg import ObjectClassification, ObjectList
from tests.evaluations.driving_behavior.messages import ego_data, moving_tf_buffer
from tests.evaluations.perception.object_detection.messages import ground_truth, labels, object_list, prediction

PEDESTRIAN = ObjectClassification.PEDESTRIAN
UNKNOWN = ObjectClassification.UNKNOWN

_SPEED = 8.0
_PERIOD = 0.1
# Stamp of the first sample in seconds, as transforms are looked up at the latest stamp for a stamp of 0
_START = 10.0
_CAR = {"length": 4.0, "width": 2.0}


def _car(x: float = 15.0, y: float = 0.0, speed: float = _SPEED, **entries: Any):
    """Label a car, by default the one driving ahead of the ego vehicle."""
    return ground_truth(x=x, y=y, vel_lon=speed, **{**_CAR, **entries})


def _seen(x: float = 15.0, y: float = 0.0, speed: float = _SPEED, **entries: Any):
    """Predict a car, by default the one driving ahead of the ego vehicle."""
    return prediction(x=x, y=y, vel_lon=speed, velocity_set=True, **{**_CAR, **entries})


def _record(
    evaluation: ObjectDetectionSafety,
    frames: Sequence[tuple],
    scene_id: Optional[str] = None,
    period: float = _PERIOD,
    speed: Optional[float] = _SPEED,
) -> None:
    """Record ``(predictions, labels)`` frames, given in the frame of the ego vehicle, like the node does."""
    poses = [(_START + index * period, (speed or 0.0) * index * period, 0.0, 0.0) for index in range(len(frames))]
    evaluation.tf_buffer = moving_tf_buffer("map", "base_link", poses)
    for index, ((predictions, gts), (stamp, x, y, yaw)) in enumerate(zip(frames, poses)):
        label, _ = labels(gts)
        prediction_list = object_list(predictions)
        for message in (label, prediction_list):
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(round(stamp * 1e9), 1_000_000_000)
        evaluation.record_sample(
            sample_id=str(index),
            scene_id=scene_id,
            stamp=stamp,
            prediction=prediction_list,
            label=label,
            ego_data=ego_data(x=x, y=y, yaw=yaw, vel_lon=speed, stamp=stamp),
        )


def _evaluate(frames: Sequence[tuple], config: Optional[Dict[str, Any]] = None, **options: Any) -> Dict[str, Any]:
    """Evaluate the safety on frames recorded by :func:`_record`."""
    evaluation = ObjectDetectionSafety()
    evaluation.configure(config)
    _record(evaluation, frames, **options)
    return evaluation.compute_aggregated_metrics(evaluation.evaluated_sample_results())


def _flags(pattern: str) -> List[bool]:
    """Read a pattern of samples, ``x`` for those at which something holds."""
    return [character == "x" for character in pattern]


class TestCriticalObjects:
    """Tests the metrics of the single samples."""

    def test_only_critical_objects_count(self):
        """Missing a car that the ego vehicle cannot reach is harmless, missing the one ahead is not."""
        metrics = _evaluate([([_seen()], [_car(), _car(x=300.0)]), ([_seen(x=300.0)], [_car(), _car(x=300.0)])])

        assert metrics["critical_recall"] == {
            "_value_": 0.5,
            "classes": {"car": 0.5},
            "as_critical": 0.5,
            "same_class": 0.5,
            "num_critical": {"_value_": 2, "car": 2},
            "num_missed": {"_value_": 1, "car": 1},
            "share_critical": 0.5,
        }

    def test_critical_objects_are_counted_by_class(self):
        """The recall is reported for each evaluated class of the critical objects."""
        pedestrian = ground_truth(x=10.0, y=3.0, classes=(PEDESTRIAN,))

        recall = _evaluate([([_seen()], [_car(), pedestrian])])["critical_recall"]

        assert recall["classes"] == {"pedestrian": 0.0, "car": 1.0}
        assert recall["num_critical"] == {"_value_": 2, "pedestrian": 1, "car": 1}
        assert recall["num_missed"] == {"_value_": 1, "pedestrian": 1, "car": 0}

    def test_object_perceived_as_another_class_is_perceived(self):
        """The ego vehicle brakes for the obstacle ahead, whatever it takes it for."""
        recall = _evaluate([([_seen(class_type=UNKNOWN)], [_car()])])["critical_recall"]

        assert (recall["_value_"], recall["same_class"]) == (1.0, 0.0)

    def test_perceived_object_may_look_harmless(self):
        """An oncoming car is perceived, but as if it stood still, so the ego vehicle does not know that it is critical."""
        oncoming = {"x": 70.0, "yaw": math.pi}

        recall = _evaluate([([_seen(**oncoming, speed=0.0)], [_car(**oncoming, speed=15.0)])])["critical_recall"]

        assert (recall["_value_"], recall["as_critical"]) == (1.0, 0.0)

    def test_critical_ghosts(self):
        """A ghost ahead of the ego vehicle is critical, one far away is not, nor is a duplicate of the car ahead."""
        predictions = [_seen(), _seen(x=15.5), _seen(x=12.0, y=4.0, class_type=UNKNOWN), _seen(x=300.0)]

        ghosts = _evaluate([(predictions, [_car()]), ([_seen()], [_car()])])["critical_ghosts"]

        assert ghosts == {"_value_": 0.5, "classes": {"unknown": 0.5}, "num_critical": 1, "num_ghosts": 2}

    def test_distance_error_tells_too_far_from_too_close(self):
        """An object perceived 1.5 m farther away than it is may be hit, one perceived closer is not."""
        cars = [_car(x=15.0), _car(x=-12.0)]

        too_far = _evaluate([([_seen(x=16.5), _seen(x=-13.5)], cars)])["distance_error"]
        too_close = _evaluate([([_seen(x=13.5), _seen(x=-10.5)], cars)])["distance_error"]

        assert too_far == {"_value_": pytest.approx(1.5), "mean": pytest.approx(1.5), "max": pytest.approx(1.5)}
        assert too_close == {"_value_": pytest.approx(-1.5), "mean": pytest.approx(-1.5), "max": pytest.approx(-1.5)}

    def test_distance_error_regards_the_closest_point(self):
        """A truck predicted 4 m too short, with its center where it is, is 2 m closer than perceived."""
        truck = _car(x=20.0, length=10.0)

        assert _evaluate([([_seen(x=20.0, length=6.0)], [truck])])["distance_error"]["_value_"] == pytest.approx(2.0)

    def test_confidence_thresholds_are_those_the_detector_is_operated_at(self):
        """Predictions below the thresholds neither perceive objects nor are they ghosts."""
        frames = [([_seen(confidence=0.4), _seen(x=12.0, y=5.0, confidence=0.3)], [_car()])]

        default = _evaluate(frames)
        operated = _evaluate(frames, {"confidence_threshold": 0.35})
        of_class = _evaluate(frames, {"class_confidence_thresholds": {"car": 0.5}})

        assert [metrics["critical_recall"]["_value_"] for metrics in (default, operated, of_class)] == [1.0, 1.0, 0.0]
        assert [metrics["critical_ghosts"]["num_ghosts"] for metrics in (default, operated, of_class)] == [1, 0, 0]


class TestPersistentMisses:
    """Tests how long critical objects are missed."""

    @staticmethod
    def _misses(pattern: str, config: Optional[Dict[str, Any]] = None, **options: Any) -> Dict[str, Any]:
        """Evaluate the car ahead being perceived at the samples marked by ``x``."""
        frames = [([_seen()] if is_seen else [], [_car()]) for is_seen in _flags(pattern)]
        return _evaluate(frames, config, **options)["persistent_misses"]

    @pytest.mark.parametrize(
        "pattern, durations",
        [
            ("xxxxxxxxxxxxxxxxxxxx", []),
            (".....xxxxxxxxxxxxxxx", []),  # perceived after 0.5 s, just as tolerated
            ("......xxxxxxxxxxxxxx", [0.6]),  # perceived too late
            ("x.x.x.x.x.x.x.x.x.x.", []),  # flickers, which a tracker bridges
            ("xxx.......xxx........", [0.8, 0.7]),  # lost twice
            ("....................", [2.0]),
        ],
    )
    def test_miss_counts_once_it_lasts_longer_than_tolerated(self, pattern, durations):
        """Each uninterrupted miss of more than 0.5 s is an error, whatever its duration."""
        misses = self._misses(pattern)

        assert misses["num_events"]["_value_"] == len(durations)
        assert [event["duration"] for event in misses["events"]] == pytest.approx(durations)

    def test_describes_the_errors(self):
        """An error names the object and the sample it starts at, so that it can be looked up."""
        misses = self._misses("xxx........xxxxxxxxx", scene_id="scene-1")

        assert misses["events"] == [
            {
                "scene_id": "scene-1",
                "sample_id": "3",
                "stamp": pytest.approx(_START + 0.3),
                "object_id": 0,
                "classes": "car",
                "duration": pytest.approx(0.8),
            }
        ]
        assert misses["num_events"] == {"_value_": 1, "car": 1}
        assert misses["longest"] == pytest.approx(0.8)

    def test_rate_is_bounded_by_the_evaluated_time(self):
        """Two seconds without any error show little: the rate may still be as high as 3 errors per 2 s."""
        misses = self._misses("x" * 20)

        assert misses["_value_"] == 0.0
        assert misses["upper_bound"] == pytest.approx(-math.log(0.05) / (2.0 / 3600.0))

        misses = self._misses("......xxxxxxxxxxxxxx")

        assert misses["_value_"] == pytest.approx(1.0 / (2.0 / 3600.0))
        assert misses["upper_bound"] == pytest.approx(StatisticsUtils.max_expected_events(1, 0.95) / (2.0 / 3600.0))

    def test_tolerance_is_configurable(self):
        """A system that coasts its tracks for longer tolerates longer misses."""
        assert self._misses("........xxxxxxxxxxxx", {"temporal_tolerance": 0.8})["num_events"]["_value_"] == 0
        assert self._misses("xx.xxxxxxxxxxxxxxxxx", {"temporal_tolerance": 0.0})["num_events"]["_value_"] == 1

    def test_miss_does_not_count_while_the_object_is_not_critical(self):
        """A car that is missed far away is no error, unless it stays missed once it gets critical."""
        frames = [([], [_car(x=300.0)])] * 20 + [([], [_car()])] * 5 + [([_seen()], [_car()])] * 5

        misses = _evaluate(frames)["persistent_misses"]

        assert misses["num_events"]["_value_"] == 0
        assert misses["longest"] == pytest.approx(0.5)

    def test_objects_are_counted_once(self):
        """An object that is missed twice is one of the objects not perceived in time."""
        frames = [([_seen()] if is_seen else [], [_car(), _car(x=-12.0)]) for is_seen in _flags("x......x......x")]

        misses = _evaluate(frames)["persistent_misses"]

        assert misses["num_events"]["_value_"] == 3  # the car ahead twice and the one behind once
        assert misses["objects"] == {"_value_": 0.0, "lower_bound": 0.0, "num_objects": 2}

        misses = _evaluate([([_seen()], [_car()])] * 3)["persistent_misses"]

        assert misses["objects"] == {"_value_": 1.0, "lower_bound": pytest.approx(0.05), "num_objects": 1}

    def test_scenes_are_evaluated_on_their_own(self):
        """A miss at the end of a scene does not continue in the next one."""
        evaluation = ObjectDetectionSafety()
        for scene_id in ("a", "b"):
            pattern = "xxxx...." if scene_id == "a" else "....xxxx"
            _record(evaluation, [([_seen()] if is_seen else [], [_car()]) for is_seen in _flags(pattern)], scene_id=scene_id)

        metrics = evaluation.compute_aggregated_metrics(evaluation.evaluated_sample_results())

        assert metrics["persistent_misses"]["num_events"]["_value_"] == 0
        assert metrics["persistent_misses"]["objects"]["num_objects"] == 2
        assert metrics["exposure"]["_value_"] == pytest.approx(1.6 / 3600.0)

    def test_ids_that_move_on_to_other_objects_start_new_tracks(self):
        """A dataset that numbers the objects of each sample anew cannot tell for how long an object is missed."""
        cars = [_car(), _car(x=-20.0)]
        frames = [([], cars if index % 2 else cars[::-1]) for index in range(10)]

        metrics = _evaluate(frames)

        assert metrics["exposure"]["num_id_jumps"] == 18
        assert metrics["persistent_misses"]["objects"]["num_objects"] == 20
        assert _evaluate([([], cars)] * 10)["exposure"]["num_id_jumps"] == 0


class TestPersistentGhosts:
    """Tests how long critical ghosts last."""

    @staticmethod
    def _ghosts(positions: Sequence[Optional[float]], speed: float = 0.0, config=None, **entries: Any) -> Dict[str, Any]:
        """Evaluate a ghost ahead of the ego vehicle, given by its position in its frame at each sample."""
        frames = [([] if x is None else [_seen(x=x, speed=speed, **entries)], []) for x in positions]
        return _evaluate(frames, config)["persistent_ghosts"]

    def test_standing_ghost_is_followed_over_ground(self):
        """The ego vehicle approaches a ghost that stands on the road, so it comes closer in the frame of the vehicle."""
        ghosts = self._ghosts([20.0 - _SPEED * _PERIOD * index for index in range(10)])

        assert ghosts["num_events"] == {"_value_": 1, "car": 1}
        assert ghosts["events"][0]["duration"] == pytest.approx(1.0)
        assert ghosts["events"][0]["object_id"] is None

    def test_moving_ghost_is_followed_along_its_velocity(self):
        """An oncoming ghost of 25 m/s covers 2.5 m between two samples, more than two ghosts of it may be apart."""
        positions = [70.0 - (25.0 + _SPEED) * _PERIOD * index for index in range(8)]

        assert self._ghosts(positions, speed=25.0, yaw=math.pi)["num_events"]["_value_"] == 1
        assert self._ghosts(positions, speed=0.0)["longest"] == pytest.approx(0.1)

    def test_ghost_that_vanishes_in_time_is_tolerated(self):
        """Ghosts that a tracker does not confirm are no error, however many there are."""
        ghosts = self._ghosts([15.0] * 5 + [None] + [15.0] * 5 + [None])

        assert ghosts["num_events"]["_value_"] == 0
        assert ghosts["longest"] == pytest.approx(0.5)

    def test_ghosts_popping_up_elsewhere_are_others(self):
        """Ghosts at different places are not taken as one that lasts."""
        assert self._ghosts([12.0, 20.0] * 5, speed=_SPEED)["longest"] == pytest.approx(0.1)

    def test_ghosts_next_to_each_other_are_followed_each(self):
        """Two ghosts next to each other are linked to the closest one of the sample before, each once."""
        frames = [([_seen(x=15.0), _seen(x=15.0, y=3.0)], [])] * 5 + [([_seen(x=15.0, y=3.0), _seen(x=15.0)], [])] * 5

        ghosts = _evaluate(frames)["persistent_ghosts"]

        assert [event["duration"] for event in ghosts["events"]] == pytest.approx([1.0, 1.0])


class TestExposure:
    """Tests the time evaluated."""

    def test_samples_count_for_the_sampling_period(self):
        """Twenty samples at 10 Hz are 2 s."""
        exposure = _evaluate([([_seen()], [_car()])] * 20)["exposure"]

        assert exposure == {
            "_value_": pytest.approx(2.0 / 3600.0),
            "num_samples": 20,
            "coverage": 1.0,
            "max_interval": pytest.approx(0.1),
            "num_id_jumps": 0,
        }

    def test_skipped_samples_are_noticed(self):
        """Samples the detector has no output for are not evaluated, count for no time and prolong a miss before them."""
        evaluation = ObjectDetectionSafety()
        frames = [([] if index == 4 else [_seen()], [_car()]) for index in range(20)]
        _record(evaluation, frames)
        evaluated = evaluation.evaluated_sample_results()

        metrics = evaluation.compute_aggregated_metrics(evaluated[:5] + evaluated[12:])

        assert metrics["exposure"]["_value_"] == pytest.approx(1.3 / 3600.0)
        assert metrics["exposure"]["max_interval"] == pytest.approx(0.8)
        assert metrics["persistent_misses"]["longest"] == pytest.approx(0.8)

    def test_samples_without_velocity_of_the_ego_vehicle_are_not_evaluated(self):
        """Without velocity, there is no safety zone, which the coverage tells."""
        evaluation = ObjectDetectionSafety()
        _record(evaluation, [([], [_car()])] * 5, scene_id="a")
        _record(evaluation, [([], [_car()])] * 15, scene_id="b", speed=None)

        metrics = evaluation.compute_aggregated_metrics(evaluation.evaluated_sample_results())

        assert metrics["exposure"]["num_samples"] == 5
        assert metrics["exposure"]["coverage"] == 0.25
        assert metrics["exposure"]["_value_"] == pytest.approx(0.5 / 3600.0)
        assert metrics["critical_recall"]["num_critical"]["_value_"] == 5

    def test_single_samples_have_no_duration(self):
        """Samples that belong to no sequence count for the recall, but tell nothing about how long an error lasts."""
        metrics = _evaluate([([], [_car()])])

        assert metrics["exposure"]["_value_"] == 0.0
        assert metrics["critical_recall"]["_value_"] == 0.0
        for name in ("persistent_misses", "persistent_ghosts"):
            assert metrics[name]["_value_"] is None
            assert metrics[name]["upper_bound"] is None
        assert metrics["persistent_misses"]["objects"] == {"_value_": None, "lower_bound": None, "num_objects": 0}


class TestSafetySweep:
    """Tests recommending a confidence threshold."""

    @staticmethod
    def _sweep(frames: Sequence[tuple], config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Evaluate the sweep at a few thresholds."""
        return _evaluate(frames, {"confidence_sweep": {"thresholds": [0.25, 0.5, 0.75], **(config or {})}})["confidence_sweep"]

    def test_recommends_the_highest_threshold_that_keeps_the_objects(self):
        """Ghosts below the confidence of the car ahead can be left out."""
        frames = [([_seen(confidence=0.6), _seen(x=14.0, y=5.0, confidence=0.3)], [_car()])] * 10

        sweep = self._sweep(frames)

        hours = 1.0 / 3600.0
        assert sweep["_value_"] == 0.5
        assert sweep["at_0.25"] == {
            "_value_": 1.0,
            "critical_ghosts": 1.0,
            "persistent_misses": 0.0,
            "persistent_ghosts": pytest.approx(1.0 / hours),
        }
        assert sweep["at_0.5"] == {"_value_": 1.0, "critical_ghosts": 0.0, "persistent_misses": 0.0, "persistent_ghosts": 0.0}
        assert sweep["at_0.75"] == {
            "_value_": 0.0,
            "critical_ghosts": 0.0,
            "persistent_misses": pytest.approx(1.0 / hours),
            "persistent_ghosts": 0.0,
        }

    def test_allows_a_small_loss_unless_an_object_is_missed_persistently(self):
        """Losing 6 of 100 samples of the car ahead is acceptable if they are spread, but not one after the other."""
        spread = [([_seen(confidence=0.4 if index % 16 == 0 else 0.9)], [_car()]) for index in range(96)]
        in_a_row = [([_seen(confidence=0.4 if index < 6 else 0.9)], [_car()]) for index in range(96)]

        assert self._sweep(spread, {"max_recall_loss": 0.0625})["_value_"] == 0.75
        assert self._sweep(spread, {"max_recall_loss": 0.06})["_value_"] == 0.25
        assert self._sweep(in_a_row, {"max_recall_loss": 0.0625})["_value_"] == 0.25

    def test_never_recommends_less_than_the_configured_threshold(self):
        """The detector is not evaluated below the thresholds it is operated at."""
        frames = [([_seen(confidence=0.9)], [_car()])] * 3

        assert _evaluate(frames, {"confidence_threshold": 0.85, "confidence_sweep": {"thresholds": [0.5]}})["confidence_sweep"][
            "_value_"
        ] == pytest.approx(0.85)
        assert _evaluate([([], [])] * 3)["confidence_sweep"]["_value_"] is None

    def test_agrees_with_evaluations_at_each_threshold(self):
        """The sweep holds the values an evaluation operated at the threshold reports."""
        confidences = [0.9, 0.3, 0.6, 0.2, 0.1, 0.4, 0.3, 0.2, 0.9, 0.7]
        frames = [
            ([_seen(confidence=confidence), _seen(x=14.0, y=5.0, confidence=1.0 - confidence)], [_car()])
            for confidence in confidences * 3
        ]
        sweep = self._sweep(frames)

        for threshold in (0.25, 0.5, 0.75):
            metrics = _evaluate(frames, {"confidence_threshold": threshold})
            assert sweep[f"at_{threshold}"] == {
                "_value_": metrics["critical_recall"]["_value_"],
                "critical_ghosts": metrics["critical_ghosts"]["_value_"],
                "persistent_misses": metrics["persistent_misses"]["_value_"],
                "persistent_ghosts": metrics["persistent_ghosts"]["_value_"],
            }


class TestObjectDetectionSafety:
    """Tests the evaluation the metrics compose."""

    def setup_method(self):
        """Create an evaluation with its default configuration."""
        self.evaluation = ObjectDetectionSafety()

    def test_reports_no_overall_value(self):
        """Missed objects and ghosts are no equal errors, so no single value combines them."""
        metrics = _evaluate([([_seen()], [_car()])] * 3)

        assert list(metrics) == [
            "_value_",
            "exposure",
            "critical_recall",
            "critical_ghosts",
            "persistent_misses",
            "persistent_ghosts",
            "distance_error",
            "confidence_sweep",
        ]
        assert metrics["_value_"] is None

    def test_without_samples(self):
        """Nothing evaluated shows nothing."""
        metrics = self.evaluation.compute_aggregated_metrics([])

        assert metrics["exposure"] == {
            "_value_": 0.0,
            "num_samples": 0,
            "coverage": None,
            "max_interval": None,
            "num_id_jumps": 0,
        }
        for name in ("critical_recall", "critical_ghosts", "persistent_misses", "persistent_ghosts", "distance_error"):
            assert metrics[name]["_value_"] is None

    def test_results_are_written_as_json(self, tmp_path):
        """The records of the samples and the results, among them the errors found, can be written to the results file."""
        _record(self.evaluation, [([_seen(x=14.0, y=5.0)], [_car()])] * 10)

        results = self.evaluation.compute_aggregated_metrics(self.evaluation.evaluated_sample_results())

        assert json.loads(json.dumps(results))["persistent_misses"]["events"][0]["duration"] == pytest.approx(1.0)
        assert json.dumps(self.evaluation.evaluated_sample_results())

    def test_limits_can_ask_for_evidence(self):
        """A second without any error passes a limit on the rate, but not on its bound, for which it is too little evidence."""
        self.evaluation.configure({"limits": ["persistent_misses <= 1.0", "persistent_misses.upper_bound <= 1.0"]})
        _record(self.evaluation, [([_seen()], [_car()])] * 10)

        limits = self.evaluation.finalize()["limits"]

        assert [check["passed"] for check in limits["checks"]] == [True, False]

    def test_reads_the_ego_vehicle_as_context(self):
        """The predictions are evaluated against the labels, while the ego vehicle only tells which of them matter."""
        inputs = self.evaluation.inputs()

        assert {name: declared.role for name, declared in inputs.items() if name != "label_meta_info"} == {
            "prediction": EVALUATED,
            "label": REFERENCE,
            "ego_data": CONTEXT,
        }

    def test_runs_together_with_other_evaluations(self):
        """The detection and the criticality of the ego vehicle can be evaluated on the same samples."""
        inputs = merged_inputs([ObjectDetection3D(), self.evaluation, Criticality()])

        assert inputs["ego_data"].role == EVALUATED
        assert merged_inputs([Criticality(), self.evaluation])["ego_data"].role == EVALUATED

    def test_configures_single_limits_of_the_safety_zone(self):
        """A limit given on its own replaces its default, all others stay."""
        config = self.evaluation.configure({"safety_zone": {"ego": {"reaction_time": 1.0}}})

        assert config["safety_zone"]["ego"]["reaction_time"] == 1.0
        assert config["safety_zone"]["ego"]["deceleration"] == 3.5

    @pytest.mark.parametrize(
        "config, error",
        [
            ({"safety_zone": {"ego": {"deceleration": 0.0}}}, "'safety_zone.ego.deceleration' to be positive"),
            ({"matching_threshold": 0.0}, "'matching_threshold' to be positive"),
            ({"temporal_tolerance": -0.1}, "'temporal_tolerance' to be zero or positive"),
            ({"statistical_confidence": 1.0}, "'statistical_confidence' to be between 0 and 1"),
        ],
    )
    def test_rejects_an_invalid_configuration(self, config, error):
        """A value out of its range is reported by its name."""
        with pytest.raises(ValueError, match=f"Evaluation 'object_detection_safety' expects {error}"):
            self.evaluation.configure(config)

    def test_visualizes_the_critical_objects(self):
        """The critical objects are published by whether they are perceived, next to the critical ghosts."""
        _record(self.evaluation, [([], [])])  # provides the transforms
        label, _ = labels([_car(), _car(x=-12.0), _car(x=300.0)])
        messages = {
            "prediction": object_list([_seen(), _seen(x=14.0, y=5.0), _seen(x=200.0)]),
            "label": label,
            "ego_data": ego_data(vel_lon=_SPEED, stamp=_START),
        }

        outputs = self.evaluation.visualize_sample(**messages)

        assert self.evaluation.visualization_outputs() == dict.fromkeys(outputs, ObjectList)
        assert {name: [obj.id for obj in output.objects] for name, output in outputs.items()} == {
            "critical_perceived": [0],
            "critical_missed": [1],
            "critical_ghosts": [0],
        }
        assert len(outputs["critical_ghosts"].objects) == 1

    def test_visualizes_nothing_without_velocity_of_the_ego_vehicle(self):
        """Without safety zone, no object is critical."""
        _record(self.evaluation, [([], [])])
        label, _ = labels([_car()])

        outputs = self.evaluation.visualize_sample(prediction=object_list([_seen()]), label=label, ego_data=ego_data())

        assert all(output.objects == [] for output in outputs.values())

    def test_teleporting_ego_vehicle_splits_the_sequence(self):
        """A simulation that moves the ego vehicle to another start continues no miss from before."""
        _record(self.evaluation, [([], [_car()])] * 4)
        for entry in self.evaluation.evaluated_sample_results()[2:]:
            entry["position"] = (entry["position"][0] + 1000.0, 0.0)

        metrics = self.evaluation.compute_aggregated_metrics(self.evaluation.evaluated_sample_results())

        assert self.evaluation.evaluated_sample_results()[1]["position"] == (pytest.approx(0.8), 0.0)
        assert metrics["persistent_misses"]["longest"] == pytest.approx(0.2)
