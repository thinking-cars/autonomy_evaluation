# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the outcome of a matching at a confidence threshold, and for perceived objects and ghosts of any class.

The matching itself is tested through the 3D object detection evaluation, see ``test_ObjectDetection3D.py``.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

import pytest
from autonomy_evaluation.evaluations.Metric import Sample
from autonomy_evaluation.evaluations.perception.object_detection.matching import (
    ConfidenceThresholds,
    ghosts,
    matches,
    perceptions,
)
from perception_msgs.msg import ObjectClassification
from tests.evaluations.perception.object_detection.messages import ground_truth, labels, object_list, prediction

CAR = ObjectClassification.CAR
UTILITY = ObjectClassification.UTILITY
PEDESTRIAN = ObjectClassification.PEDESTRIAN
UNKNOWN = ObjectClassification.UNKNOWN

_THRESHOLD = 2.0


def _sample(predictions: list, gts: list) -> Sample:
    """Build a sample of predictions and ``ground_truth`` pairs."""
    messages = {"prediction": object_list(predictions), "label": labels(gts)[0]}
    return Sample(messages, config={"bike_rack_filtered_classes": []})


def _random_sample(rng: random.Random) -> Sample:
    """Build a sample so crowded that predictions compete for labels, also for those of other classes."""

    def place() -> dict:
        return {"x": rng.uniform(0.0, 8.0), "y": rng.uniform(0.0, 8.0), "yaw": rng.uniform(-3.0, 3.0), "length": 2.0}

    gts = [ground_truth(**place(), classes=(rng.choice([CAR, PEDESTRIAN]),)) for _ in range(6)]
    predictions = [
        prediction(**place(), class_type=rng.choice([CAR, PEDESTRIAN, UNKNOWN]), confidence=rng.random()) for _ in range(9)
    ]
    return _sample(predictions, gts)


class TestConfidenceThresholds:
    """Tests leaving out the predictions below a confidence."""

    @pytest.mark.parametrize(
        "classes, confidence, is_kept",
        [
            (("car",), 0.5, True),  # just reaches the threshold of cars
            (("car",), 0.4, False),
            (("pedestrian",), 0.3, True),  # pedestrians only need the general one
            (("pedestrian",), 0.1, False),
            (("pedestrian", "car"), 0.3, True),  # reaches that of a pedestrian
            ((), 0.3, True),
        ],
    )
    def test_keeps_predictions_reaching_the_thresholds(self, classes, confidence, is_kept):
        """A prediction must reach the general threshold and that of any of its classes."""
        config = ConfidenceThresholds.default_config()
        config["confidence_threshold"] = 0.2
        config["class_confidence_thresholds"]["car"] = 0.5

        thresholds = ConfidenceThresholds.from_config(config)

        assert thresholds.keep({"classes": classes, "confidence_score": confidence}) == is_kept

    def test_raising_the_threshold_never_lowers_it(self):
        """A threshold below the configured one changes nothing."""
        thresholds = ConfidenceThresholds(0.4)

        assert thresholds.raised_to(0.3) == thresholds
        assert thresholds.raised_to(0.6).minimum == 0.6

    def test_matching_leaves_predictions_out(self):
        """A prediction below the threshold claims no label, so that another one can."""
        sample = _sample([prediction(x=1.0, confidence=0.9), prediction(x=0.0, confidence=0.3)], [ground_truth(x=0.0)])

        assert matches(sample, _THRESHOLD) == [0, -1]
        assert matches(sample, _THRESHOLD, ConfidenceThresholds(0.5)) == [0, None]


class TestPerceptions:
    """Tests finding the prediction that perceives an object, whatever its class."""

    @staticmethod
    def _perceived(predictions: list, gts: list, threshold: float = 0.0) -> List[Optional[Tuple[float, bool]]]:
        """Return the confidence of the prediction perceiving each label and whether it is one of its classes."""
        found = perceptions(_sample(predictions, gts), _THRESHOLD, ConfidenceThresholds(threshold))
        return [None if entry is None else (entry[0]["confidence_score"], entry[1]) for entry in found]

    def test_detected_object_is_perceived(self):
        """Every true positive is perceived as its class."""
        assert self._perceived([prediction(x=1.0, confidence=0.5)], [ground_truth(x=0.0)]) == [(0.5, True)]

    @pytest.mark.parametrize("class_type", [PEDESTRIAN, UNKNOWN])
    def test_object_of_another_class_is_perceived(self, class_type):
        """A car detected as a pedestrian or as an unknown obstacle is no true positive, but the obstacle is perceived."""
        assert self._perceived([prediction(class_type=class_type, confidence=0.5)], [ground_truth()]) == [(0.5, False)]

    def test_object_is_perceived_where_the_footprints_overlap(self):
        """A truck of which only the rear is detected is perceived, although its center is far off."""
        truck = ground_truth(x=10.0, length=12.0, width=2.5, classes=(UTILITY,))

        assert self._perceived([prediction(x=5.0, length=3.0, width=2.0, confidence=0.5)], [truck]) == [(0.5, False)]
        assert self._perceived([prediction(x=1.0, length=3.0, width=2.0, confidence=0.5)], [truck]) == [None]

    def test_prediction_perceives_a_single_object(self):
        """Of two pedestrians next to each other, one prediction perceives the closest one only."""
        gts = [ground_truth(x=0.0, classes=(PEDESTRIAN,)), ground_truth(x=1.0, classes=(PEDESTRIAN,))]

        assert self._perceived([prediction(x=0.8, confidence=0.5)], gts) == [None, (0.5, False)]

    def test_detections_of_the_class_come_first(self):
        """A more confident prediction of another class takes no object that is detected as its class."""
        gts = [ground_truth(x=0.0), ground_truth(x=1.5)]
        predictions = [prediction(x=0.1, class_type=PEDESTRIAN, confidence=0.9), prediction(x=0.0, confidence=0.5)]

        assert self._perceived(predictions, gts) == [(0.5, True), (0.9, False)]

    def test_object_perceived_at_a_threshold_is_perceived_at_every_lower_one(self):
        """Leaving out predictions never makes another object perceived, which the choice of a threshold builds on."""
        rng = random.Random(5)
        num_lost = 0
        for _ in range(200):
            sample = _random_sample(rng)
            before = {index for index, entry in enumerate(perceptions(sample, _THRESHOLD)) if entry is not None}
            for threshold in (0.2, 0.4, 0.6, 0.8):
                found = perceptions(sample, _THRESHOLD, ConfidenceThresholds(threshold))
                perceived = {index for index, entry in enumerate(found) if entry is not None}
                assert perceived <= before
                num_lost += len(before - perceived)
                before = perceived
        assert num_lost > 0

    def test_every_detected_object_is_perceived(self):
        """The objects perceived as their class are those the matching detects."""
        rng = random.Random(6)
        for _ in range(50):
            sample = _random_sample(rng)
            detected = {index for index in matches(sample, _THRESHOLD) if index != -1}

            assert {index for index, entry in enumerate(perceptions(sample, _THRESHOLD)) if entry and entry[1]} == detected


class TestGhosts:
    """Tests finding the predictions that lie on no object."""

    @staticmethod
    def _ghosts(predictions: list, gts: list, confidence: ConfidenceThresholds = ConfidenceThresholds()) -> List[float]:
        """Return the confidences of the ghosts of a sample."""
        return [ghost["confidence_score"] for ghost in ghosts(_sample(predictions, gts), _THRESHOLD, confidence)]

    def test_prediction_on_no_object_is_a_ghost(self):
        """Where there is no obstacle, any prediction is a ghost, also one of an unknown obstacle."""
        predictions = [prediction(x=0.0, confidence=0.4), prediction(x=9.0, class_type=UNKNOWN, confidence=0.6)]

        assert self._ghosts(predictions, []) == [0.6, 0.4]
        assert self._ghosts(predictions, [ground_truth(x=9.5)]) == [0.4]

    @pytest.mark.parametrize("classes", [(CAR,), (PEDESTRIAN,), (UNKNOWN,), ()])
    def test_false_positive_on_an_object_is_no_ghost(self, classes):
        """A second prediction, one of another class and one on an object that is not evaluated lie on an obstacle."""
        predictions = [prediction(x=0.0, confidence=0.9), prediction(x=0.5, confidence=0.4)]

        assert self._ghosts(predictions, [ground_truth(classes=classes)]) == []

    def test_ghost_counts_once(self):
        """Several predictions of the same obstacle that is not there, e.g. of different classes, are a single ghost."""
        predictions = [prediction(x=0.0, confidence=0.4), prediction(x=1.0, class_type=PEDESTRIAN, confidence=0.6)]

        assert self._ghosts(predictions, []) == [0.6]

    def test_ghost_left_out_covers_no_other(self):
        """A ghost below the threshold of its class does not hide another one that reaches its own."""
        predictions = [prediction(x=0.0, confidence=0.6), prediction(x=1.0, class_type=PEDESTRIAN, confidence=0.4)]

        assert self._ghosts(predictions, [], ConfidenceThresholds(classes=(("car", 0.7),))) == [0.4]

    def test_one_run_holds_the_ghosts_at_every_threshold(self):
        """The ghosts at a threshold are those of all predictions that reach it."""
        rng = random.Random(7)
        num_ghosts = 0
        for _ in range(200):
            sample = _random_sample(rng)
            sample["label"].objects = sample["label"].objects[:1]
            confidences = [ghost["confidence_score"] for ghost in ghosts(sample, _THRESHOLD)]
            for threshold in (0.3, 0.7):
                found = ghosts(sample, _THRESHOLD, ConfidenceThresholds(threshold))
                assert [ghost["confidence_score"] for ghost in found] == [value for value in confidences if value >= threshold]
            num_ghosts += len(confidences)
        assert num_ghosts > 200

    def test_ghosts_and_perceptions_judge_the_same_predictions(self):
        """No prediction can perceive an object without being a ghost where there is none, whatever its class."""
        rng = random.Random(8)
        for _ in range(50):
            sample = _random_sample(rng)
            confidences = {entry[0]["confidence_score"] for entry in perceptions(sample, _THRESHOLD) if entry is not None}
            for obj in sample["prediction"].objects:
                if obj.existence_probability in confidences:
                    assert self._ghosts([obj], []) == [obj.existence_probability]
