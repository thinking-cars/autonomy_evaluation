# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the outcome of a matching at a confidence threshold.

The matching itself is tested through the 3D object detection evaluation, see ``test_ObjectDetection3D.py``.
"""

from __future__ import annotations

import pytest
from autonomy_evaluation.evaluations.Metric import Sample
from autonomy_evaluation.evaluations.perception.object_detection.matching import (
    CLASS_NAMES,
    ConfidenceThresholds,
    matches,
)
from tests.evaluations.perception.object_detection.messages import ground_truth, labels, object_list, prediction

_THRESHOLD = 2.0


def _sample(predictions: list, gts: list) -> Sample:
    """Build a sample of predictions and ``ground_truth`` pairs."""
    messages = {"prediction": object_list(predictions), "label": labels(gts)[0]}
    class_ranges = dict.fromkeys(CLASS_NAMES.values(), 50.0)
    return Sample(messages, config={"bike_rack_filtered_classes": [], "class_ranges": class_ranges})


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
