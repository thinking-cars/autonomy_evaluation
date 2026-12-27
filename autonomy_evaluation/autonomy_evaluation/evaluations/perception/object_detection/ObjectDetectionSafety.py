# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Evaluation of the safety of a 3D object detection: whether the ego vehicle perceives what it could collide with.

The 3D object detection evaluation rates how well a detector finds the objects of
a dataset, each alike. This evaluation asks what its errors mean for the ego
vehicle that relies on it, e.g. an automated driving system in deployment:

- Only objects in the safety zone count, i.e. those a collision with cannot be
  excluded while the ego vehicle reacts and brakes to a standstill (see
  :mod:`~autonomy_evaluation.evaluations.perception.object_detection.safety_zone`).
- An error counts once it lasts for longer than the system using the detections
  tolerates, as stated in temporal logic (see
  :mod:`~autonomy_evaluation.evaluations.temporal_logic`).
- Errors are reported as rates over the time evaluated, with the bounds that
  this time can show with statistical confidence.

It reads the ``ego_data`` of the ego vehicle next to the predictions and labels of
the 3D object detection. The metrics are described in
:mod:`~autonomy_evaluation.evaluations.perception.object_detection.SafetyMetrics`,
the method, its assumptions, its validation and the research it builds on in
``docs/DETECTION_SAFETY.md``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from autonomy_evaluation.evaluations.Evaluation import Evaluation
from autonomy_evaluation.evaluations.Metric import Sample
from autonomy_evaluation.evaluations.perception.object_detection.DetectionMetrics import DetectedObjects
from autonomy_evaluation.evaluations.perception.object_detection.matching import ConfidenceThresholds
from autonomy_evaluation.evaluations.perception.object_detection.safety_zone import check_zone, zone_defaults
from autonomy_evaluation.evaluations.perception.object_detection.SafetyMetrics import (
    CriticalGhosts,
    CriticalObjects,
    CriticalRecall,
    DistanceError,
    Exposure,
    PersistentGhosts,
    PersistentMisses,
    SafetySweep,
)
from autonomy_evaluation.utils.PerceptionMsgsUtils import PerceptionMsgsUtils
from perception_msgs_utils.state_getters import get_x, get_y, get_yaw


class ObjectDetectionSafety(Evaluation):
    """Evaluation of the safety of a 3D object detection, see the module docstring.

    It reports no overall value, as missed objects and ghosts are no equal
    errors that a single score could trade against each other.
    """

    VERSION = "1.0.0"
    RELEASE_NOTES = {
        "1.0.0": "Initial implementation",
    }

    AREA = "perception"

    TITLE = "3D Object Detection Safety"

    def __init__(self) -> None:
        """Name the evaluation."""
        super().__init__(
            name="object_detection_safety",
            description="Safety of a 3D object detection for the ego vehicle relying on it: whether it perceives the objects "
            "the ego vehicle could collide with before it comes to a stop, how long it misses them, and how often it "
            "reports ghosts there.",
        )

    def metrics(self) -> List[Any]:
        """Compose the evaluation of the critical recall and ghosts, their persistence, the distance error and the sweep."""
        return [
            DetectedObjects(),
            CriticalObjects(),
            Exposure(),
            CriticalRecall(),
            CriticalGhosts(),
            PersistentMisses(),
            PersistentGhosts(),
            DistanceError(),
            SafetySweep(),
        ]

    def default_config(self) -> Dict[str, Any]:
        """Configure the operating point, the matching, the safety zone and the requirements shared by all metrics.

        Returns:
            ``confidence_threshold``, ``class_confidence_thresholds``:
            confidences below which predictions are left out, in general and of
            each class; by default, all published predictions count.
            ``matching_threshold``: BEV center distance in meters below which a
            prediction matches or lies on a label.
            ``bike_rack_filtered_classes``: classes excluded from predictions and
            labels when their BEV center falls inside a bike rack.
            ``safety_zone``: limits of the motion of the ego vehicle and of the
            objects, see ``safety_zone.zone_defaults``.
            ``temporal_tolerance``: seconds a missed object or a ghost may last
            before it counts, which add to the reaction time of the ego vehicle.
            ``statistical_confidence``: confidence of the bounds of the rates and shares.
        """
        return {
            **ConfidenceThresholds.default_config(),
            "matching_threshold": 2.0,
            "bike_rack_filtered_classes": ["bicycle", "motorcycle"],
            "safety_zone": zone_defaults(),
            "temporal_tolerance": 0.5,
            "statistical_confidence": 0.95,
        }

    def configure(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Apply a configuration and check it.

        Raises:
            ValueError: The configuration is invalid, see
                :meth:`Evaluation.configure`, or a limit is out of its range.
        """
        effective = super().configure(config)
        try:
            check_zone(effective["safety_zone"])
        except ValueError as exception:
            raise ValueError(f"Evaluation '{self.name}' {exception}") from exception
        if effective["matching_threshold"] <= 0.0:
            raise ValueError(
                f"Evaluation '{self.name}' expects 'matching_threshold' to be positive, not {effective['matching_threshold']!r}"
            )
        if effective["temporal_tolerance"] < 0.0:
            raise ValueError(
                f"Evaluation '{self.name}' expects 'temporal_tolerance' to be zero or positive, not "
                f"{effective['temporal_tolerance']!r}"
            )
        if not 0.0 < effective["statistical_confidence"] < 1.0:
            raise ValueError(
                f"Evaluation '{self.name}' expects 'statistical_confidence' to be between 0 and 1, not "
                f"{effective['statistical_confidence']!r}"
            )
        return effective

    def sample_position(self, sample: Sample) -> Optional[Tuple[float, float]]:
        """Report the position of the ego vehicle, so that a teleport, e.g. of a simulation, splits the sequence."""
        ego_data = sample["ego_data"]
        return PerceptionMsgsUtils.geometric_center(ego_data.state, get_x(ego_data), get_y(ego_data), get_yaw(ego_data))
