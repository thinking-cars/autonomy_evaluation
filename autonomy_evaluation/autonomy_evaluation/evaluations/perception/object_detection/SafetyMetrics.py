# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Metrics of the safety of the 3D object detection: whether the ego vehicle perceives what it could collide with.

Every metric compares the ``prediction`` object list of a detector with the
``label`` object list of a dataset like those of the 3D object detection, but only
where it matters for the safety of the ego vehicle, whose motion it reads from
``ego_data``. An object or ghost is critical while it is in the safety zone (see
:mod:`~autonomy_evaluation.evaluations.perception.object_detection.safety_zone`),
an object is perceived if a prediction lies on it, whatever its class, and a ghost
is a prediction that lies on no labeled object (see
:mod:`~autonomy_evaluation.evaluations.perception.object_detection.matching`):

- ``exposure``: the time evaluated, which the rates of all other metrics refer to.
- ``critical_recall``: the share of the critical objects that are perceived.
- ``critical_ghosts``: the critical ghosts per frame.
- ``persistent_misses``: how often a critical object is missed for longer than
  tolerated, with an upper confidence bound on its rate.
- ``persistent_ghosts``: how often a critical ghost lasts for longer than
  tolerated, with an upper confidence bound on its rate.
- ``distance_error``: by how much farther away critical objects are perceived
  than they are.
- ``confidence_sweep``: the same at every confidence threshold, and the highest
  threshold that hardly costs any critical recall.

The critical objects of each sample are shared by all metrics through the
internal ``critical_objects`` metric, which also follows them over the samples.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import rclpy.logging
from autonomy_evaluation.evaluations.Metric import Aggregation, CONTEXT, Input, Metric, Sample, Value, ValueTree
from autonomy_evaluation.evaluations.perception.object_detection.DetectionMetrics import DetectedObjects, detection_inputs
from autonomy_evaluation.evaluations.perception.object_detection.matching import (
    CLASS_SEPARATOR,
    ConfidenceThresholds,
    footprints,
    ghosts,
    perceptions,
    prediction_in_label_frame,
    prepared_objects,
)
from autonomy_evaluation.evaluations.perception.object_detection.safety_zone import (
    ego_motion,
    EgoMotion,
    fixed_positions,
    road_user_types,
    separations,
)
from autonomy_evaluation.evaluations.sampling import sampling_period
from autonomy_evaluation.evaluations.temporal_logic import episodes, persisting
from autonomy_evaluation.utils.PlanarUtils import PlanarUtils
from autonomy_evaluation.utils.StatisticsUtils import StatisticsUtils
from perception_msgs.msg import EgoData, ObjectList

# Name under which a ghost of no evaluated class is reported
_UNKNOWN = "unknown"

# Number of persistent errors listed with the results, the longest ones first
_MAX_EVENTS = 20

# Quantile of the distance errors that is reported as their value
_DISTANCE_ERROR_QUANTILE = 0.95

_LOGGER = rclpy.logging.get_logger("object_detection_safety")


@dataclass(frozen=True)
class _Track:
    """A critical object or ghost followed over the samples of a drive.

    Attributes:
        object_id: ID of the labeled object, ``None`` for a ghost.
        classes: Its classes joined with ``|``.
        members: Position of each sample it is critical at within the drive,
            and its position among the critical objects or ghosts of that sample.
    """

    object_id: Optional[int]
    classes: str
    members: List[Tuple[int, int]]


@dataclass(frozen=True)
class _Drive:
    """A contiguous sequence of samples whose critical objects and ghosts are known.

    Attributes:
        entries: Recorded entries of the samples.
        records: Records of the internal ``critical_objects`` metric of the samples.
        stamps: Stamps of the samples in seconds.
        period: Sampling period in seconds, ``None`` if it is not known, e.g.
            for a single sample, so that nothing can be told over time.
        tracks: The critical labeled objects followed over the samples.
    """

    entries: List[Dict[str, Any]]
    records: List[Dict[str, Any]]
    stamps: List[Optional[float]]
    period: Optional[float]
    tracks: List[_Track]


def safety_inputs() -> Dict[str, Input]:
    """Declare the inputs of the safety metrics: those of the detection metrics, and the ``ego_data`` as context."""
    return {**detection_inputs(), "ego_data": Input(EgoData, CONTEXT)}


# ----------------------------------------------------------------------
# Critical objects and ghosts of a sample
# ----------------------------------------------------------------------


def critical_labels(sample: Sample) -> List[int]:
    """Find the positive labels of a sample in the safety zone.

    Args:
        sample: Sample whose ego vehicle has a velocity.

    Returns:
        Their positions among the labels of ``matching.prepared_objects``.
    """

    def find() -> List[int]:
        labels = prepared_objects(sample)[1]
        positive = [index for index, label in enumerate(labels) if label["positive"]]
        is_critical = _are_critical(sample, [labels[index] for index in positive])
        return [index for index, critical in zip(positive, is_critical) if critical]

    return sample.memo("critical_labels", find)


def critical_ghosts(sample: Sample) -> List[Dict[str, Any]]:
    """Find the ghosts of a sample in the safety zone that reach the configured confidence thresholds.

    Args:
        sample: Sample whose ego vehicle has a velocity.

    Returns:
        The prediction records of the ghosts, in descending order of confidence.
    """

    def find() -> List[Dict[str, Any]]:
        found = ghosts(sample, sample.config["matching_threshold"], ConfidenceThresholds.from_config(sample.config))
        return [ghost for ghost, critical in zip(found, _are_critical(sample, found)) if critical]

    return sample.memo("critical_ghosts", find)


def _are_critical(sample: Sample, records: List[Dict[str, Any]]) -> np.ndarray:
    """Decide which objects of a sample are in the safety zone of the ego vehicle."""
    return separations(ego_motion(sample), records, sample.config["safety_zone"], sample.config["temporal_tolerance"]) <= 0.0


def _distances(ego: EgoMotion, records: List[Dict[str, Any]]) -> np.ndarray:
    """Compute the distances between the footprint of the ego vehicle and those of objects in meters."""
    return PlanarUtils.rectangle_distance(ego.rectangle, footprints(records)) if records else np.empty(0)


class CriticalObjects(Metric):
    """Internal metric finding the critical objects and ghosts of each sample, from which all safety metrics derive."""

    NAME = "critical_objects"
    INTERNAL = True

    def inputs(self) -> Dict[str, Input]:
        """Read the predictions, the labels and the ego vehicle."""
        return safety_inputs()

    def compute_sample(self, sample: Sample) -> Optional[Dict[str, Any]]:
        """Find the critical objects and ghosts of a sample at the configured confidence thresholds.

        Returns:
            ``{"num_labels", "labels", "num_ghosts", "ghosts"}``: the number of
            positive labels, one ``{"id", "classes", "position", "speed",
            "perceived", "same_class", "as_critical", "distance_error"}`` entry
            per critical one, the number of ghosts, and one ``{"classes",
            "confidence", "position", "velocity"}`` entry per critical one.
            Positions are given in the frame of the ego data. ``same_class``
            tells whether an object is perceived as one of its classes,
            ``as_critical`` whether the prediction perceiving it is critical
            too, and ``distance_error`` by how many meters farther away it is
            perceived, ``None`` for an object that is not. ``None`` without
            velocity of the ego vehicle, which then has no safety zone.
        """
        ego = ego_motion(sample)
        if ego is None:
            return None
        labels = prepared_objects(sample)[1]
        confidence = ConfidenceThresholds.from_config(sample.config)
        threshold = sample.config["matching_threshold"]
        critical = critical_labels(sample)
        perceived = perceptions(sample, threshold, confidence)

        found = [index for index in critical if perceived[index] is not None]
        predictions = [perceived[index][0] for index in found]
        errors = _distances(ego, predictions) - _distances(ego, [labels[index] for index in found])
        outcomes = {
            index: {"same_class": perceived[index][1], "as_critical": bool(as_critical), "distance_error": float(error)}
            for index, as_critical, error in zip(found, _are_critical(sample, predictions), errors)
        }
        positions, velocities = fixed_positions(sample, [labels[index] for index in critical])
        of_ghosts = critical_ghosts(sample)
        ghost_positions, ghost_velocities = fixed_positions(sample, of_ghosts)
        return {
            "num_labels": sum(label["positive"] for label in labels),
            "labels": [
                {
                    "id": int(labels[index]["object"].id),
                    "classes": CLASS_SEPARATOR.join(labels[index]["classes"]),
                    "position": tuple(position),
                    "speed": math.hypot(*velocity),
                    "perceived": index in outcomes,
                    **outcomes.get(index, {"same_class": False, "as_critical": False, "distance_error": None}),
                }
                for index, position, velocity in zip(critical, positions.tolist(), velocities.tolist())
            ],
            "num_ghosts": len(ghosts(sample, threshold, confidence)),
            "ghosts": [
                {
                    "classes": CLASS_SEPARATOR.join(ghost["classes"]) or _UNKNOWN,
                    "confidence": ghost["confidence_score"],
                    "position": tuple(position),
                    "velocity": tuple(velocity),
                }
                for ghost, position, velocity in zip(of_ghosts, ghost_positions.tolist(), ghost_velocities.tolist())
            ],
        }

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Follow the critical objects over the contiguous sequences of the samples.

        Returns:
            ``{"drives", "num_id_jumps"}``: the sequences (:class:`_Drive`), and
            how often the ID of a critical label moved on to another object.
        """
        drives: List[_Drive] = []
        num_id_jumps = 0
        for sequence in aggregation.sequences():
            entries = [entry for entry in sequence if entry["metrics"][self.name] is not None]
            if not entries:
                continue
            records = aggregation.records(self.name, entries)
            stamps = [entry.get("stamp") for entry in entries]
            period = None if None in stamps else sampling_period(sequence)
            tracks: List[_Track] = []
            if period is not None:
                tracks, jumps = _follow_labels(records, stamps, aggregation.config)
                num_id_jumps += jumps
            drives.append(_Drive(entries, records, stamps, period, tracks))
        if num_id_jumps:
            _LOGGER.warning(
                f"The IDs of critical labels moved on to other objects {num_id_jumps} times: the dataset does not keep the ID "
                "of an object over its samples, which hides objects that are missed for long",
                once=True,
            )
        return {"drives": drives, "num_id_jumps": num_id_jumps}

    def visualization_outputs(self) -> Dict[str, Any]:
        """Publish the critical objects by whether they are perceived, and the critical ghosts."""
        return {"critical_perceived": ObjectList, "critical_missed": ObjectList, "critical_ghosts": ObjectList}

    def visualize_sample(self, sample: Sample) -> Dict[str, Any]:
        """Select the critical labels that are perceived, those that are missed and the critical ghosts, in the label frame."""
        perceived: List[Any] = []
        missed: List[Any] = []
        of_ghosts: List[Any] = []
        if ego_motion(sample) is not None:
            labels = prepared_objects(sample)[1]
            confidence = ConfidenceThresholds.from_config(sample.config)
            by_label = perceptions(sample, sample.config["matching_threshold"], confidence)
            for index in critical_labels(sample):
                (missed if by_label[index] is None else perceived).append(labels[index]["object"])
            of_ghosts = [ghost["object"] for ghost in critical_ghosts(sample)]
        header = sample["label"].header
        return {
            "critical_perceived": ObjectList(header=header, objects=perceived),
            "critical_missed": ObjectList(header=header, objects=missed),
            "critical_ghosts": ObjectList(header=prediction_in_label_frame(sample).header, objects=of_ghosts),
        }


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------


class _SafetyMetric(Metric):
    """Metric of the safety of the 3D object detection, which builds on the critical objects of the samples."""

    def inputs(self) -> Dict[str, Input]:
        """Read the predictions, the labels and the ego vehicle."""
        return safety_inputs()

    def requires(self) -> Tuple[str, ...]:
        """Build on the evaluated classes and the critical objects."""
        return (DetectedObjects.NAME, CriticalObjects.NAME)


class Exposure(_SafetyMetric):
    """Time evaluated in hours, to which the rates of the other safety metrics refer.

    Each sample with velocity of the ego vehicle counts for the sampling period
    of its sequence. A sequence of a single sample has none, so it only counts
    for the metrics of single samples.
    """

    NAME = "exposure"
    LABEL = "Evaluated time"
    UNIT = "h"
    DESCRIPTION = "Time evaluated, which the rates of missed objects and ghosts refer to."
    SUMMARY = True

    def values(self) -> ValueTree:
        """Describe what limits the evidence of the evaluated time."""
        return {
            "coverage": Value("Coverage", None, True, "Share of the samples with velocity of the ego vehicle."),
            "max_interval": Value(
                "Longest interval",
                "s",
                False,
                "Longest time between two samples of a sequence, e.g. if the detector skipped some.",
            ),
            "num_id_jumps": Value(
                "ID jumps", None, False, "How often the ID of a critical label moved on to another object, which hides misses."
            ),
        }

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Sum up the time evaluated.

        Returns:
            ``{"_value_", "num_samples", "coverage", "max_interval",
            "num_id_jumps"}``: the time in hours, the number of evaluated
            samples, their share of all samples, the longest interval between
            two consecutive samples of a sequence in seconds, both ``None``
            without any, and how often the ID of a critical label moved on to
            another object, which hides persistent misses.
        """
        critical = aggregation.results[CriticalObjects.NAME]
        num_samples = len(_records(aggregation))
        intervals = [
            later - earlier
            for drive in critical["drives"]
            if drive.period is not None
            for earlier, later in zip(drive.stamps, drive.stamps[1:])
        ]
        return {
            "_value_": _hours(critical["drives"]),
            "num_samples": num_samples,
            "coverage": num_samples / len(aggregation.entries) if aggregation.entries else None,
            "max_interval": max(intervals, default=None),
            "num_id_jumps": critical["num_id_jumps"],
        }


class CriticalRecall(_SafetyMetric):
    """Share of the critical objects that are perceived, over all samples.

    An object is perceived whatever class it is predicted as, since the ego
    vehicle avoids an obstacle of any class. Being perceived does not mean that
    its state is accurate: an error of its position, extent, heading or velocity
    may make it look harmless. The share perceived *as critical* only counts
    objects whose prediction lies in the safety zone, too.
    """

    NAME = "critical_recall"
    LABEL = "Critical recall"
    HIGHER_IS_BETTER = True
    DESCRIPTION = "Share of the safety-critical objects over all samples that a prediction of any class lies on."
    SUMMARY = True

    def values(self) -> ValueTree:
        """Describe the shares perceived as critical and as their class, and the numbers of critical and missed objects."""
        return {
            "as_critical": Value(
                "Perceived as critical",
                None,
                True,
                "Share of the critical objects whose prediction is critical, too, i.e. whose errors do not hide the hazard.",
                True,
            ),
            "same_class": Value(
                "Perceived as their class",
                None,
                True,
                "Share of the critical objects that are perceived as one of their classes.",
            ),
            "num_critical": {"_value_": Value("Critical objects", None, None, "Number of critical objects over all samples.")},
            "num_missed": {"_value_": Value("Missed critical objects", None, False, "Number of critical objects not perceived.")},
            "share_critical": Value("Critical share", None, None, "Share of the labels that are critical."),
        }

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Count the critical objects that are perceived.

        Returns:
            ``{"_value_": recall, "classes": {class: recall}, "as_critical",
            "same_class", "num_critical", "num_missed", "share_critical"}``, the
            numbers as ``{"_value_": total, class: number}``; a share is
            ``None`` without any object.
        """
        records = _records(aggregation)
        labels = [label for record in records for label in record["labels"]]
        num_labels = sum(record["num_labels"] for record in records)
        critical = _count_by_class(labels, aggregation)
        missed = _count_by_class([label for label in labels if not label["perceived"]], aggregation)
        return {
            "_value_": _share(label["perceived"] for label in labels),
            "classes": {name: 1.0 - missed.get(name, 0) / count for name, count in critical.items()},
            "as_critical": _share(label["as_critical"] for label in labels),
            "same_class": _share(label["same_class"] for label in labels),
            "num_critical": {"_value_": len(labels), **critical},
            "num_missed": {
                "_value_": sum(not label["perceived"] for label in labels),
                **{name: missed.get(name, 0) for name in critical},
            },
            "share_critical": len(labels) / num_labels if num_labels else None,
        }


class CriticalGhosts(_SafetyMetric):
    """Critical ghosts per frame, i.e. predictions in the safety zone that lie on no labeled object.

    A ghost in the safety zone may make the ego vehicle brake harder than the
    assumed deceleration for no reason, e.g. in front of a following vehicle.
    """

    NAME = "critical_ghosts"
    LABEL = "Critical ghosts per frame"
    HIGHER_IS_BETTER = False
    DESCRIPTION = "Predictions in the safety zone that lie on no labeled object, per evaluated sample."
    SUMMARY = True

    def values(self) -> ValueTree:
        """Describe the numbers of critical and of all ghosts."""
        return {
            "num_critical": Value("Critical ghosts", None, False, "Number of ghosts in the safety zone over all samples."),
            "num_ghosts": Value("Ghosts", None, False, "Number of ghosts over all samples, critical or not."),
        }

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Count the critical ghosts.

        Returns:
            ``{"_value_": ghosts per frame, "classes": {class: ghosts per
            frame}, "num_critical", "num_ghosts"}``, the ghosts per frame
            ``None`` without samples.
        """
        records = _records(aggregation)
        critical = [ghost for record in records for ghost in record["ghosts"]]
        return {
            "_value_": len(critical) / len(records) if records else None,
            "classes": {name: count / len(records) for name, count in _count_by_class(critical, aggregation).items()},
            "num_critical": len(critical),
            "num_ghosts": sum(record["num_ghosts"] for record in records),
        }


class _PersistentErrors(_SafetyMetric):
    """Rate of critical perception errors that last for longer than the system using the detections tolerates.

    A tracker bridges a short miss and does not confirm a short-lived ghost, so
    an error only counts once it lasts longer than ``temporal_tolerance``, the
    requirement being ``G not H[0,tolerance] error`` (see
    :mod:`~autonomy_evaluation.evaluations.temporal_logic`). As the safety zone
    adds the tolerance to the reaction time of the ego vehicle, a larger one
    makes more objects critical.
    """

    UNIT = "1/h"
    HIGHER_IS_BETTER = False
    SUMMARY = True

    def _rate(self, events: List[Dict[str, Any]], longest: float, aggregation: Aggregation) -> Dict[str, Any]:
        """Report the rate of the persistent errors.

        Args:
            events: The persistent errors.
            longest: Duration of the longest error in seconds, persistent or not.
            aggregation: Aggregated samples.

        Returns:
            ``{"_value_": rate, "upper_bound", "num_events", "longest",
            "events"}``: the errors per hour and the upper confidence bound on
            them, ``None`` without any time evaluated, their number as
            ``{"_value_": total, class: number}``, the duration of the longest
            error, and the longest persistent errors.
        """
        hours = _hours(aggregation.results[CriticalObjects.NAME]["drives"])
        most_expected = StatisticsUtils.max_expected_events(len(events), aggregation.config["statistical_confidence"])
        return {
            "_value_": len(events) / hours if hours else None,
            "upper_bound": most_expected / hours if hours else None,
            "num_events": {"_value_": len(events), **_count_by_class(events, aggregation)},
            "longest": longest,
            "events": sorted(events, key=lambda event: -event["duration"])[:_MAX_EVENTS],
        }


class PersistentMisses(_PersistentErrors):
    """Critical objects missed for longer than tolerated, per hour.

    An object is missed while it is critical and not perceived. As long as no
    object is missed for longer than the tolerance, the ego vehicle perceives
    every object that enters its safety zone early enough to stop before a
    collision, within the assumed limits.

    The samples of an object depend on each other, so the share of the objects
    perceived in time is counted per object, not per sample, with a lower
    confidence bound that takes the objects as independent.
    """

    NAME = "persistent_misses"
    LABEL = "Persistent misses"
    DESCRIPTION = "Critical objects missed for longer than tolerated, per hour."

    def values(self) -> ValueTree:
        """Describe the upper bound of the rate, the longest miss and the share of the objects perceived in time."""
        return {
            "upper_bound": Value(
                "Persistent misses, upper bound",
                "1/h",
                False,
                "Upper confidence bound on the rate of persistent misses, the lowest one the evaluated time can support.",
                True,
            ),
            "num_events": {"_value_": Value("Number of persistent misses", None, False, "Number of persistent misses.")},
            "longest": Value("Longest miss", "s", False, "Longest time a critical object is missed without interruption."),
            "objects": {
                "_value_": Value(
                    "Objects perceived in time", None, True, "Share of the critical objects that are never missed persistently."
                ),
                "lower_bound": Value(
                    "Objects perceived in time, lower bound", None, True, "Lower confidence bound on the share perceived in time."
                ),
            },
        }

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Find the critical objects that are missed for longer than tolerated.

        Returns:
            The result of :meth:`_rate`, and ``objects`` as ``{"_value_":
            share, "lower_bound", "num_objects"}`` of the critical objects that
            are never missed persistently, ``None`` without any critical object.
        """
        events, longest, is_affected = _persistent_misses(aggregation)
        num_objects = len(is_affected)
        num_in_time = num_objects - sum(is_affected)
        confidence = aggregation.config["statistical_confidence"]
        return {
            **self._rate(events, longest, aggregation),
            "objects": {
                "_value_": num_in_time / num_objects if num_objects else None,
                "lower_bound": StatisticsUtils.min_share(num_in_time, num_objects, confidence) if num_objects else None,
                "num_objects": num_objects,
            },
        }


class PersistentGhosts(_PersistentErrors):
    """Critical ghosts lasting for longer than tolerated, per hour.

    Ghosts of consecutive samples are the same one if the later one lies closer
    than the matching threshold to where the velocity of the earlier one takes
    it over ground, as the IDs of a detector do not follow its predictions.
    """

    NAME = "persistent_ghosts"
    LABEL = "Persistent ghosts"
    DESCRIPTION = "Critical ghosts lasting for longer than tolerated, per hour."

    def values(self) -> ValueTree:
        """Describe the upper bound of the rate and the longest ghost."""
        return {
            "upper_bound": Value(
                "Persistent ghosts, upper bound",
                "1/h",
                False,
                "Upper confidence bound on the rate of persistent ghosts, the lowest one the evaluated time can support.",
                True,
            ),
            "num_events": {"_value_": Value("Number of persistent ghosts", None, False, "Number of persistent ghosts.")},
            "longest": Value("Longest ghost", "s", False, "Longest time a critical ghost lasts without interruption."),
        }

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Find the critical ghosts that last for longer than tolerated, see :meth:`_rate`."""
        events, longest = _persistent_ghosts(aggregation)
        return self._rate(events, longest, aggregation)


class DistanceError(_SafetyMetric):
    """Error of the distance between the ego vehicle and the critical objects it perceives.

    The distance is that between both footprints, i.e. to the closest point of
    the object as its prediction describes it, following the support distance
    error of Deng et al. (2021). A positive error is the dangerous one: the object
    is closer than it is perceived. The recall does not show such an error, as
    the object is still matched.
    """

    NAME = "distance_error"
    LABEL = "Distance error (95 %)"
    UNIT = "m"
    HIGHER_IS_BETTER = False
    DESCRIPTION = "Error that 95 % of the perceived critical objects do not exceed, positive if perceived too far away."
    SUMMARY = True

    def values(self) -> ValueTree:
        """Describe the mean and the largest error."""
        return {
            "mean": Value("Mean distance error", "m", None, "Mean error, positive if objects are perceived too far away."),
            "max": Value("Max. distance error", "m", False, "Largest distance an object is perceived too far away."),
        }

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Report the distribution of the distance errors.

        Returns:
            ``{"_value_": 95 % quantile, "mean", "max"}`` in meters, ``None``
            without any perceived critical object.
        """
        errors = [label["distance_error"] for record in _records(aggregation) for label in record["labels"] if label["perceived"]]
        if not errors:
            return {"_value_": None, "mean": None, "max": None}
        return {
            "_value_": float(np.quantile(errors, _DISTANCE_ERROR_QUANTILE)),
            "mean": float(np.mean(errors)),
            "max": float(np.max(errors)),
        }


class SafetySweep(_SafetyMetric):
    """Safety of the detection at every confidence threshold, to choose the one the detector is operated at.

    A missed critical object and a ghost are no equal errors, so no single score
    trades them against each other. Following Neyman and Pearson (1933), the one
    is limited and the other one minimized. An object perceived at a threshold is
    perceived at every lower one, too, and ghosts only become fewer with the
    threshold, so the recommended threshold is the highest one that costs at most
    ``max_recall_loss`` of the critical recall and at which no further object is
    missed persistently. A threshold chosen on the samples it is evaluated on is
    optimistic, so the safety should be reported on other samples than those the
    threshold was chosen on.

    Configuration:
        ``thresholds``: confidence thresholds the detection is evaluated at, on
        top of the configured ones.
        ``max_recall_loss``: critical recall that may be lost compared with the
        configured confidence thresholds.
    """

    NAME = "confidence_sweep"
    LABEL = "Recommended threshold"
    DESCRIPTION = "Highest confidence threshold that hardly costs any critical recall and no persistent miss."

    def default_config(self) -> Dict[str, Any]:
        """Evaluate the detection in steps of 0.1, and allow to lose 0.01 of the critical recall."""
        return {"thresholds": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "max_recall_loss": 0.01}

    def compute_sample(self, sample: Sample) -> Optional[List[List[bool]]]:
        """Decide which critical objects of a sample are perceived at each confidence threshold.

        Returns:
            Per threshold, whether each critical object is perceived, in the
            order of the internal ``critical_objects`` metric; ``None`` without
            velocity of the ego vehicle.
        """
        if ego_motion(sample) is None:
            return None
        critical = critical_labels(sample)
        confidence = ConfidenceThresholds.from_config(sample.config)
        at_thresholds = (
            perceptions(sample, sample.config["matching_threshold"], confidence.raised_to(threshold))
            for threshold in self.config["thresholds"]
        )
        return [[perceived[index] is not None for index in critical] for perceived in at_thresholds]

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Evaluate the critical recall, the critical ghosts and the persistent errors at each confidence threshold.

        Returns:
            ``{"_value_": recommended threshold, "at_{threshold}"}``: the
            threshold, ``None`` without any critical object, and
            ``{"_value_": critical recall, "critical_ghosts",
            "persistent_misses", "persistent_ghosts"}`` at each configured one,
            the ghosts per frame and the persistent errors per hour.
        """
        records = _records(aggregation)
        hours = _hours(aggregation.results[CriticalObjects.NAME]["drives"])
        of_samples = [flags for flags in aggregation.records(self.name) if flags is not None]
        recall = _share(label["perceived"] for record in records for label in record["labels"])
        num_affected = sum(_persistent_misses(aggregation)[2])
        recommended = None if recall is None else aggregation.config["confidence_threshold"]
        at_thresholds: Dict[str, Any] = {}
        for at, threshold in enumerate(self.config["thresholds"]):
            critical_recall = _share(perceived for flags in of_samples for perceived in flags[at])
            num_ghosts = sum(ghost["confidence"] >= threshold for record in records for ghost in record["ghosts"])
            misses, _, is_affected = _persistent_misses(
                aggregation, lambda drive, position, index: drive.entries[position]["metrics"][self.name][at][index]
            )
            lasting, _ = _persistent_ghosts(aggregation, threshold)
            at_thresholds[f"at_{threshold}"] = {
                "_value_": critical_recall,
                "critical_ghosts": num_ghosts / len(records) if records else None,
                "persistent_misses": len(misses) / hours if hours else None,
                "persistent_ghosts": len(lasting) / hours if hours else None,
            }
            # the recall may be off the allowed loss by the rounding of the shares
            if (
                recall is not None
                and recall - critical_recall <= self.config["max_recall_loss"] + 1e-9
                and sum(is_affected) <= num_affected
            ):
                recommended = max(recommended, threshold)
        return {"_value_": recommended, **at_thresholds}


# ----------------------------------------------------------------------
# Critical objects and ghosts over time
# ----------------------------------------------------------------------


def _follow_labels(records: List[Dict[str, Any]], stamps: List[float], config: Dict[str, Any]) -> Tuple[List[_Track], int]:
    """Follow the critical labels over the samples of a drive by their IDs.

    ``perception_msgs`` defines the ID of an object to last for its lifetime. A
    dataset that numbers the objects of each sample anew breaks that, which
    shows by an ID moving farther than its road user can, allowing for the
    matching threshold as inaccuracy of the labels. Such an ID starts a new track.

    Args:
        records: Records of the internal ``critical_objects`` metric of the samples.
        stamps: Stamps of the samples in seconds.
        config: Configuration of the evaluation.

    Returns:
        The tracks and how often an ID moved on to another object.
    """
    tracks: List[_Track] = []
    latest: Dict[int, Tuple[_Track, float, Dict[str, Any]]] = {}
    num_jumps = 0
    for position, (record, stamp) in enumerate(zip(records, stamps)):
        for index, label in enumerate(record["labels"]):
            track, previous_stamp, previous = latest.get(label["id"], (None, stamp, label))
            types = road_user_types(label["classes"].split(CLASS_SEPARATOR))
            max_speed = max(config["safety_zone"][name]["max_speed"] for name in types)
            reach = max(max_speed, label["speed"], previous["speed"]) * (stamp - previous_stamp) + config["matching_threshold"]
            if math.dist(label["position"], previous["position"]) > reach:
                track = None
                num_jumps += 1
            if track is None:
                track = _Track(label["id"], label["classes"], [])
                tracks.append(track)
            track.members.append((position, index))
            latest[label["id"]] = (track, stamp, label)
    return tracks, num_jumps


def _follow_ghosts(drive: _Drive, min_confidence: float, matching_threshold: float) -> List[_Track]:
    """Follow the critical ghosts over the samples of a drive by their motion over ground.

    Of two consecutive samples, the closest pairs of ghosts are linked first,
    each ghost once, if the later one lies closer than the matching threshold to
    where its velocity takes the earlier one.

    Args:
        drive: Drive of a known sampling period.
        min_confidence: Confidence a ghost must reach.
        matching_threshold: Distance in meters below which two ghosts are linked.

    Returns:
        The tracks of the ghosts.
    """
    tracks: List[_Track] = []
    previous: List[_Track] = []
    expected = np.empty((0, 2))
    for position, record in enumerate(drive.records):
        current = [(index, ghost) for index, ghost in enumerate(record["ghosts"]) if ghost["confidence"] >= min_confidence]
        places, velocities = (
            np.array([ghost[key] for _, ghost in current], dtype=float).reshape(-1, 2) for key in ("position", "velocity")
        )
        distances = np.hypot(*(expected[:, None] - places[None]).transpose(2, 0, 1))
        linked: Dict[int, int] = {}
        for link, number in sorted(zip(*np.nonzero(distances < matching_threshold)), key=lambda pair: distances[pair]):
            if number not in linked and link not in linked.values():
                linked[number] = link

        followed: List[_Track] = []
        for number, (index, ghost) in enumerate(current):
            if number in linked:
                track = previous[linked[number]]
            else:
                track = _Track(None, ghost["classes"], [])
                tracks.append(track)
            track.members.append((position, index))
            followed.append(track)
        previous = followed
        if position + 1 < len(drive.stamps):
            expected = places + velocities * (drive.stamps[position + 1] - drive.stamps[position])
    return tracks


def _is_perceived(drive: _Drive, position: int, index: int) -> bool:
    """Tell whether an object is perceived at the configured confidence thresholds, see :func:`_persistent_misses`."""
    return drive.records[position]["labels"][index]["perceived"]


def _persistent_misses(
    aggregation: Aggregation, is_perceived: Callable[[_Drive, int, int], bool] = _is_perceived
) -> Tuple[List[Dict[str, Any]], float, List[bool]]:
    """Find the critical objects that are missed for longer than tolerated.

    Args:
        aggregation: Aggregated samples with the result of the internal ``critical_objects`` metric.
        is_perceived: Decides whether an object is perceived, given the drive,
            the position of the sample within it and that of the object among
            the critical ones of the sample; by default, at the configured
            confidence thresholds.

    Returns:
        ``(events, longest, is_affected)``: the persistent misses (see
        :func:`_events`), the duration of the longest miss, persistent or not,
        and per critical object whether it is ever missed persistently.
    """
    events: List[Dict[str, Any]] = []
    longest = 0.0
    is_affected: List[bool] = []
    for drive in aggregation.results[CriticalObjects.NAME]["drives"]:
        for track in drive.tracks:
            missed = [position for position, index in track.members if not is_perceived(drive, position, index)]
            of_track, longest_of_track = _events(drive, track, missed, aggregation.config["temporal_tolerance"])
            events += of_track
            longest = max(longest, longest_of_track)
            is_affected.append(bool(of_track))
    return events, longest, is_affected


def _persistent_ghosts(aggregation: Aggregation, min_confidence: float = 0.0) -> Tuple[List[Dict[str, Any]], float]:
    """Find the critical ghosts that last for longer than tolerated.

    Args:
        aggregation: Aggregated samples with the result of the internal ``critical_objects`` metric.
        min_confidence: Confidence a ghost must reach besides the configured thresholds.

    Returns:
        ``(events, longest)``: the persistent ghosts (see :func:`_events`), and
        the duration of the longest ghost, persistent or not.
    """
    events: List[Dict[str, Any]] = []
    longest = 0.0
    for drive in aggregation.results[CriticalObjects.NAME]["drives"]:
        if drive.period is None:
            continue
        for track in _follow_ghosts(drive, min_confidence, aggregation.config["matching_threshold"]):
            present = [position for position, _ in track.members]
            of_track, longest_of_track = _events(drive, track, present, aggregation.config["temporal_tolerance"])
            events += of_track
            longest = max(longest, longest_of_track)
    return events, longest


def _events(drive: _Drive, track: _Track, positions: List[int], tolerance: float) -> Tuple[List[Dict[str, Any]], float]:
    """Find the errors of a track that last for longer than tolerated.

    Args:
        drive: Drive of a known sampling period the track belongs to.
        track: Critical object or ghost.
        positions: Positions of the samples within the drive at which the error holds.
        tolerance: Seconds an error may last.

    Returns:
        ``(events, longest)``: one ``{"scene_id", "sample_id", "stamp",
        "object_id", "classes", "duration"}`` entry per persistent error, naming
        the sample it starts at, so that it can be looked up, and the duration of
        the longest error, persistent or not.
    """
    found = episodes(positions, drive.stamps, drive.period)
    events = [
        {
            "scene_id": drive.entries[episode.first].get("scene_id"),
            "sample_id": drive.entries[episode.first].get("sample_id"),
            "stamp": drive.stamps[episode.first],
            "object_id": track.object_id,
            "classes": track.classes,
            "duration": episode.duration,
        }
        for episode in persisting(found, tolerance, drive.period)
    ]
    return events, max((episode.duration for episode in found), default=0.0)


# ----------------------------------------------------------------------
# Numbers and shares
# ----------------------------------------------------------------------


def _records(aggregation: Aggregation) -> List[Dict[str, Any]]:
    """Return the critical objects and ghosts of the aggregated samples with velocity of the ego vehicle."""
    return [record for record in aggregation.records(CriticalObjects.NAME) if record is not None]


def _hours(drives: List[_Drive]) -> float:
    """Sum up the time the samples of drives stand for in hours, each one for the sampling period of its drive."""
    return sum(len(drive.records) * drive.period for drive in drives if drive.period is not None) / 3600.0


def _count_by_class(items: List[Dict[str, Any]], aggregation: Aggregation) -> Dict[str, int]:
    """Count objects by their evaluated classes, in the order of the classes; one of several classes counts for each."""
    class_of = aggregation.results[DetectedObjects.NAME]["class_of"]
    counts = Counter(
        name for item in items for name in {class_of.get(member, member) for member in item["classes"].split(CLASS_SEPARATOR)}
    )
    return {name: counts[name] for name in dict.fromkeys([*class_of.values(), _UNKNOWN]) if name in counts}


def _share(flags: Iterable[bool]) -> Optional[float]:
    """Return the share of the flags that are set, ``None`` without any flag."""
    counts = Counter(flags)
    return counts[True] / (counts[True] + counts[False]) if counts else None
