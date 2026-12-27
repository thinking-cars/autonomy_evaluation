# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Metrics of the 3D object detection.

Every metric compares the ``prediction`` object list of a detector with the
``label`` object list of a dataset, optionally with the ``label_meta_info``
published next to the labels, and builds on the matching of
:mod:`~autonomy_evaluation.evaluations.perception.object_detection.matching`:

- ``num_labels``, ``num_predictions``: the numbers of positive labels and of
  predictions, in total and per evaluated class.
- ``ap``: the average precision per matching threshold and evaluated class,
  and their means.
- ``ate``, ``ase``, ``aoe``, ``ave``: the translation, scale, orientation and
  velocity errors of the true positives at the TP metric threshold.
- ``detection_score``: the mAP and the available mean TP errors combined into
  a single score between 0 and 1.
- ``operating_point``: the numbers of true positives, false positives and false
  negatives, the precision, the recall, the F1 score and the false positives per
  frame of the detector operated at a confidence threshold.
- ``confidence_sweep``: the same at every confidence threshold, and the
  threshold of the largest F1 score.

The evaluated classes and the numbers of objects per class are shared by all
metrics through the internal ``objects`` metric.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from autonomy_datasets_msgs.msg import ObjectListMetaInfo
from autonomy_evaluation.evaluations.Metric import Aggregation, EVALUATED, Input, Metric, REFERENCE, Sample, Value, ValueTree
from autonomy_evaluation.evaluations.perception.object_detection.matching import (
    CLASS_SEPARATOR,
    ConfidenceThresholds,
    evaluated_classes,
    KEEP_ALL,
    match_entries,
    prepared_objects,
)
from autonomy_evaluation.utils.ObjectDetectionUtils import ObjectDetectionUtils
from perception_msgs.msg import ObjectList

# TP error metrics, of which AVE is only available for labels with a velocity
TP_METRICS: Tuple[str, ...] = ("ate", "ase", "aoe", "ave")


def detection_inputs() -> Dict[str, Input]:
    """Declare the inputs every metric of the 3D object detection reads.

    Returns:
        The evaluated ``prediction`` object list of the detector, the reference
        ``label`` object list and, optionally, the ``label_meta_info``
        published next to the labels on ``<label topic>/meta_info``, which
        carries the dataset annotations ``perception_msgs/Object`` cannot
        express; only the ``original_class`` of bike racks is read.
    """
    return {
        "prediction": Input(ObjectList, EVALUATED),
        "label": Input(ObjectList, REFERENCE),
        "label_meta_info": Input(ObjectListMetaInfo, REFERENCE, optional=True, next_to=("label", "/meta_info")),
    }


class DetectedObjects(Metric):
    """Internal metric counting the objects of each class, from which all detection metrics derive their classes.

    Its result is no metric, but the data the other metrics share: the
    evaluated classes, derived from the labels of all samples recorded so far,
    so that the results of each scene are reported on the same classes as the
    results of all samples, and the numbers of objects of the aggregated
    samples per evaluated class.
    """

    NAME = "objects"
    INTERNAL = True

    def inputs(self) -> Dict[str, Input]:
        """Read the predictions and the labels."""
        return detection_inputs()

    def compute_sample(self, sample: Sample) -> Dict[str, Any]:
        """Count the matched objects of a sample by their classes.

        Returns:
            ``{"num_predictions", "num_labels", "num_dont_care",
            "label_classes", "velocity_label_classes", "prediction_classes"}``:
            the numbers of matched predictions, positive labels and don't-care
            labels; the numbers of positive labels, of positive labels with
            velocity and of predictions by their classes joined with ``|``.
        """
        predictions, labels = prepared_objects(sample)
        positives = [record for record in labels if record["positive"]]
        return {
            "num_predictions": len(predictions),
            "num_labels": len(positives),
            "num_dont_care": len(labels) - len(positives),
            "label_classes": Counter(CLASS_SEPARATOR.join(record["classes"]) for record in positives),
            "velocity_label_classes": Counter(
                CLASS_SEPARATOR.join(record["classes"]) for record in positives if record["velocity_set"]
            ),
            "prediction_classes": Counter(CLASS_SEPARATOR.join(record["classes"]) for record in predictions),
        }

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Derive the evaluated classes and count the objects of the aggregated samples per evaluated class.

        Returns:
            ``{"evaluated_classes", "class_of", "label_counts",
            "prediction_counts", "num_labels", "num_velocity_labels",
            "num_predictions", "counted_classes", "label_classes"}``: the
            members of each evaluated class, the evaluated class of each class,
            the numbers of labels and predictions by their joined classes, the
            numbers of labels (of evaluated classes with labels only), labels
            with velocity and predictions per evaluated class, the evaluated
            classes with labels or predictions, and the labels of each counted
            class by their possible classes.
        """
        records = aggregation.records(self.name)
        recorded_label_classes = (
            key for record in aggregation.records(self.name, aggregation.recorded_entries) for key in record["label_classes"]
        )
        classes = evaluated_classes({*recorded_label_classes, *(key for record in records for key in record["label_classes"])})
        class_of = {member: name for name, members in classes.items() for member in members}

        label_counts = sum((Counter(record["label_classes"]) for record in records), Counter())
        velocity_label_counts = sum((Counter(record["velocity_label_classes"]) for record in records), Counter())
        prediction_counts = sum((Counter(record["prediction_classes"]) for record in records), Counter())
        num_labels = _counts_by_evaluated_class(label_counts, class_of)
        num_predictions = _counts_by_evaluated_class(prediction_counts, class_of)
        # Objects are counted for the evaluated classes with labels or predictions, metrics are computed for those with
        # labels, both in the order of their classes.
        counted_classes = [name for name in classes if num_labels.get(name) or num_predictions.get(name)]
        # The labels of each evaluated class by their possible classes, which all belong to it, e.g. NVIDIA's persons
        # as "pedestrian|vru" and its strollers as "vru" within "pedestrian|vru".
        label_classes: Dict[str, Dict[str, int]] = {name: {} for name in counted_classes}
        for key, count in label_counts.items():
            label_classes[class_of[key.split(CLASS_SEPARATOR)[0]]][key] = count
        return {
            "evaluated_classes": classes,
            "class_of": class_of,
            "label_counts": label_counts,
            "prediction_counts": prediction_counts,
            "num_labels": {name: num_labels[name] for name in classes if num_labels.get(name)},
            "num_velocity_labels": _counts_by_evaluated_class(velocity_label_counts, class_of),
            "num_predictions": num_predictions,
            "counted_classes": counted_classes,
            "label_classes": label_classes,
        }


class _DetectionMetric(Metric):
    """Metric of the 3D object detection, which reads the detection inputs and builds on the counted objects."""

    def inputs(self) -> Dict[str, Input]:
        """Read the predictions and the labels."""
        return detection_inputs()

    def requires(self) -> Tuple[str, ...]:
        """Build on the evaluated classes and the numbers of objects per class."""
        return (DetectedObjects.NAME,)


class NumLabels(_DetectionMetric):
    """Number of positive labels, in total and per evaluated class with labels or predictions."""

    NAME = "num_labels"
    LABEL = "Labels"
    DESCRIPTION = "Number of positive labels, i.e. without don't-care labels."

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Report the number of positive labels.

        Returns:
            ``{"_value_": total, class: {"_value_": number, classes: number}}``
            for every evaluated class with labels or predictions, the labels of
            each class also by their possible classes joined with ``|``.
        """
        objects = aggregation.results[DetectedObjects.NAME]
        return {
            "_value_": sum(objects["label_counts"].values()),
            **{
                name: {"_value_": objects["num_labels"].get(name, 0), **objects["label_classes"][name]}
                for name in objects["counted_classes"]
            },
        }


class NumPredictions(_DetectionMetric):
    """Number of predictions of an evaluated class, in total and per evaluated class with labels or predictions."""

    NAME = "num_predictions"
    LABEL = "Predictions"
    DESCRIPTION = "Number of predictions of an evaluated class."

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Report the number of predictions.

        Returns:
            ``{"_value_": total, class: number}`` for every evaluated class with
            labels or predictions; a prediction of classes of several evaluated
            classes counts for each of them, but once in total.
        """
        objects = aggregation.results[DetectedObjects.NAME]
        return {
            "_value_": sum(objects["prediction_counts"].values()),
            **{name: objects["num_predictions"].get(name, 0) for name in objects["counted_classes"]},
        }


class AveragePrecision(_DetectionMetric):
    """Average precision per matching threshold and evaluated class, and its means.

    Configuration:
        ``matching_thresholds``: BEV center distances in meters below which a
        prediction matches a label, each evaluated on its own.
        ``min_precision``: precision offset subtracted before integrating the
        precision-recall curve; P-R points at or below it are excluded.
    """

    NAME = "ap"
    LABEL = "mAP"
    HIGHER_IS_BETTER = True
    DESCRIPTION = "Mean average precision over all match distance thresholds and all evaluated classes with labels."
    SUMMARY = True

    def default_config(self) -> Dict[str, Any]:
        """Match at 0.5, 1, 2 and 4 m, and integrate precisions above 0.1."""
        return {"matching_thresholds": [0.5, 1.0, 2.0, 4.0], "min_precision": 0.1}

    def values(self) -> ValueTree:
        """Describe the mAP of each configured matching threshold."""
        return {
            f"dist_{threshold}": {
                "_value_": Value(
                    f"mAP @ {threshold:g} m",
                    higher_is_better=True,
                    description=f"Mean average precision over the evaluated classes with labels at a maximum match "
                    f"distance of {threshold:g} m.",
                )
            }
            for threshold in self.config["matching_thresholds"]
        }

    def compute_sample(self, sample: Sample) -> Dict[float, List[Dict[str, Any]]]:
        """Match the predictions of a sample to its labels at every threshold.

        Returns:
            ``threshold → [entry]`` with one entry per prediction that is a
            true or false positive (see ``matching.match_entries``).
        """
        return {threshold: match_entries(sample, threshold) for threshold in self.config["matching_thresholds"]}

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Compute the AP per threshold and class, and the mAP per threshold, per class and overall.

        AP is computed for every evaluated class with labels; a class without
        labels has no AP and does not enter the mAP, as its predictions can only
        be false positives.

        Returns:
            ``{"_value_": mAP, "classes": {class: mAP}, "dist_{threshold}":
            {"_value_": mAP, "classes": {class: AP}}}`` with the mAP over all
            thresholds and classes, the mAP of each class over all thresholds,
            and the mAP and APs of each threshold; the mAPs over classes are
            ``None`` without any labels.
        """
        objects = aggregation.results[DetectedObjects.NAME]
        num_labels = objects["num_labels"]
        thresholds: Dict[str, Dict[str, Any]] = {}
        for threshold in self.config["matching_thresholds"]:
            by_class = _entries_by_evaluated_class(aggregation, self.name, threshold, objects["class_of"])
            aps = {
                name: self._average_precision(by_class.get(name, []), count, aggregation) for name, count in num_labels.items()
            }
            thresholds[f"dist_{threshold}"] = {"_value_": float(np.mean(list(aps.values()))) if aps else None, "classes": aps}
        class_maps = {name: float(np.mean([metrics["classes"][name] for metrics in thresholds.values()])) for name in num_labels}
        return {"_value_": float(np.mean(list(class_maps.values()))) if class_maps else None, "classes": class_maps, **thresholds}

    def _average_precision(self, entries: List[Dict[str, Any]], num_labels: int, aggregation: Aggregation) -> float:
        """Compute the AP of one class at one threshold.

        Sorts the entries globally by confidence descending and accumulates
        precision and recall over the full dataset, which are integrated with
        101-point recall interpolation, gating by ``min_recall`` and
        ``min_precision`` (a perfect detector scores AP = 1.0).

        Args:
            entries: True and false positives of the class.
            num_labels: Number of positive labels of the class.
            aggregation: Aggregated samples, whose configuration holds ``min_recall``.

        Returns:
            The average precision, 0.0 without predictions.
        """
        if not entries:
            return 0.0
        is_tp = np.array([entry["is_tp"] for entry in sorted(entries, key=lambda entry: -entry["confidence_score"])])
        cum_tp = np.cumsum(is_tp)
        cum_fp = np.cumsum(~is_tp)
        precision = cum_tp / (cum_tp + cum_fp)
        recall = cum_tp / num_labels
        return ObjectDetectionUtils.compute_ap_101_point(
            recall, precision, aggregation.config["min_recall"], self.config["min_precision"]
        )


class _TPError(_DetectionMetric):
    """Error of the true positives at the TP metric threshold, per evaluated class and as mean over the classes.

    Cumulative-mean errors (by descending confidence) are interpolated to 101
    recall points and averaged over ``[min_recall, max_recall]``. A class whose
    recall stays below ``min_recall`` falls back to the worst-case error
    ``1.0``. The mean is the macro mean over the classes, skipping ``None``
    values.
    """

    HIGHER_IS_BETTER = False
    SUMMARY = True

    def compute_sample(self, sample: Sample) -> List[Dict[str, Any]]:
        """Match the predictions of a sample to its labels at the TP metric threshold.

        Returns:
            One entry per true or false positive, the true positives with their
            TP errors (see ``matching.match_entries``).
        """
        return match_entries(sample, sample.config["tp_metric_threshold"])

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Compute the error per evaluated class with labels and its mean.

        Returns:
            ``{"_value_": mean, class: error}``; the mean is ``None`` without
            any available error.
        """
        objects = aggregation.results[DetectedObjects.NAME]
        entries = _entries_by_evaluated_class(
            aggregation, self.name, aggregation.config["tp_metric_threshold"], objects["class_of"]
        )
        errors = {
            name: self._class_error(entries.get(name, []), count, objects["num_velocity_labels"].get(name, 0), aggregation)
            for name, count in objects["num_labels"].items()
        }
        available = [error for error in errors.values() if error is not None]
        return {"_value_": float(np.mean(available)) if available else None, **errors}

    def _class_error(
        self, entries: List[Dict[str, Any]], num_labels: int, num_velocity_labels: int, aggregation: Aggregation
    ) -> Optional[float]:
        """Average the error of the true positives of one evaluated class over its recall.

        Args:
            entries: True and false positives of the class at the TP metric threshold.
            num_labels: Number of positive labels of the class.
            num_velocity_labels: Number of positive labels of the class with velocity.
            aggregation: Aggregated samples, whose configuration holds ``min_recall``.

        Returns:
            The error of the class, ``1.0`` if its recall stays below ``min_recall``.
        """
        recall: List[float] = []
        curve: List[float] = []
        error_sum, error_count, cum_tp = 0.0, 0, 0
        for entry in sorted(entries, key=lambda entry: -entry["confidence_score"]):
            if entry["is_tp"]:
                cum_tp += 1
                if entry[self.NAME] is not None:
                    error_sum += entry[self.NAME]
                    error_count += 1
            recall.append(cum_tp / num_labels)
            curve.append(error_sum / error_count if error_count else 0.0)

        min_recall = aggregation.config["min_recall"]
        if not recall or ObjectDetectionUtils.compute_tp_101_point(np.array(recall), curve, min_recall) is None:
            return 1.0
        return ObjectDetectionUtils.compute_tp_101_point(np.array(recall), curve, min_recall)


class TranslationError(_TPError):
    """Average translation error (ATE): BEV Euclidean distance in meters between a true positive and its label."""

    NAME = "ate"
    LABEL = "mATE"
    UNIT = "m"
    DESCRIPTION = (
        "Average translation error: BEV Euclidean distance between a true positive and its label, mean over the classes."
    )


class ScaleError(_TPError):
    """Average scale error (ASE): ``1 - IoU`` between a true positive and its label after aligning centers and orientation."""

    NAME = "ase"
    LABEL = "mASE"
    DESCRIPTION = "Average scale error: 1 - IoU after aligning centers and orientation, mean over the classes."


class OrientationError(_TPError):
    """Average orientation error (AOE): smallest yaw angle difference in radians between a true positive and its label."""

    NAME = "aoe"
    LABEL = "mAOE"
    UNIT = "rad"
    DESCRIPTION = "Average orientation error: smallest yaw angle difference to the label, mean over the classes."


class VelocityError(_TPError):
    """Average velocity error (AVE): absolute velocity error in m/s between a true positive and its label.

    Only computed against labels whose velocity is set, i.e. not marked as
    invalid in their state covariance: a class without any label with velocity
    has no velocity error (``None``), and a class of whose true positives none
    has a label with velocity has the worst-case error ``1.0``.
    """

    NAME = "ave"
    LABEL = "mAVE"
    UNIT = "m/s"
    DESCRIPTION = "Average velocity error against the labels with velocity, mean over the classes; null if no label has one."

    def _class_error(
        self, entries: List[Dict[str, Any]], num_labels: int, num_velocity_labels: int, aggregation: Aggregation
    ) -> Optional[float]:
        """Average the velocity error of one class, unavailable without labels with velocity."""
        if not num_velocity_labels:
            return None
        if not any(entry["is_tp"] and entry["ave"] is not None for entry in entries):
            return 1.0  # no true positive against a label with velocity
        return super()._class_error(entries, num_labels, num_velocity_labels, aggregation)


class DetectionScore(_DetectionMetric):
    """Detection score summarizing the 3D object detection in a single value between 0 and 1.

    The mAP rates how well objects are found, i.e. how many labels are
    detected at how few false positives. The mean TP errors rate how
    accurately the found objects are estimated: their position (ATE, meters),
    size (ASE, 1 - IoU of the aligned boxes), heading (AOE, radians) and
    velocity (AVE, m/s). Each mean TP error is turned into a score of
    ``max(1 - m{metric}, 0)``, i.e. 1 without error and 0 at an error of 1 or
    more, and the score is the weighted mean of the mAP and these TP scores::

        detection_score = (map_weight·mAP + Σ max(1 - m{metric}, 0)) / (map_weight + number of TP metrics)

    i.e. weighting mAP with ``map_weight`` and each TP metric with 1: AVE is left
    out when no label has a velocity.

    Configuration:
        ``map_weight``: weight of the mAP relative to a weight of 1 per
        available TP metric.
    """

    NAME = "detection_score"
    LABEL = "Detection score"
    HIGHER_IS_BETTER = True
    DESCRIPTION = (
        "Single value between 0 and 1 rating both how well objects are found (mAP) and how accurately their "
        "position, size, heading and velocity are estimated (mean TP errors): "
        "(5·mAP + Σ max(1 - mTP, 0)) / (5 + number of available TP errors)."
    )
    SUMMARY = True

    def default_config(self) -> Dict[str, Any]:
        """Weight the mAP 5, i.e. more than all TP metrics together."""
        return {"map_weight": 5.0}

    def requires(self) -> Tuple[str, ...]:
        """Build on the mAP and the mean TP errors."""
        return ("ap", *TP_METRICS)

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Combine the mAP and the mean TP errors.

        Returns:
            ``{"_value_": detection score}``, ``None`` without any labels.
        """
        mean_errors = {metric: aggregation.results[metric]["_value_"] for metric in TP_METRICS}
        return {"_value_": self.score(aggregation.results["ap"]["_value_"], mean_errors)}

    def score(self, map_value: Optional[float], mean_errors: Dict[str, Optional[float]]) -> Optional[float]:
        """Combine the mAP and the available mean TP errors into the detection score.

        Args:
            map_value: mAP over all thresholds and evaluated classes, ``None``
                without any labels.
            mean_errors: TP metric to its mean error over the evaluated classes,
                ``None`` if unavailable.

        Returns:
            The detection score, ``None`` without any labels.
        """
        if map_value is None:
            return None
        available = [error for error in mean_errors.values() if error is not None]
        tp_scores = sum(max(1.0 - error, 0.0) for error in available)
        return (self.config["map_weight"] * map_value + tp_scores) / (self.config["map_weight"] + len(available))


class OperatingPoint(_DetectionMetric):
    """Outcome of the detector operated at a confidence threshold, as the system using it receives its predictions.

    The average precision integrates over all confidence thresholds and weights
    each false positive by the recall reached at its confidence, so it hardly
    changes with false positives of low confidence. A system using the
    detector, however, receives every prediction above its threshold alike. At
    the configured confidence thresholds, the matching at the TP metric
    threshold counts the true positives (TP), the false positives (FP) and the
    false negatives (FN), i.e. the labels no prediction matches, and from them::

        precision = TP / (TP + FP)    recall = TP / (TP + FN)    F1 = 2 TP / (2 TP + FP + FN)

    and the false positives per frame, i.e. per evaluated sample. The values
    over all classes are computed from the total numbers, in which each object
    counts once, not as mean over the classes. Unlike for the AP, the
    predictions of a class without labels count: they are false positives.

    Configuration:
        ``confidence_threshold``: confidence below which predictions are left
        out; by default, all published predictions count.
        ``class_confidence_thresholds``: confidence below which the predictions
        of each class are left out besides.
    """

    NAME = "operating_point"
    LABEL = "F1"
    HIGHER_IS_BETTER = True
    DESCRIPTION = "F1 score over the objects of all classes at the configured confidence thresholds."
    SUMMARY = True

    def default_config(self) -> Dict[str, Any]:
        """Evaluate all published predictions."""
        return ConfidenceThresholds.default_config()

    def values(self) -> ValueTree:
        """Describe the precision, the recall, the false positives per frame and the numbers they are computed from."""
        return {
            "precision": {"_value_": Value("Precision", None, True, "Share of the predictions that match a label.", True)},
            "recall": {"_value_": Value("Recall", None, True, "Share of the labels that a prediction matches.", True)},
            "fp_per_frame": {"_value_": Value("FP per frame", None, False, "False positives per evaluated sample.", True)},
            "tp": {"_value_": Value("TP", None, None, "Number of true positives, i.e. predictions matching a label.")},
            "fp": {"_value_": Value("FP", None, False, "Number of false positives, i.e. predictions matching no label.")},
            "fn": {"_value_": Value("FN", None, False, "Number of false negatives, i.e. labels no prediction matches.")},
        }

    def compute_sample(self, sample: Sample) -> List[Dict[str, Any]]:
        """Match the predictions of a sample above the confidence thresholds to its labels at the TP metric threshold.

        Returns:
            One entry per true or false positive (see ``matching.match_entries``).
        """
        return match_entries(sample, sample.config["tp_metric_threshold"], ConfidenceThresholds.from_config(self.config))

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Count the true positives, false positives and false negatives in total and per class.

        Returns:
            ``{"_value_": F1, "precision", "recall", "f1", "fp_per_frame",
            "tp", "fp", "fn"}``, each besides the first as ``{"_value_":
            total, class: value}`` for every evaluated class with labels or
            predictions. The precision is ``None`` without predictions, the
            recall without labels, the F1 score without both, and the false
            positives per frame without samples.
        """
        objects = aggregation.results[DetectedObjects.NAME]
        num_frames = len(aggregation.entries)
        confidence = ConfidenceThresholds.from_config(self.config)
        by_class = _entries_by_evaluated_class(
            aggregation, self.name, aggregation.config["tp_metric_threshold"], objects["class_of"], confidence
        )
        total = _outcome(
            (entry["is_tp"] for record in aggregation.records(self.name) for entry in record),
            sum(objects["label_counts"].values()),
            num_frames,
        )
        of_classes = {
            name: _outcome((entry["is_tp"] for entry in by_class.get(name, [])), objects["num_labels"].get(name, 0), num_frames)
            for name in objects["counted_classes"]
        }
        return {
            "_value_": total["f1"],
            **{key: {"_value_": value, **{name: of_classes[name][key] for name in of_classes}} for key, value in total.items()},
        }


class ConfidenceSweep(_DetectionMetric):
    """Outcome of the detector at every confidence threshold, to choose the one it is operated at.

    The predictions are matched in descending order of their confidence, so
    leaving out those below a threshold changes no other match. The matching of
    all predictions therefore holds the outcome at every threshold, exactly as if
    the detector had been run with it, and one run of a detector with a low
    threshold replaces one run per threshold.

    The largest F1 score weights a false positive like a false negative. It is
    searched over all confidences of the predictions, in total for a single
    threshold and per class for a threshold of its own. Which trade-off is
    acceptable depends on the application; for the safety of the ego vehicle,
    see the confidence sweep of the safety evaluation. A threshold chosen on the
    samples it is evaluated on is optimistic, so the performance should be
    reported on other samples than those the threshold was chosen on.

    Configuration:
        ``thresholds``: confidence thresholds the outcome over all classes is
        reported at besides.
    """

    NAME = "confidence_sweep"
    LABEL = "Max. F1"
    HIGHER_IS_BETTER = True
    DESCRIPTION = "Largest F1 score over all classes that any single confidence threshold reaches."

    def default_config(self) -> Dict[str, Any]:
        """Report the outcome in steps of 0.1."""
        return {"thresholds": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}

    def values(self) -> ValueTree:
        """Describe the confidence threshold of the largest F1 score."""
        return {
            "confidence_threshold": {
                "_value_": Value("Best threshold", None, None, "Confidence threshold that reaches the largest F1 score.")
            }
        }

    def compute_sample(self, sample: Sample) -> List[Dict[str, Any]]:
        """Match all predictions of a sample to its labels at the TP metric threshold.

        Returns:
            One entry per true or false positive (see ``matching.match_entries``).
        """
        return match_entries(sample, sample.config["tp_metric_threshold"])

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Find the confidence thresholds of the largest F1 scores and report the outcome at the configured ones.

        Returns:
            ``{"_value_": largest F1, "confidence_threshold", "f1",
            "precision", "recall", "fp_per_frame", "at_{threshold}"}``: the
            threshold of the largest F1 score and the outcome there, each as
            ``{"_value_": value, class: value}``, ``None`` where no prediction
            matches; and ``{"_value_": F1, "precision", "recall",
            "fp_per_frame"}`` over all classes at each configured threshold.
        """
        objects = aggregation.results[DetectedObjects.NAME]
        num_frames = len(aggregation.entries)
        entries = [entry for record in aggregation.records(self.name) for entry in record]
        num_labels = sum(objects["label_counts"].values())
        by_class = _entries_by_evaluated_class(
            aggregation, self.name, aggregation.config["tp_metric_threshold"], objects["class_of"]
        )
        best = _best_outcome(entries, num_labels, num_frames)
        best_of_classes = {
            name: _best_outcome(by_class.get(name, []), objects["num_labels"].get(name, 0), num_frames)
            for name in objects["counted_classes"]
        }
        keys = ("confidence_threshold", "f1", "precision", "recall", "fp_per_frame")
        result: Dict[str, Any] = {
            "_value_": best["f1"],
            **{key: {"_value_": best[key], **{name: best_of_classes[name][key] for name in best_of_classes}} for key in keys},
        }
        for threshold in self.config["thresholds"]:
            kept = (entry["is_tp"] for entry in entries if entry["confidence_score"] >= threshold)
            outcome = _outcome(kept, num_labels, num_frames)
            result[f"at_{threshold}"] = {
                "_value_": outcome["f1"],
                **{key: outcome[key] for key in ("precision", "recall", "fp_per_frame")},
            }
        return result


def _outcome(is_tp: Iterable[bool], num_labels: int, num_frames: int) -> Dict[str, Optional[float]]:
    """Compute the outcome of a detection from its true and false positives.

    Args:
        is_tp: Whether each prediction is a true positive, else it is a false one.
        num_labels: Number of positive labels.
        num_frames: Number of samples.

    Returns:
        ``{"precision", "recall", "f1", "fp_per_frame", "tp", "fp", "fn"}``,
        ``None`` for a ratio without any object to compute it from.
    """
    outcomes = Counter(is_tp)
    tp, fp = outcomes[True], outcomes[False]
    fn = num_labels - tp
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / num_labels if num_labels else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if num_labels + fp else None,
        "fp_per_frame": fp / num_frames if num_frames else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _best_outcome(entries: List[Dict[str, Any]], num_labels: int, num_frames: int) -> Dict[str, Optional[float]]:
    """Find the confidence threshold of the largest F1 score and compute the outcome there.

    Args:
        entries: True and false positives of all predictions.
        num_labels: Number of positive labels.
        num_frames: Number of samples.

    Returns:
        The outcome as :func:`_outcome` returns it, with the
        ``confidence_threshold`` that reaches it, i.e. the confidence of the
        last prediction to keep, the highest one of several equally good
        thresholds; all ``None`` if no prediction matches a label.
    """
    ordered = sorted(entries, key=lambda entry: -entry["confidence_score"])
    confidences = np.array([entry["confidence_score"] for entry in ordered])
    is_tp = np.array([entry["is_tp"] for entry in ordered], dtype=bool)
    if not is_tp.any():
        return {key: None for key in ("confidence_threshold", *_outcome([], num_labels, num_frames))}
    # a threshold keeps all predictions of the same confidence, so it only lies after the last one of them
    is_last = np.append(confidences[1:] != confidences[:-1], True)
    f1 = np.where(is_last, 2.0 * np.cumsum(is_tp) / (np.arange(1, len(ordered) + 1) + num_labels), 0.0)
    best = int(np.argmax(f1))
    return {"confidence_threshold": float(confidences[best]), **_outcome(is_tp[: best + 1].tolist(), num_labels, num_frames)}


def _counts_by_evaluated_class(counts: Dict[str, int], class_of: Dict[str, str]) -> Dict[str, int]:
    """Attribute counts of objects to the evaluated classes they belong to.

    Args:
        counts: The classes joined by ``|`` to the number of objects of
            these classes.
        class_of: Class name to the name of its evaluated class.

    Returns:
        Evaluated class to the number of objects of which one of the
        classes belongs to it; an object of classes of several evaluated
        classes counts for each of them.
    """

    totals: Dict[str, int] = {}
    for classes, count in counts.items():
        for name in {class_of[member] for member in classes.split(CLASS_SEPARATOR)}:
            totals[name] = totals.get(name, 0) + count
    return totals


def _entries_by_evaluated_class(
    aggregation: Aggregation,
    metric: str,
    threshold: float,
    class_of: Dict[str, str],
    confidence: ConfidenceThresholds = KEEP_ALL,
) -> Dict[str, List[Dict[str, Any]]]:
    """Gather the entries of the aggregated samples at a threshold by evaluated class.

    A true positive belongs to the evaluated class of its label, which also
    holds its classes. A false positive counts against the evaluated class
    of each of its classes. The entries at a threshold and confidence are the
    same for all metrics, so they are gathered once per threshold and confidence.

    Args:
        aggregation: Aggregated samples.
        metric: Qualified name of a metric whose records hold the entries at
            the threshold, either directly or by threshold.
        threshold: BEV center distance threshold of the entries.
        class_of: Class name to the name of its evaluated class.
        confidence: Confidences below which the entries leave predictions out.

    Returns:
        ``evaluated class → [entry]``, in sample order.
    """

    def gather() -> Dict[str, List[Dict[str, Any]]]:
        by_class: Dict[str, List[Dict[str, Any]]] = {}
        for record in aggregation.records(metric):
            for entry in record[threshold] if isinstance(record, dict) else record:
                classes = entry["label_classes"] if entry["is_tp"] else entry["classes"]
                for name in {class_of[member] for member in classes.split(CLASS_SEPARATOR)}:
                    by_class.setdefault(name, []).append(entry)
        return by_class

    return aggregation.memo(("entries_by_class", threshold, confidence), gather)
