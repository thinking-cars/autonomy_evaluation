# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Metrics of the deviation of an evaluated trajectory from a reference trajectory.

At each sample, the trajectory of the ``evaluated`` input and that of the
``reference`` input, each from its configured source (see
:mod:`~autonomy_evaluation.evaluations.planning.trajectory_deviation.trajectories`), are
compared over the time they share within the ``horizon`` after the sample:
both are interpolated every ``time_step`` from the stamp of the sample on, and
at each of these times the evaluated pose is compared with the reference pose.
The internal ``deviations`` metric derives these comparisons once:

- ``displacement``: distance between the positions.
- ``longitudinal``, ``lateral``: the displacement along and across the heading
  of the reference, positive if the evaluated position is ahead and to the left.
- ``heading``: angle between the headings.
- ``velocity``: difference of the longitudinal velocities.

Each metric is averaged over the times of a sample and then over the compared
samples, e.g. the average displacement error (ADE). The ``consistency`` of the
planned trajectories of the evaluated input compares each planned trajectory
with the one planned at the previous sample instead.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from autonomy_evaluation.evaluations.Metric import Aggregation, EVALUATED, Input, Metric, REFERENCE, Sample, Value, ValueTree
from autonomy_evaluation.evaluations.planning.trajectory_deviation.trajectories import (
    DRIVEN,
    driven_trajectory,
    message_trajectory,
    message_type,
    PLANNED,
    planned_frame,
    planned_trajectory,
    state_pose,
    TRAJECTORY,
    Trajectory,
    transformed_pose,
    transformed_trajectory,
)
from autonomy_evaluation.utils.PlanarUtils import PlanarUtils
from autonomy_evaluation.utils.TfUtils import TfUtils

# Names of the compared inputs
_EVALUATED = "evaluated"
_REFERENCE = "reference"

# Tolerance in seconds of the times a trajectory is compared at
_EPSILON = 1e-9


#: Sources of the compared inputs unless the evaluation configures others: a planned against a driven trajectory
DEFAULT_SOURCES: Dict[str, str] = {_EVALUATED: PLANNED, _REFERENCE: DRIVEN}


def deviation_inputs(sources: Dict[str, str]) -> Dict[str, Input]:
    """Declare the compared inputs, ``evaluated`` and ``reference``, each of the message type of its source."""
    return {
        _EVALUATED: Input(message_type(sources[_EVALUATED]), EVALUATED),
        _REFERENCE: Input(message_type(sources[_REFERENCE]), REFERENCE),
    }


def planned_trajectory_of(message: Any, source: str, config: Dict[str, Any]) -> Tuple[Optional[Trajectory], str]:
    """Read the planned trajectory of a message of a source, ``planned`` or ``trajectory``, and the frame it is given in."""
    if source == TRAJECTORY:
        return message_trajectory(message, config["base_link_to_geometric_center"]), message.header.frame_id
    return planned_trajectory(message), planned_frame(message)


class _ReadsTrajectories(Metric):
    """Metric reading the inputs of the trajectory deviation evaluation, whose message types depend on their sources.

    Attributes:
        sources: Source of the trajectory of each input, which the evaluation
            sets when it is configured, see
            :meth:`~autonomy_evaluation.evaluations.planning.trajectory_deviation.TrajectoryDeviation.TrajectoryDeviation.configure`.
    """

    sources: Dict[str, str] = DEFAULT_SOURCES


class Deviations(_ReadsTrajectories):
    """Internal metric comparing the evaluated with the reference trajectory at each sample.

    Its result is no metric, but the comparisons the deviation metrics share:
    per sample, the times compared at and the deviations at these times.
    """

    NAME = "deviations"
    INTERNAL = True

    def inputs(self) -> Dict[str, Input]:
        """Read the evaluated and the reference input."""
        return deviation_inputs(self.sources)

    def compute_sample(self, sample: Sample) -> Dict[str, Any]:
        """Record what both trajectories need of a sample, in the frame compared in.

        Returns:
            ``{"stamp", "evaluated", "reference"}``: the stamp of the sample, and
            per input its planned trajectory if that is its source, else the
            pose of the ego vehicle, from which the driven trajectory is built.

        Raises:
            ValueError: An input cannot be transformed into the frame compared
                in, the configured ``fixed_frame`` or else that of the reference, or a
                trajectory message is malformed.
        """
        frame_id = sample.config["fixed_frame"] or sample[_REFERENCE].header.frame_id
        record: Dict[str, Any] = {"stamp": sample.stamp}
        for name in (_EVALUATED, _REFERENCE):
            message = sample[name]
            source = sample.config[f"{name}_source"]
            if source != DRIVEN:
                trajectory, trajectory_frame = planned_trajectory_of(message, source, sample.config)
                transform = TfUtils.planar_transform(
                    sample.tf_buffer, trajectory_frame, frame_id, message.header.stamp, "Trajectories"
                )
                record[name] = transformed_trajectory(trajectory, transform)
            else:
                transform = TfUtils.planar_transform(
                    sample.tf_buffer, message.header.frame_id, frame_id, message.header.stamp, "Trajectories"
                )
                record[name] = transformed_pose(state_pose(message), transform)
        return record

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Compare both trajectories at each sample, building driven trajectories per contiguous sequence.

        Returns:
            ``{"samples": [deviation]}``, one entry per sample, ``None`` if the
            trajectories share no time within the horizon, e.g. without planned
            trajectory or at the last sample of a sequence for a driven one;
            else a dictionary of arrays over the compared times: ``tau``, the
            seconds after the sample, ``displacement``, ``longitudinal``,
            ``lateral``, ``heading`` and ``velocity``, the latter ``None`` if a
            trajectory has no velocities.
        """
        config = aggregation.config
        deviations: List[Optional[Dict[str, Any]]] = []
        for sequence in aggregation.sequences():
            records = aggregation.records(self.name, sequence)
            evaluated = _trajectories(records, _EVALUATED, config[f"{_EVALUATED}_source"], config["horizon"])
            reference = _trajectories(records, _REFERENCE, config[f"{_REFERENCE}_source"], config["horizon"])
            for record, evaluated_trajectory, reference_trajectory in zip(records, evaluated, reference):
                deviations.append(
                    _deviation(
                        evaluated_trajectory, reference_trajectory, record["stamp"], config["horizon"], config["time_step"]
                    )
                )
        return {"samples": deviations}


def _trajectories(records: List[Dict[str, Any]], name: str, source: str, horizon: float) -> List[Optional[Trajectory]]:
    """Return the trajectory of an input at each sample of a sequence, planned or driven over the horizon."""
    if source != DRIVEN:
        return [record[name] for record in records]
    if any(record["stamp"] is None for record in records):
        return [None] * len(records)
    stamps, poses = [record["stamp"] for record in records], [record[name] for record in records]
    return [driven_trajectory(stamps, poses, index, horizon) for index in range(len(records))]


def _compared_times(
    first: Trajectory, second: Trajectory, stamp: float, horizon: float, time_step: float
) -> Optional[np.ndarray]:
    """Return the seconds after a sample at which two trajectories are compared: every time step they share within the horizon."""
    start = max(stamp, first.t[0], second.t[0])
    end = min(stamp + horizon, first.t[-1], second.t[-1])
    first_step = math.ceil((start - stamp) / time_step - _EPSILON)
    last_step = math.floor((end - stamp) / time_step + _EPSILON)
    if last_step < first_step:
        return None
    return np.arange(first_step, last_step + 1) * time_step


def _deviation(
    evaluated: Optional[Trajectory], reference: Optional[Trajectory], stamp: Optional[float], horizon: float, time_step: float
) -> Optional[Dict[str, Any]]:
    """Compare the evaluated with the reference trajectory of a sample, see :meth:`Deviations.aggregate`."""
    if evaluated is None or reference is None or stamp is None:
        return None
    tau = _compared_times(evaluated, reference, stamp, horizon, time_step)
    if tau is None:
        return None
    first, second = evaluated.interpolated(stamp + tau), reference.interpolated(stamp + tau)
    dx, dy = first.x - second.x, first.y - second.y
    cos, sin = np.cos(second.yaw), np.sin(second.yaw)
    return {
        "tau": tau,
        "displacement": np.hypot(dx, dy),
        "longitudinal": cos * dx + sin * dy,
        "lateral": -sin * dx + cos * dy,
        "heading": PlanarUtils.wrap_angle(first.yaw - second.yaw),
        "velocity": None if first.velocity is None or second.velocity is None else first.velocity - second.velocity,
    }


class _DeviationMetric(_ReadsTrajectories):
    """Metric of the deviation of the evaluated from the reference trajectory, building on their comparisons."""

    HIGHER_IS_BETTER = False

    def _error_values(self) -> ValueTree:
        """Describe the values next to the mean absolute deviation that :meth:`_errors` reports."""
        quantity = self.LABEL.lower()
        return {
            "mean": Value(f"Mean signed {quantity}", self.UNIT, None, f"Mean signed {quantity}; its sign tells the direction."),
            "max_abs": Value(f"Max. {quantity}", self.UNIT, False, f"Largest absolute {quantity} over all compared times."),
            "rms": Value(f"RMS {quantity}", self.UNIT, False, f"Root mean square {quantity} over all compared times."),
        }

    def inputs(self) -> Dict[str, Input]:
        """Read the evaluated and the reference input."""
        return deviation_inputs(self.sources)

    def requires(self) -> Tuple[str, ...]:
        """Build on the comparisons of both trajectories."""
        return (Deviations.NAME,)

    @staticmethod
    def _compared(aggregation: Aggregation, quantity: str = "displacement") -> Tuple[List[Dict[str, Any]], Optional[float]]:
        """Return the comparisons of the samples at which a quantity was compared, and the share of these samples."""
        samples = aggregation.results[Deviations.NAME]["samples"]
        compared = [deviation for deviation in samples if deviation is not None and deviation[quantity] is not None]
        return compared, len(compared) / len(samples) if samples else None

    @staticmethod
    def _errors(compared: List[Dict[str, Any]], quantity: str) -> Dict[str, Any]:
        """Report a signed deviation: its mean absolute value, its mean, its largest absolute value and its root mean square."""
        if not compared:
            return {"_value_": None, "mean": None, "max_abs": None, "rms": None}
        values = np.concatenate([deviation[quantity] for deviation in compared])
        return {
            "_value_": float(np.mean([np.mean(np.abs(deviation[quantity])) for deviation in compared])),
            "mean": float(np.mean([np.mean(deviation[quantity]) for deviation in compared])),
            "max_abs": float(np.max(np.abs(values))),
            "rms": float(np.sqrt(np.mean(np.square(values)))),
        }


class Displacement(_DeviationMetric):
    """Displacement of the evaluated from the reference position.

    Configuration:
        ``horizons``: seconds after the sample at which the displacement is
        reported on its own, e.g. after 1 s and 3 s.
        ``miss_threshold``: displacement in meters beyond which the evaluated
        trajectory misses the reference.
    """

    NAME = "displacement"
    LABEL = "ADE"
    UNIT = "m"
    DESCRIPTION = "Average displacement error: displacement from the reference position, averaged over the compared times."
    SUMMARY = True

    def default_config(self) -> Dict[str, Any]:
        """Report the displacement after 1 s and 3 s, and count a miss beyond 2 m, like nuPlan."""
        return {"horizons": [1.0, 3.0], "miss_threshold": 2.0}

    def values(self) -> ValueTree:
        """Describe the final and the largest displacement, that at each horizon, the miss rate and the coverage."""
        return {
            "final": Value("FDE", "m", False, "Final displacement error: displacement at the last compared time.", True),
            "max": Value("Max. displacement", "m", False, "Largest displacement."),
            **{
                f"at_{horizon:g}s": Value(
                    f"Displacement @ {horizon:g} s", "m", False, f"Displacement {horizon:g} s after the sample."
                )
                for horizon in self.config["horizons"]
            },
            "miss_rate": Value(
                "Miss rate",
                None,
                False,
                f"Share of the compared samples whose largest displacement exceeds {self.config['miss_threshold']:g} m.",
                True,
            ),
            "coverage": Value("Coverage", None, None, "Share of the samples that were compared."),
        }

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Report the average, final and largest displacement, the displacement at the horizons and the miss rate.

        Returns:
            ``{"_value_", "final", "max", "at_<horizon>s", "miss_rate",
            "coverage"}``: the average displacement error (ADE) in meters, i.e.
            the displacement averaged over the compared times of a sample and
            then over the samples; the final displacement error (FDE), at the
            last compared time of a sample, averaged over the samples; the
            largest displacement; per horizon, e.g. ``at_1s``, the displacement
            at that time averaged over the samples compared up to it; the share
            of the compared samples whose largest displacement exceeds
            ``miss_threshold``; and the share of the samples that were
            compared. All but ``coverage`` are ``None`` without a compared sample.
        """
        compared, coverage = self._compared(aggregation)
        result: Dict[str, Any] = {"_value_": None, "final": None, "max": None}
        for horizon in self.config["horizons"]:
            at_horizon = [
                float(np.interp(horizon, deviation["tau"], deviation["displacement"]))
                for deviation in compared
                if deviation["tau"][0] - _EPSILON <= horizon <= deviation["tau"][-1] + _EPSILON
            ]
            result[f"at_{horizon:g}s"] = float(np.mean(at_horizon)) if at_horizon else None
        result.update({"miss_rate": None, "coverage": coverage})
        if compared:
            result["_value_"] = float(np.mean([np.mean(deviation["displacement"]) for deviation in compared]))
            result["final"] = float(np.mean([deviation["displacement"][-1] for deviation in compared]))
            result["max"] = float(max(np.max(deviation["displacement"]) for deviation in compared))
            threshold = self.config["miss_threshold"]
            result["miss_rate"] = float(np.mean([np.max(deviation["displacement"]) > threshold for deviation in compared]))
        return result


class Longitudinal(_DeviationMetric):
    """Displacement along the heading of the reference, positive while the evaluated position is ahead."""

    NAME = "longitudinal"
    LABEL = "Longitudinal deviation"
    UNIT = "m"
    DESCRIPTION = "Mean absolute displacement along the heading of the reference."

    def values(self) -> ValueTree:
        """Describe the signed mean, the largest and the root mean square deviation."""
        return self._error_values()

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Report the longitudinal deviation.

        Returns:
            ``{"_value_", "mean", "max_abs", "rms"}``: the absolute
            longitudinal deviation in meters, averaged over the compared times
            of a sample and then over the samples; the same of the signed
            deviation, i.e. whether the evaluated position lags behind
            (negative) or runs ahead; the largest absolute and the root mean
            square deviation over all compared times; ``None`` without a
            compared sample.
        """
        return self._errors(self._compared(aggregation)[0], "longitudinal")


class Lateral(_DeviationMetric):
    """Displacement across the heading of the reference, positive while the evaluated position is to its left."""

    NAME = "lateral"
    LABEL = "Lateral deviation"
    UNIT = "m"
    DESCRIPTION = "Mean absolute displacement across the heading of the reference."
    SUMMARY = True

    def values(self) -> ValueTree:
        """Describe the signed mean, the largest and the root mean square deviation."""
        return self._error_values()

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Report the lateral deviation.

        Returns:
            ``{"_value_", "mean", "max_abs", "rms"}``: like ``longitudinal``,
            across the heading of the reference, the signed mean positive to
            its left.
        """
        return self._errors(self._compared(aggregation)[0], "lateral")


class Heading(_DeviationMetric):
    """Angle between the evaluated and the reference heading."""

    NAME = "heading"
    LABEL = "Heading deviation"
    UNIT = "rad"
    DESCRIPTION = "Mean absolute heading deviation."

    def values(self) -> ValueTree:
        """Describe the final and the largest heading deviation."""
        return {
            "final": Value("Final heading deviation", "rad", False, "Absolute heading deviation at the last compared time."),
            "max_abs": Value("Max. heading deviation", "rad", False, "Largest absolute heading deviation."),
        }

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Report the heading deviation.

        Returns:
            ``{"_value_", "final", "max_abs"}``: the absolute heading deviation
            in radians averaged over the compared times of a sample and then
            over the samples, the same at the last compared time of a sample,
            and the largest absolute deviation; ``None`` without a compared sample.
        """
        compared, _ = self._compared(aggregation)
        if not compared:
            return {"_value_": None, "final": None, "max_abs": None}
        return {
            "_value_": float(np.mean([np.mean(np.abs(deviation["heading"])) for deviation in compared])),
            "final": float(np.mean([abs(deviation["heading"][-1]) for deviation in compared])),
            "max_abs": float(max(np.max(np.abs(deviation["heading"])) for deviation in compared)),
        }


class Velocity(_DeviationMetric):
    """Difference of the evaluated and the reference longitudinal velocity."""

    NAME = "velocity"
    LABEL = "Velocity deviation"
    UNIT = "m/s"
    DESCRIPTION = "Mean absolute deviation of the velocity, over the samples at which both trajectories have velocities."

    def values(self) -> ValueTree:
        """Describe the signed mean, the largest and the root mean square deviation."""
        return self._error_values()

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Report the velocity deviation.

        Returns:
            ``{"_value_", "mean", "max_abs", "rms"}``: like ``longitudinal``, of
            the velocity in m/s, the signed mean positive while the evaluated
            velocity is higher; ``None`` without a sample at which both
            trajectories have velocities.
        """
        return self._errors(self._compared(aggregation, "velocity")[0], "velocity")


class Consistency(_ReadsTrajectories):
    """Consistency of the planned trajectories of the evaluated input over consecutive samples.

    Each planned trajectory is compared with the one planned at the previous
    sample of the same sequence, over the time both share within the horizon
    after the later sample, like the deviation metrics compare the evaluated
    with the reference trajectory. The planned trajectories are those of
    ``trajectory`` messages if that is the source of the evaluated input, else
    the ones planned in its ``EgoData``. They are compared in the configured
    ``fixed_frame``, else in the frame they are given in, which consecutive planned
    trajectories are then taken to share. A planner that keeps to its plans
    deviates little, one that jumps between plans much.
    """

    NAME = "consistency"
    LABEL = "Consistency"
    UNIT = "m"
    HIGHER_IS_BETTER = False
    DESCRIPTION = "Mean displacement between consecutive planned trajectories."

    def values(self) -> ValueTree:
        """Describe the largest displacement and the share of compared pairs of samples."""
        return {
            "max": Value("Max. inconsistency", "m", False, "Largest displacement between consecutive planned trajectories."),
            "coverage": Value(
                "Consistency coverage", None, None, "Share of the pairs of consecutive samples that were compared."
            ),
        }

    def inputs(self) -> Dict[str, Input]:
        """Read the evaluated input only."""
        return {_EVALUATED: deviation_inputs(self.sources)[_EVALUATED]}

    def compute_sample(self, sample: Sample) -> Tuple[Optional[float], Optional[Trajectory]]:
        """Record the stamp of a sample and the trajectory the evaluated input planned at it.

        Raises:
            ValueError: The planned trajectory cannot be transformed into the
                configured ``fixed_frame``, or a trajectory message is malformed.
        """
        message = sample[_EVALUATED]
        source = TRAJECTORY if sample.config["evaluated_source"] == TRAJECTORY else PLANNED
        trajectory, trajectory_frame = planned_trajectory_of(message, source, sample.config)
        if sample.config["fixed_frame"] and trajectory is not None:
            transform = TfUtils.planar_transform(
                sample.tf_buffer, trajectory_frame, sample.config["fixed_frame"], message.header.stamp, "Trajectories"
            )
            trajectory = transformed_trajectory(trajectory, transform)
        return sample.stamp, trajectory

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Report how far consecutive planned trajectories deviate from each other.

        Returns:
            ``{"_value_", "max", "coverage"}``: the displacement between
            consecutive planned trajectories in meters, averaged over their
            compared times and then over the pairs of consecutive samples; the
            largest displacement; and the share of the pairs of consecutive
            samples that were compared; ``None`` without such pairs.
        """
        horizon, time_step = aggregation.config["horizon"], aggregation.config["time_step"]
        displacements: List[np.ndarray] = []
        num_pairs = 0
        for sequence in aggregation.sequences():
            records = aggregation.records(self.name, sequence)
            for (_, previous), (stamp, current) in zip(records, records[1:]):
                num_pairs += 1
                deviation = _deviation(current, previous, stamp, horizon, time_step)
                if deviation is not None:
                    displacements.append(deviation["displacement"])
        return {
            "_value_": float(np.mean([np.mean(values) for values in displacements])) if displacements else None,
            "max": float(max(np.max(values) for values in displacements)) if displacements else None,
            "coverage": len(displacements) / num_pairs if num_pairs else None,
        }
