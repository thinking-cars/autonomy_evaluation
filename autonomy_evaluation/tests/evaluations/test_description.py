# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for describing the evaluations: what they are, the topics they read and how the values of their results read.

Those who run the evaluations and show their results, e.g. the Autonomy.Hub, register an evaluation
from its description rather than from what a person types in. The description therefore has to
match the results the evaluation writes, value by value, and every evaluation of this package has to
describe itself fully: a title and labelled values. Minimal evaluations cover the rules of the
description; the evaluations of this package cover that they follow them.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest
from autonomy_evaluation.evaluations import EVALUATIONS, load_evaluation
from autonomy_evaluation.evaluations.description import describe, describe_evaluation, main, SCHEMA_VERSION
from autonomy_evaluation.evaluations.Evaluation import Evaluation
from autonomy_evaluation.evaluations.Metric import Aggregation, EVALUATED, Input, Metric, MetricGroup, REFERENCE, Value


class _Error(Metric):
    """Mean error of the predictions.

    Everything after the first paragraph is left out of the description.
    """

    NAME = "error"
    UNIT = "m"
    HIGHER_IS_BETTER = False

    def inputs(self) -> Dict[str, Input]:
        """Read the predictions and the labels."""
        return {"prediction": Input(int, EVALUATED), "label": Input(int, REFERENCE, next_to=("prediction", "/labels"))}

    def default_config(self) -> Dict[str, Any]:
        """Report the error at a configurable threshold."""
        return {"threshold": 2.0}

    def values(self) -> Dict[str, Any]:
        """Describe the largest error and the error at the threshold, nested like the result."""
        return {
            "max": Value("Max. error", "m", False, "Largest error.", True),
            f"at_{self.config['threshold']:g}": {"_value_": Value("Error at threshold", "m", False)},
        }

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Report nothing, the description does not compute the metric."""
        return {"_value_": None}


class _Count(Metric):
    """Number of predictions."""

    NAME = "count"
    LABEL = "Predictions"

    def inputs(self) -> Dict[str, Input]:
        """Read the predictions."""
        return {"prediction": Input(int, EVALUATED)}

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        """Report nothing, the description does not compute the metric."""
        return {"_value_": None}


class _Internal(_Count):
    """Data other metrics build on, which is never reported."""

    NAME = "internal"
    INTERNAL = True


class _ToyEvaluation(Evaluation):
    """Evaluation of an error and a count of predictions, the latter in a group."""

    VERSION = "1.2.0"
    RELEASE_NOTES = {"1.0.0": "First", "1.2.0": "Reports the largest error"}
    AREA = "perception"

    def __init__(self) -> None:
        """Name the evaluation."""
        super().__init__(name="toy_errors", description="Errors of a toy.")

    def metrics(self) -> List[Any]:
        """Compose the evaluation of the error, an internal metric and the counts."""
        return [_Error(), _Internal(), MetricGroup("counts", [_Count()], label="Counts")]


def _described(evaluation: Evaluation, path: List[str]) -> Dict[str, Any]:
    """Return the description of the value at a path, failing the test if there is none."""
    matches = [value for value in describe_evaluation(evaluation)["values"] if value["path"] == path]
    assert len(matches) == 1, f"{path} is described {len(matches)} times"
    return matches[0]


def _at(metrics: Dict[str, Any], path: List[str]) -> Any:
    """Return the value at a path of the metrics of results, raising KeyError if there is none."""
    node: Any = metrics
    for key in path:
        if not isinstance(node, dict):
            raise KeyError("/".join(path))
        node = node[key]
    return node


class TestDescribeEvaluation:
    """Tests describing a single evaluation."""

    def test_describes_what_the_evaluation_is(self):
        """The description names the evaluation, its title derived from its name, and the release notes of its version."""
        description = describe_evaluation(_ToyEvaluation())

        assert {key: description[key] for key in ("name", "title", "area", "version", "release_notes", "headline_metric")} == {
            "name": "toy_errors",
            "title": "Toy errors",
            "area": "perception",
            "version": "1.2.0",
            "release_notes": "Reports the largest error",
            "headline_metric": None,
        }

    def test_leaves_what_the_hub_decides_out(self):
        """What an evaluation evaluates in a system under test, how it ranks and where it is documented is not described."""
        assert not {"subject", "ranking_metric", "documentation_url"} & set(describe_evaluation(_ToyEvaluation()))

    def test_describes_the_inputs_of_all_metrics(self):
        """Every input is described with its message type, role and how it is read."""
        inputs = {item["name"]: item for item in describe_evaluation(_ToyEvaluation())["inputs"]}

        assert inputs["prediction"] == {
            "name": "prediction",
            "type": "int",
            "role": EVALUATED,
            "optional": False,
            "latest": False,
            "static": False,
            "next_to": None,
        }
        assert inputs["label"]["next_to"] == {"input": "prediction", "suffix": "/labels"}

    def test_describes_the_aggregated_value_of_each_reported_metric(self):
        """A metric without label is labelled by its name and described by the first paragraph of its docstring."""
        assert _described(_ToyEvaluation(), ["error", "_value_"]) == {
            "path": ["error", "_value_"],
            "metric": "error",
            "group": None,
            "label": "error",
            "unit": "m",
            "higher_is_better": False,
            "description": "Mean error of the predictions.",
            "summary": False,
        }

    def test_describes_the_nested_values_of_a_metric_by_their_configuration(self):
        """Values next to the aggregated value are described at their paths, which may follow the configuration."""
        assert _described(_ToyEvaluation(), ["error", "max"])["label"] == "Max. error"
        assert _described(_ToyEvaluation(), ["error", "at_2", "_value_"])["unit"] == "m"

    def test_describes_a_metric_of_a_group_below_the_group(self):
        """A metric of a group is described at its path below the group, with the label of the group."""
        described = _described(_ToyEvaluation(), ["counts", "count", "_value_"])

        assert (described["metric"], described["group"], described["label"]) == ("counts.count", "Counts", "Predictions")

    def test_leaves_internal_metrics_out(self):
        """An internal metric is never reported, so it is not described."""
        assert all(value["metric"] != "internal" for value in describe_evaluation(_ToyEvaluation())["values"])

    def test_describes_the_value_of_the_evaluation_first_with_a_headline_metric(self):
        """The value of the headline metric is the value of the evaluation itself, described first and as summary."""
        evaluation = _ToyEvaluation()
        evaluation.HEADLINE_METRIC = "error"
        description = describe_evaluation(evaluation)

        assert description["headline_metric"] == "error"
        assert (description["values"][0]["path"], description["values"][0]["label"]) == (["_value_"], "error")
        assert description["values"][0]["summary"]

    @pytest.mark.parametrize("name", ["unknown", "internal"])
    def test_rejects_a_headline_metric_that_is_not_reported(self, name):
        """The headline metric has to be a metric the evaluation reports."""
        evaluation = _ToyEvaluation()
        evaluation.HEADLINE_METRIC = name

        with pytest.raises(ValueError, match="HEADLINE_METRIC"):
            describe_evaluation(evaluation)

    def test_rejects_a_value_described_by_something_else(self):
        """A value is described by a Value, or by the descriptions of a nested result."""

        class _Wrong(_Count):
            """Counts, describing a value by a string."""

            def values(self) -> Dict[str, Any]:
                """Describe a value wrongly."""
                return {"max": "Max. count"}

        evaluation = _ToyEvaluation()
        evaluation.metrics = lambda: [_Wrong()]

        with pytest.raises(ValueError, match="max"):
            describe_evaluation(evaluation)


class TestDescribeThisPackage:
    """Tests that the evaluations of this package describe themselves fully and as they report."""

    def test_describes_every_evaluation_by_default(self):
        """Without selection, all evaluations of this package are described, in the order they are registered in."""
        description = describe()

        assert description["schema"] == SCHEMA_VERSION
        assert [evaluation["name"] for evaluation in description["evaluations"]] == list(EVALUATIONS)

    def test_the_description_is_json(self):
        """The description is written as JSON, e.g. into the label of the release image."""
        assert json.loads(json.dumps(describe())) == describe()

    @pytest.mark.parametrize("name", sorted(EVALUATIONS))
    def test_every_evaluation_describes_itself(self, name):
        """Every evaluation of this package has a title, an area and a description."""
        description = describe_evaluation(load_evaluation(name))

        assert description["title"] and description["title"] != name
        assert description["area"] and description["description"]

    @pytest.mark.parametrize("name", sorted(EVALUATIONS))
    def test_every_reported_metric_is_labelled(self, name):
        """Every reported metric of this package has a label and a description, and some values summarize it."""
        values = describe_evaluation(load_evaluation(name))["values"]

        unlabelled = [value["path"] for value in values if value["label"] == value["metric"] or not value["description"]]
        assert not unlabelled
        assert any(value["summary"] for value in values)

    @pytest.mark.parametrize("name", sorted(EVALUATIONS))
    def test_every_described_value_is_reported(self, name):
        """Every value the description names is in the results the evaluation writes, even without samples."""
        evaluation = load_evaluation(name)
        metrics = evaluation.finalize()["metrics"]

        for value in describe_evaluation(evaluation)["values"]:
            _at(metrics, value["path"])

    def test_describes_ros_message_types_like_ros(self):
        """Topics are described by the ROS name of their message type, context by the name of its class."""
        inputs = {item["name"]: item for item in describe_evaluation(load_evaluation("criticality"))["inputs"]}

        assert inputs["ego_data"]["type"] == "perception_msgs/msg/EgoData"
        assert inputs["map"]["static"]


class TestMain:
    """Tests the command printing the description."""

    def test_prints_the_selected_evaluations(self, capsys):
        """The command prints the description of the selection as JSON."""
        assert main(["criticality,comfort"]) == 0

        printed = json.loads(capsys.readouterr().out)
        assert [evaluation["name"] for evaluation in printed["evaluations"]] == ["criticality", "comfort"]

    def test_prints_compact_ascii_for_a_label(self, capsys):
        """The compact description is a single line of ASCII, which any locale and an image label keep."""
        assert main(["comfort", "--compact"]) == 0

        printed = capsys.readouterr().out
        assert printed.count("\n") == 1 and printed.isascii()
        assert "m/s²" in json.loads(printed)["evaluations"][0]["values"][0]["unit"]

    def test_fails_on_an_unknown_evaluation(self, capsys):
        """An unknown evaluation is named on stderr, with a failing exit code."""
        assert main(["no_such_evaluation"]) == 2

        assert "no_such_evaluation" in capsys.readouterr().err
