# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Description of the evaluations, for those who run them and show their results, e.g. the Autonomy.Hub.

The description of an evaluation is derived from the code that computes it, so
that it always matches the results the evaluation writes. It tells:

* what the evaluation is: its name, title, description, area, version and the
  release notes of that version,
* the topics it reads (``inputs``), each with its ROS message type and role,
* how the values of its results read (``values``): each by its path below the
  ``metrics`` of the results, with label, unit and direction, and whether it
  summarizes the evaluation,
* its configuration with the default values (``config``).

An evaluation only reads topics, wherever they come from. What a system under
test is made of, which of its parts an evaluation evaluates, and how evaluated
systems are ranked, is left to those who run the evaluations.

``ros2 run autonomy_evaluation describe`` prints the description of the
evaluations of this package as JSON. The release image carries it in its label
:data:`DESCRIPTION_LABEL`, so that the description of an image can be read from
its registry without running it.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, Iterator, List, Optional, Sequence

from autonomy_evaluation.evaluations.Evaluation import _type_name, CONFIG_SEPARATOR, Evaluation
from autonomy_evaluation.evaluations.Metric import MetricGroup, Value, VALUE_KEY, ValueTree
from autonomy_evaluation.evaluations.registry import EVALUATIONS, load_evaluations, SELECTION_SEPARATOR

#: Version of the format of the description, raised whenever an entry is removed or changes its meaning.
SCHEMA_VERSION = 1

#: Label of the release image holding the description of its evaluations, as compact JSON.
DESCRIPTION_LABEL = "de.thinking-cars.autonomy-evaluation.description"


def describe(selection: str = "") -> Dict[str, Any]:
    """Describe the evaluations of a selection.

    Args:
        selection: Comma-separated names of evaluations or areas, see
            :func:`~autonomy_evaluation.evaluations.registry.resolve_selection`;
            all evaluations of this package if empty.

    Returns:
        ``{"schema": SCHEMA_VERSION, "evaluations": [...]}`` with the
        description of each selected evaluation, see :func:`describe_evaluation`.

    Raises:
        ValueError: The selection names an unknown evaluation, or an evaluation
            describes itself inconsistently.
    """
    evaluations = load_evaluations(selection or SELECTION_SEPARATOR.join(EVALUATIONS))
    return {"schema": SCHEMA_VERSION, "evaluations": [describe_evaluation(evaluation) for evaluation in evaluations]}


def describe_evaluation(evaluation: Evaluation) -> Dict[str, Any]:
    """Describe an evaluation with its default configuration, which it is configured with.

    Args:
        evaluation: The evaluation to describe.

    Returns:
        The description of the evaluation, with the entries ``name``,
        ``title``, ``description``, ``area``, ``version``, ``release_notes``
        (of that version), ``headline_metric``, ``inputs`` (see
        :func:`_describe_inputs`), ``values`` (see :func:`_describe_values`) and
        ``config``.

    Raises:
        ValueError: The headline metric is no metric the evaluation reports.
    """
    evaluation.configure()
    selectable = [name for name, metric in evaluation.available_metrics().items() if not metric.INTERNAL]
    if evaluation.HEADLINE_METRIC is not None and evaluation.HEADLINE_METRIC not in selectable:
        raise ValueError(
            f"HEADLINE_METRIC of evaluation '{evaluation.name}' is '{evaluation.HEADLINE_METRIC}', expected one of {selectable}"
        )
    return {
        "name": evaluation.name,
        "title": evaluation.title,
        "description": evaluation.description,
        "area": evaluation.AREA or None,
        "version": evaluation.version,
        "release_notes": evaluation.release_notes.get(evaluation.version),
        "headline_metric": evaluation.HEADLINE_METRIC,
        "inputs": _describe_inputs(evaluation),
        "values": _describe_values(evaluation),
        "config": evaluation.config_defaults(),
    }


def _describe_inputs(evaluation: Evaluation) -> List[Dict[str, Any]]:
    """Describe the inputs of all metrics of an evaluation.

    Returns:
        One entry per input: its ``name``, ROS message ``type``, ``role``, and
        whether it is ``optional``, read by its ``latest`` message, ``static``
        context rather than a topic, or published ``next_to`` the topic of
        another input (``{"input", "suffix"}``) and so not configured on its own.
    """
    return [
        {
            "name": name,
            "type": _type_name(declared.msg_type),
            "role": declared.role,
            "optional": declared.optional,
            "latest": declared.latest,
            "static": declared.static,
            "next_to": {"input": declared.next_to[0], "suffix": declared.next_to[1]} if declared.next_to else None,
        }
        for name, declared in evaluation.available_inputs().items()
    ]


def _describe_values(evaluation: Evaluation) -> List[Dict[str, Any]]:
    """Describe the values of the results of an evaluation, in the order they are reported in.

    Returns:
        One entry per described value: its ``path`` below the ``metrics`` of
        the results, e.g. ``["ap", "dist_2.0", "_value_"]``, the qualified name
        of the ``metric`` reporting it, the ``group`` of that metric, if any,
        and the fields of :class:`~autonomy_evaluation.evaluations.Metric.Value`.
        The value of the evaluation itself, that of its headline metric, comes
        first.
    """
    groups = {block.name: block.label for block in evaluation.metrics() if isinstance(block, MetricGroup)}
    entries: List[Dict[str, Any]] = []
    for name, metric in evaluation.available_metrics().items():
        if metric.INTERNAL:
            continue
        path = name.split(CONFIG_SEPARATOR)
        group = groups.get(path[0]) if len(path) > 1 else None
        if name == evaluation.HEADLINE_METRIC:
            entries.insert(0, _entry([VALUE_KEY], name, group, metric.value(), summary=True))
        entries.append(_entry([*path, VALUE_KEY], name, group, metric.value()))
        entries.extend(_entry(sub_path, name, group, value) for sub_path, value in _flattened(metric.values(), path))
    return entries


def _flattened(tree: ValueTree, path: Sequence[str]) -> Iterator[tuple]:
    """Yield the path and the description of each value of a nested description, in its order."""
    for key, described in tree.items():
        if isinstance(described, Value):
            yield [*path, key], described
        elif isinstance(described, dict):
            yield from _flattened(described, [*path, key])
        else:
            raise ValueError(f"The value '{key}' below {list(path)} is described by {described!r}, expected a Value")


def _entry(path: List[str], metric: str, group: Optional[str], value: Value, summary: bool = False) -> Dict[str, Any]:
    """Build the description of a single value of the results."""
    return {
        "path": path,
        "metric": metric,
        "group": group,
        "label": value.label,
        "unit": value.unit,
        "higher_is_better": value.higher_is_better,
        "description": value.description or None,
        "summary": value.summary or summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the description of the evaluations as JSON, e.g. ``ros2 run autonomy_evaluation describe criticality``."""
    parser = argparse.ArgumentParser(
        prog="describe",
        description="Describe the evaluations of Autonomy.Evaluation as JSON: their topics, the values of their results "
        "and their configuration.",
    )
    parser.add_argument(
        "selection",
        nargs="?",
        default="",
        help="comma-separated names of evaluations or areas, or <module>:<class>; all evaluations of this package by default",
    )
    parser.add_argument("--compact", action="store_true", help="print on a single line, e.g. for the label of an image")
    arguments = parser.parse_args(argv)
    try:
        description = describe(arguments.selection)
    except ValueError as error:
        print(f"describe: {error}", file=sys.stderr)
        return 2
    # ASCII only, e.g. "m/s²", so that the output survives any locale and the label of an image
    text = json.dumps(description, separators=(",", ":") if arguments.compact else None, indent=None if arguments.compact else 2)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
