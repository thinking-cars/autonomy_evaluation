#!/usr/bin/env python3

# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

import os
from typing import Mapping, Sequence

from ament_index_python.packages import get_package_share_directory
from autonomy_evaluation.evaluations import Evaluation, load_evaluations, merged_inputs
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue


def input_remappings(evaluations: Sequence[Evaluation], launch_configurations: Mapping[str, str]) -> list[tuple[str, str]]:
    """Remap the topics the evaluations may read onto the topics given by the launch arguments of their names.

    Every topic any metric of the evaluations reads, whatever its role and whether it is optional, is configured by
    a launch argument of its name, e.g. ``prediction:=/object_list/prediction``; evaluations that read an input of
    the same name read it from the same topic. As the metrics the evaluations compute are only selected by their
    configuration, the topics of all their metrics are remapped; the node only subscribes to those of the computed
    metrics. A topic without such an argument is subscribed in the private namespace of the node, except for a topic
    published next to another one, which the node derives from the topic of that one.

    Args:
        evaluations (Sequence[Evaluation]): evaluations to run
        launch_configurations (Mapping[str, str]): values of the launch arguments by name

    Returns:
        list[tuple[str, str]]: remappings of the node-relative input names
    """
    remappings = []
    for name, declared in merged_inputs(evaluations, available=True).items():
        if declared.static:
            continue  # no topic, but context the node provides, e.g. the map
        if name in launch_configurations:
            remappings.append((name, launch_configurations[name]))
        elif declared.next_to is None:
            remappings.append((name, f"~/{name}"))
    return remappings


def rviz_config(selection: str, evaluations: Sequence[Evaluation], config_directory: str) -> str:
    """Choose the RViz configuration showing the visualization of the evaluations.

    Args:
        selection (str): selection of the evaluations, e.g. the name of an evaluation or of an area
        evaluations (Sequence[Evaluation]): selected evaluations
        config_directory (str): directory holding the RViz configurations

    Returns:
        str: path of the first configuration the directory holds of '<selection>.rviz', '<evaluation>.rviz' of the
            selected evaluations and '<area>.rviz' of their areas, of the default 'conf.rviz' otherwise
    """
    names = [selection, *(evaluation.name for evaluation in evaluations), *(evaluation.AREA for evaluation in evaluations)]
    for name in names:
        path = os.path.join(config_directory, f"{name}.rviz")
        if name and os.path.isfile(path):
            return path
    return os.path.join(config_directory, "conf.rviz")


def launch_node(context: LaunchContext, remappings: list) -> list[Node]:
    """Launch the node with the topics of the selected evaluations remapped, and RViz showing their visualization.

    Args:
        context (LaunchContext): launch context holding the launch arguments
        remappings (list): remappings of the names other than the topics of the evaluation

    Returns:
        list[Node]: node and, if opening RViz, RViz to launch
    """
    selection = LaunchConfiguration("evaluation").perform(context)
    evaluations = load_evaluations(selection)
    # a parameter file configures each evaluation, e.g. which metrics it computes, by parameters named after it
    config = LaunchConfiguration("config").perform(context)
    node = Node(
        package="autonomy_evaluation",
        executable="autonomy_evaluation",
        namespace=LaunchConfiguration("namespace"),
        name=LaunchConfiguration("name"),
        parameters=[
            *([config] if config else []),
            {"evaluation": LaunchConfiguration("evaluation")},
            {"visualize": ParameterValue(LaunchConfiguration("visualize"), value_type=bool)},
            {"sample_source": LaunchConfiguration("sample_source")},
            {"sample_info": ParameterValue(LaunchConfiguration("sample_info"), value_type=bool)},
            {"shutdown_completes": ParameterValue(LaunchConfiguration("shutdown_completes"), value_type=bool)},
            {"sync_tolerance": ParameterValue(LaunchConfiguration("sync_tolerance"), value_type=float)},
            {"samples_per_request": ParameterValue(LaunchConfiguration("samples_per_request"), value_type=int)},
            {"sample_ids": ParameterValue(LaunchConfiguration("sample_ids"), value_type=str)},
            {"evaluation_timeout": ParameterValue(LaunchConfiguration("evaluation_timeout"), value_type=float)},
            {"results_path": ParameterValue(LaunchConfiguration("results_path"), value_type=str)},
            {"map_server": ParameterValue(LaunchConfiguration("map_server"), value_type=str)},
        ],
        arguments=["--ros-args", "--log-level", LaunchConfiguration("log_level")],
        remappings=input_remappings(evaluations, context.launch_configurations) + remappings,
        output="screen",
        emulate_tty=True,
    )
    # the visualization may also be shown by an RViz of its own, e.g. that of a simulation, which then opens none here
    if LaunchConfiguration("rviz").perform(context) != "true":
        return [node]
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=[
            "-d",
            rviz_config(selection, evaluations, os.path.join(get_package_share_directory("autonomy_evaluation"), "config")),
        ],
        output="screen",
    )
    return [node, rviz]


def generate_launch_description():
    """Create and return the launch description for the autonomy_evaluation node."""

    # Service of the dataset node the evaluation requests the samples to evaluate from, and services
    # starting the next scene and finishing the evaluation, remapped onto the names their arguments
    # resolve to just like the evaluation's data inputs.
    remappable_topics = [
        DeclareLaunchArgument(
            "request_samples",
            default_value="~/request_samples",
            description="service of the dataset node used to request the samples to evaluate",
        ),
        DeclareLaunchArgument(
            "next_scene",
            default_value="~/next_scene",
            description="service starting the next scene of the samples published by others, e.g. called by a closed-loop "
            "simulation between two scenarios",
        ),
        DeclareLaunchArgument(
            "finish",
            default_value="~/finish",
            description="service finishing the evaluation, e.g. called by a closed-loop simulation after its last scenario",
        ),
    ]

    args = [
        *remappable_topics,
        DeclareLaunchArgument(
            "evaluation",
            default_value="object_detection_3d",
            description="evaluations to run on the same samples: the name of an evaluation of this package, of an area "
            "running all its evaluations, e.g. 'driving_behavior', or '<module>:<class>' of an evaluation implemented in "
            "another package; several as comma-separated list, e.g. 'criticality,comfort'; each topic the evaluations read "
            "is set by an argument of its name, e.g. prediction:=/topic",
        ),
        DeclareLaunchArgument(
            "config",
            default_value="",
            description="path of a ROS parameter file configuring the evaluations, e.g. which metrics they compute, by "
            "parameters named '<evaluation>.<entry>' (default configuration if empty)",
        ),
        DeclareLaunchArgument("name", default_value="autonomy_evaluation", description="node name"),
        DeclareLaunchArgument("namespace", default_value="", description="node namespace"),
        DeclareLaunchArgument(
            "log_level", default_value="info", description="ROS logging level (debug, info, warn, error, fatal)"
        ),
        DeclareLaunchArgument("use_sim_time", default_value="true", description="use simulation clock"),
        DeclareLaunchArgument(
            "visualize",
            default_value="false",
            choices=["true", "false"],
            description="publish the per-sample visualization of the evaluation and, unless rviz is false, open RViz on it",
        ),
        DeclareLaunchArgument(
            "rviz",
            default_value=LaunchConfiguration("visualize"),
            choices=["true", "false"],
            description="open RViz on the visualization of the evaluation, as visualize by default; false only publishes it for "
            "an RViz of its own, e.g. that of a simulation",
        ),
        DeclareLaunchArgument(
            "sample_source",
            default_value="dataset",
            choices=["dataset", "external"],
            description="'dataset' requests the samples to evaluate from the dataset one after another; 'external' "
            "evaluates the samples published by others, e.g. by a simulation or the playback panel in RViz",
        ),
        DeclareLaunchArgument(
            "sample_info",
            default_value="false",
            choices=["true", "false"],
            description="assemble the samples from the messages the dataset lists in its sample info instead of matching "
            "them by their stamp, e.g. of recorded drives",
        ),
        DeclareLaunchArgument(
            "shutdown_completes",
            default_value="false",
            choices=["true", "false"],
            description="with sample source 'external', mark the results written when the node is stopped as complete, e.g. "
            "when an orchestration stops the evaluation together with the simulation at the end of each scenario",
        ),
        DeclareLaunchArgument(
            "sync_tolerance",
            default_value="0.0",
            description="seconds by which the stamps of the messages of a sample may differ (0 matches exact stamps only)",
        ),
        DeclareLaunchArgument(
            "samples_per_request",
            default_value="1",
            description="number of samples to request from the dataset at a time (0 requests all remaining samples at once)",
        ),
        DeclareLaunchArgument(
            "sample_ids",
            default_value="",
            description="comma-separated IDs of the dataset samples to evaluate (all samples if empty)",
        ),
        DeclareLaunchArgument(
            "evaluation_timeout",
            default_value="60.0",
            description="seconds to wait for a published sample to be evaluated before continuing without it",
        ),
        DeclareLaunchArgument(
            "map_server",
            default_value="",
            description="node providing the Lanelet2 map of the current scene by its parameters, e.g. '/datasets' of "
            "autonomy_datasets or '/lanelet2_map_server' (evaluated without map if empty)",
        ),
        DeclareLaunchArgument(
            "results_path",
            default_value="",
            description="path of the JSON file the results of an evaluation are written to, in which '{evaluation}' is "
            "replaced by the name of the evaluation, as required to run several (results are only logged if empty)",
        ),
    ]

    # The topics the evaluations read and the visualization RViz shows depend on the selected
    # evaluations, so the node and RViz are only created once the launch arguments are known
    remappings = [(la.default_value[0].text, LaunchConfiguration(la.name)) for la in remappable_topics]
    nodes = OpaqueFunction(function=launch_node, kwargs={"remappings": remappings})

    return LaunchDescription(
        [
            *args,
            SetParameter("use_sim_time", LaunchConfiguration("use_sim_time")),
            nodes,
        ]
    )
