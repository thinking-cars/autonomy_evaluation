# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

import base64
import json
from functools import partial
from types import SimpleNamespace

import pytest
from autonomy_evaluation.autonomy_evaluation import AutonomyEvaluation, SampleSynchronizer
from autonomy_evaluation.evaluations import CONTEXT, EVALUATED, Input
from autonomy_evaluation.sample_packets import decode_sample_packet, restore_transforms, validate_sample
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.serialization import serialize_message
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from .test_autonomy_evaluation import _evaluating_node, _RecordingEvaluationHandler


def message(timestamp_ns):
    """Create message."""
    value = PoseStamped()
    value.header.stamp.sec, value.header.stamp.nanosec = divmod(timestamp_ns, 1_000_000_000)
    return value


EGO = {"ego": Input(PoseStamped, EVALUATED)}
CRITICALITY = {**EGO, "objects": Input(PoseStamped, CONTEXT)}


def packet(messages, sample_id=1, scene="drive"):
    """Create packet."""
    return String(
        data=json.dumps(
            {
                "version": 1,
                "sample_id": sample_id,
                "scene_id": scene,
                "timestamp_ns": 1_200_000_000,
                "topics": {
                    "/"
                    + name: {
                        "type": "geometry_msgs/msg/PoseStamped",
                        "messages": [base64.b64encode(serialize_message(m)).decode() for m in entries],
                    }
                    for name, entries in messages.items()
                },
            }
        )
    )


def node_with_independent_evaluations():
    """Create node with independent evaluations."""
    comfort = _RecordingEvaluationHandler("comfort", ("ego",))
    criticality = _RecordingEvaluationHandler("criticality", ("ego", "objects"))
    comfort.config = {"max_skew": 0.0}
    criticality.config = {"max_skew": 0.05}
    node = _evaluating_node(requests_samples=True, handlers=[comfort, criticality])
    node.evaluation_input_definitions = {"comfort": EGO, "criticality": CRITICALITY}
    node.packet_inputs = CRITICALITY
    node.packet_input_topics = {"ego": "/ego", "objects": "/objects"}
    node.received_packet_ids = set()
    node.skip_reasons = {"comfort": {}, "criticality": {}}
    node.evaluate_sample = partial(AutonomyEvaluation.evaluate_sample, node)
    return node


def test_missing_objects_skips_only_criticality_and_completes_the_parent_sample():
    """Verify missing objects skips only criticality and completes the parent sample."""
    node = node_with_independent_evaluations()
    AutonomyEvaluation.receive_sample_packet(node, packet({"ego": [message(1_000_000_000)]}))
    assert node.num_recorded_samples == {"comfort": 1, "criticality": 0}
    assert node.num_skipped_samples == {"comfort": 0, "criticality": 1}
    assert len(node.samples_awaiting_scene) == 1
    entry = node.evaluation_handlers[0].recorded_samples[0]
    assert entry["scene_id"] == "drive" and entry["sample_id"] == "1"
    assert entry["stamp"] == 1.0  # source time, not the packet boundary at 1.2 seconds


def test_multiple_objects_affect_only_the_evaluation_reading_them():
    """Verify multiple objects affect only the evaluation reading them."""
    node = node_with_independent_evaluations()
    AutonomyEvaluation.receive_sample_packet(
        node, packet({"ego": [message(1_000_000_000)], "objects": [message(1_000_000_000)] * 2})
    )
    assert node.num_recorded_samples == {"comfort": 1, "criticality": 0}
    assert node.skip_reasons["criticality"] == {"multiple_messages": 1}


def test_each_evaluation_checks_its_own_skew_and_duplicates_are_not_evaluated_twice():
    """Verify each evaluation checks its own skew and duplicates are not evaluated twice."""
    node = node_with_independent_evaluations()
    value = packet({"ego": [message(1_000_000_000)], "objects": [message(900_000_000)]})
    AutonomyEvaluation.receive_sample_packet(node, value)
    AutonomyEvaluation.receive_sample_packet(node, value)
    assert node.num_recorded_samples == {"comfort": 1, "criticality": 0}
    assert node.skip_reasons["criticality"] == {"max_skew": 1}


def test_samples_skipped_by_every_evaluation_still_complete_once():
    """Verify samples skipped by every evaluation still complete once."""
    node = node_with_independent_evaluations()
    AutonomyEvaluation.receive_sample_packet(node, packet({}))
    assert list(node.samples_awaiting_scene) == [[]]
    assert node.num_skipped_samples == {"comfort": 1, "criticality": 1}
    assert node.num_advances == 1


def test_skew_is_full_range_not_only_distance_from_a_central_timestamp():
    """Verify skew is full range not only distance from a central timestamp."""
    inputs = {**CRITICALITY, "third": Input(PoseStamped, CONTEXT)}
    values = {"ego": message(1_050_000_000), "objects": message(1_000_000_000), "third": message(1_100_000_000)}
    with pytest.raises(ValueError, match="max_skew"):
        validate_sample(values, inputs, 0.05)
    validate_sample(values, inputs, 0.1)


def test_static_map_does_not_enter_the_skew_check():
    """Verify static map does not enter the skew check."""
    inputs = {**EGO, "map": Input(object, CONTEXT, static=True)}
    validate_sample({"ego": message(1_000_000_000), "map": object()}, inputs, 0.0)
    with pytest.raises(ValueError, match="missing_input"):
        validate_sample({"ego": message(1_000_000_000)}, inputs, 0.0)


def test_corrupt_content_is_an_input_specific_error():
    """Verify corrupt content is an input specific error."""
    data = json.loads(packet({"ego": [message(1_000_000_000)]}).data)
    data["topics"]["/ego"]["messages"] = ["not base64!"]
    _, values, errors = decode_sample_packet(json.dumps(data), EGO, {"ego": "/ego"})
    assert values["ego"] is None and "ego" in errors


def test_raw_external_comfort_does_not_wait_for_objects():
    """Verify raw external comfort does not wait for objects."""
    node = node_with_independent_evaluations()
    node.requests_samples = False
    node.sample_topic = ""
    node.evaluation_synchronizers = {
        h.name: SampleSynchronizer(
            list(node.evaluation_input_definitions[h.name]),
            callback=partial(node.evaluate_sample, handler=h),
            tolerance=h.config["max_skew"],
        )
        for h in node.evaluation_handlers
    }
    AutonomyEvaluation.receive_message(node, "ego", message(1_000_000_000))
    assert node.num_recorded_samples == {"comfort": 1, "criticality": 0}
    AutonomyEvaluation.receive_message(node, "objects", message(1_020_000_000))
    assert node.num_recorded_samples == {"comfort": 1, "criticality": 1}


def test_packet_transforms_are_available_before_evaluation():
    """Restore packet TFs without waiting for independently delivered original TF topics."""
    installed = []
    buffer = SimpleNamespace(
        set_transform=lambda t, authority: installed.append(("dynamic", t.child_frame_id)),
        set_transform_static=lambda t, authority: installed.append(("static", t.child_frame_id)),
    )
    encoded = base64.b64encode(serialize_message(TFMessage(transforms=[TransformStamped(child_frame_id="ego")]))).decode()
    restore_transforms({"topics": {"/tf": {"messages": [encoded]}, "/tf_static": {"messages": [encoded]}}}, buffer)
    assert installed == [("static", "ego"), ("dynamic", "ego")]
