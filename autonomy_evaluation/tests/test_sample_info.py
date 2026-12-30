# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

from functools import partial

import pytest
from autonomy_datasets_msgs.msg import SampleInfo
from autonomy_evaluation.autonomy_evaluation import AutonomyEvaluation, SampleSynchronizer
from autonomy_evaluation.evaluations import CONTEXT, EVALUATED, Input
from autonomy_evaluation.sample_info import sample_inputs, SampleInfoMatcher, validate_sample
from geometry_msgs.msg import PoseStamped

from .test_autonomy_evaluation import _evaluating_node, _RecordingEvaluationHandler


def message(timestamp_ns):
    """Create a message stamped at the given time."""
    value = PoseStamped()
    value.header.stamp.sec, value.header.stamp.nanosec = divmod(timestamp_ns, 1_000_000_000)
    return value


def sample_info(listed, sample_id=1, timestamp_ns=1_200_000_000):
    """Create the sample info of a sample listing the given (topic, stamp) of its messages."""
    info = SampleInfo(sample_id=sample_id, scene_id="drive")
    info.header.stamp.sec, info.header.stamp.nanosec = divmod(timestamp_ns, 1_000_000_000)
    for topic, timestamp in listed:
        info.topics.append(topic)
        # a message without header, e.g. of /tf, is listed with an empty one
        info.headers.append(message(timestamp if timestamp is not None else 0).header)
    return info


EGO = {"ego": Input(PoseStamped, EVALUATED)}
CRITICALITY = {**EGO, "objects": Input(PoseStamped, CONTEXT)}
TOPICS = {"ego": "/ego", "objects": "/objects"}


class TestSampleInfoMatcher:
    """Tests assembling the samples listed in the sample info from the received messages."""

    def test_assembles_the_listed_messages_whichever_arrives_first(self):
        """A sample is complete once its info and all messages it lists of the inputs have been received."""
        matcher = SampleInfoMatcher(TOPICS)
        assert matcher.add_message("ego", message(1_000_000_000)) == []
        info = sample_info([("/ego", 1_000_000_000), ("/objects", 900_000_000), ("/tf", None)])
        assert matcher.add_sample_info(info) == []
        ((completed, messages),) = matcher.add_message("objects", message(900_000_000))
        assert completed is info
        assert [m.header.stamp.nanosec for m in messages["ego"] + messages["objects"]] == [0, 900_000_000]

    def test_repeated_message_is_assigned_to_each_sample_listing_it(self):
        """The latest message of a topic published again with the next sample belongs to both samples."""
        matcher = SampleInfoMatcher(TOPICS)
        listed = [("/ego", 1_000_000_000)]
        matcher.add_message("ego", message(1_000_000_000))
        matcher.add_message("ego", message(1_000_000_000))
        assert len(matcher.add_sample_info(sample_info(listed, sample_id=1))) == 1
        ((completed, messages),) = matcher.add_sample_info(sample_info(listed, sample_id=2))
        assert completed.sample_id == 2 and len(messages["ego"]) == 1
        assert not matcher.received

    def test_completes_the_samples_in_the_order_they_were_published(self):
        """A later sample whose messages are complete waits for an earlier one."""
        matcher = SampleInfoMatcher(TOPICS)
        matcher.add_sample_info(sample_info([("/ego", 1_000_000_000)], sample_id=1))
        assert matcher.add_message("ego", message(1_100_000_000)) == []
        assert matcher.add_sample_info(sample_info([("/ego", 1_100_000_000)], sample_id=2)) == []
        completed = matcher.add_message("ego", message(1_000_000_000))
        assert [info.sample_id for info, _ in completed] == [1, 2]

    def test_gives_up_on_missing_messages_once_more_samples_wait(self):
        """A sample whose message was dropped is completed without it, so that the evaluation does not stall."""
        matcher = SampleInfoMatcher(TOPICS, max_pending=2)
        matcher.add_sample_info(sample_info([("/ego", 1_000_000_000)], sample_id=1))
        matcher.add_sample_info(sample_info([("/ego", 1_100_000_000)], sample_id=2))
        matcher.add_message("ego", message(1_100_000_000))
        completed = matcher.add_sample_info(sample_info([], sample_id=3))
        assert [(info.sample_id, len(messages["ego"])) for info, messages in completed] == [(1, 0), (2, 1), (3, 0)]


def test_sample_inputs_reports_inputs_with_several_messages():
    """An input with several messages is an error, an input without one is missing."""
    values, errors = sample_inputs({"ego": [message(1)], "objects": [message(1)] * 2, "route": []})
    assert list(values) == ["ego"]
    assert list(errors) == ["objects"] and errors["objects"].startswith("multiple_messages")


def node_with_independent_evaluations():
    """Create a node assembling its samples from the sample info, with comfort and criticality evaluations."""
    comfort = _RecordingEvaluationHandler("comfort", ("ego",))
    criticality = _RecordingEvaluationHandler("criticality", ("ego", "objects"))
    node = _evaluating_node(requests_samples=True, handlers=[comfort, criticality])
    node.sync_tolerance = 0.05
    node.evaluation_input_definitions = {"comfort": EGO, "criticality": CRITICALITY}
    node.sample_info_matcher = SampleInfoMatcher(TOPICS)
    node.evaluate_sample = partial(AutonomyEvaluation.evaluate_sample, node)
    node.evaluate_listed_sample = partial(AutonomyEvaluation.evaluate_listed_sample, node)
    return node


def receive(node, listed, sample_id=1):
    """Receive the messages of a sample, then its sample info."""
    for name, timestamp in listed:
        AutonomyEvaluation.receive_message(node, name, message(timestamp))
    AutonomyEvaluation.receive_sample_info(node, sample_info([("/" + name, t) for name, t in listed], sample_id=sample_id))


def test_missing_objects_skip_only_criticality():
    """An evaluation without a required input skips the sample, the others evaluate it with its ID and source time."""
    node = node_with_independent_evaluations()
    receive(node, [("ego", 1_000_000_000)], sample_id=7)
    assert node.num_recorded_samples == {"comfort": 1, "criticality": 0}
    assert node.skip_reasons["criticality"] == {"missing_input": 1}
    entry = node.evaluation_handlers[0].recorded_samples[0]
    assert entry["sample_id"] == "7"
    assert entry["stamp"] == 1.0  # source time of the evaluated input, not the sample's end at 1.2 seconds


def test_multiple_objects_affect_only_the_evaluation_reading_them():
    """Several messages of an input are an error for the evaluations reading it only."""
    node = node_with_independent_evaluations()
    receive(node, [("ego", 1_000_000_000), ("objects", 1_000_000_000), ("objects", 1_000_000_000)])
    assert node.num_recorded_samples == {"comfort": 1, "criticality": 0}
    assert node.skip_reasons["criticality"] == {"multiple_messages": 1}


def test_each_evaluation_checks_the_stamps_of_its_own_inputs():
    """Each evaluation checks the difference of the stamps of its own inputs."""
    node = node_with_independent_evaluations()
    receive(node, [("ego", 1_000_000_000), ("objects", 900_000_000)])
    assert node.num_recorded_samples == {"comfort": 1, "criticality": 0}
    assert node.skip_reasons["criticality"] == {"sync_tolerance": 1}


def test_samples_skipped_by_every_evaluation_still_complete_once():
    """A sample no evaluation can evaluate is dropped once, so that the evaluation continues."""
    node = node_with_independent_evaluations()
    receive(node, [])
    assert list(node.samples_awaiting_scene) == [[]]
    assert node.num_skipped_samples == {"comfort": 1, "criticality": 1}
    assert node.num_advances == 1


def test_stamps_differ_by_the_earliest_and_latest_stamp():
    """The stamps of the inputs differ by the difference of the earliest and the latest one."""
    inputs = {**CRITICALITY, "third": Input(PoseStamped, CONTEXT)}
    values = {"ego": message(1_050_000_000), "objects": message(1_000_000_000), "third": message(1_100_000_000)}
    with pytest.raises(ValueError, match="sync_tolerance"):
        validate_sample(values, inputs, 0.05)
    validate_sample(values, inputs, 0.1)


def test_inputs_not_matched_by_their_stamp_are_not_checked():
    """The stamps of a static map and of the latest route are not checked, but the map is still required."""
    inputs = {
        **EGO,
        "map": Input(object, CONTEXT, static=True),
        "route": Input(PoseStamped, CONTEXT, optional=True, latest=True),
    }
    validate_sample({"ego": message(1_000_000_000), "map": object(), "route": message(0)}, inputs, 0.0)
    with pytest.raises(ValueError, match="missing_input"):
        validate_sample({"ego": message(1_000_000_000)}, inputs, 0.0)


def test_raw_external_comfort_does_not_wait_for_objects():
    """Without the sample info, each evaluation matches the messages of its own inputs by their stamps."""
    node = node_with_independent_evaluations()
    node.requests_samples = False
    node.sample_info_matcher = None
    node.evaluation_synchronizers = {
        h.name: SampleSynchronizer(
            list(node.evaluation_input_definitions[h.name]),
            callback=partial(node.evaluate_sample, handler=h),
            tolerance=node.sync_tolerance,
        )
        for h in node.evaluation_handlers
    }
    AutonomyEvaluation.receive_message(node, "ego", message(1_000_000_000))
    assert node.num_recorded_samples == {"comfort": 1, "criticality": 0}
    AutonomyEvaluation.receive_message(node, "objects", message(1_020_000_000))
    assert node.num_recorded_samples == {"comfort": 1, "criticality": 1}
