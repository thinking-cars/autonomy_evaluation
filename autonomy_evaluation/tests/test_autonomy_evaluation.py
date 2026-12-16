# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the helpers of the autonomy_evaluation node.

The node itself drives the evaluation via the ``request_samples`` service of the dataset and is
covered by running it against a dataset. Tested here are the parsing of the samples to evaluate,
as an unparsable value stops the node, the topics the inputs of an evaluation are subscribed on,
the configuration of the evaluation by the ROS parameters named after it, the stamping of received
messages, the matching of the received input messages into the samples
to evaluate, which has to hold up when the dataset continues with a scene that was recorded before
the scene played before it, has to match topics of a simulation within a tolerance and must not wait
for an optional topic that is not published, the evaluation of a sample, which requests the next
samples unless others publish them, advancing the
evaluation until it finishes, which it also has to once the dataset node has shut down after its
last sample, finishing the evaluation on request, and the finalization of the results, which reports
the samples of an interrupted evaluation as incomplete.
"""

from __future__ import annotations

import array
from collections import deque
from functools import partial
from types import SimpleNamespace

import pytest
from autonomy_evaluation import autonomy_evaluation
from autonomy_evaluation.autonomy_evaluation import AutonomyEvaluation, parse_sample_ids, SampleSynchronizer
from autonomy_evaluation.evaluations import Aggregation, CONTEXT, EVALUATED, Evaluation, Input, Metric, MetricGroup
from autonomy_evaluation.utils.Lanelet2Map import Lanelet2Map
from std_srvs.srv import Trigger

_TOPICS = ["prediction", "label", "label_meta_info"]

# stamps of the last sample of a scene and of the first samples of the scene the dataset continues
# with, which the dataset recorded years earlier
_PREVIOUS_SCENE = (1537853053, 397270000)
_NEXT_SCENE = [(1531885320, 49418000), (1531885320, 548742000), (1531885321, 48634000)]


def _message(stamp: tuple[int, int]) -> SimpleNamespace:
    """Fake an input message stamped with the recording time of its sample."""
    return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=stamp[0], nanosec=stamp[1])))


def _synchronizer(
    queue_size: int = 10, topics=None, tolerance: float = 0.0, optional_topics=(), published_topics=None
) -> tuple[SampleSynchronizer, list]:
    """Create a synchronizer of the evaluation inputs next to the list of the messages of the samples it matched.

    Of the optional topics, those in ``published_topics`` (all by default) have a publisher.
    """
    matched_samples: list = []
    synchronizer = SampleSynchronizer(
        topics or _TOPICS,
        callback=lambda stamp, messages: matched_samples.append(tuple(messages.values())),
        queue_size=queue_size,
        tolerance=tolerance,
        optional_topics=optional_topics,
        expects_message=lambda topic: published_topics is None or topic in published_topics,
    )
    return synchronizer, matched_samples


def _publish_sample(synchronizer: SampleSynchronizer, stamp: tuple[int, int], topics=None) -> dict:
    """Add one message per given input (all of them by default), all stamped with the same time."""
    messages = {topic: _message(stamp) for topic in topics or _TOPICS}
    for topic, message in messages.items():
        synchronizer.add(topic, message, stamp)
    return messages


def _later(stamp: tuple[int, int], milliseconds: int) -> tuple[int, int]:
    """Shift a stamp by the given milliseconds."""
    nanoseconds = stamp[0] * 1_000_000_000 + stamp[1] + milliseconds * 1_000_000
    return divmod(nanoseconds, 1_000_000_000)


class TestParseSampleIds:
    """Tests parsing the 'sample_ids' parameter into the sample IDs to request."""

    def test_parses_comma_separated_ids(self):
        """Sample IDs are parsed in the given order."""
        assert parse_sample_ids("0,10,20") == [0, 10, 20]

    def test_parses_single_id(self):
        """A single ID is a valid request."""
        assert parse_sample_ids("7") == [7]

    def test_ignores_surrounding_whitespace(self):
        """Sample IDs separated by ', ' are parsed like IDs separated by ','."""
        assert parse_sample_ids(" 1, 2 ,3 ") == [1, 2, 3]

    @pytest.mark.parametrize("sample_ids", ["", " ", ","])
    def test_no_ids_evaluate_the_whole_dataset(self, sample_ids):
        """An empty value requests no specific samples, so the whole dataset is evaluated."""
        assert parse_sample_ids(sample_ids) == []

    @pytest.mark.parametrize("sample_ids", ["1;2", "first", "1.5", "1-2"])
    def test_rejects_values_that_are_no_ids(self, sample_ids):
        """A value that is no comma-separated list of IDs is rejected."""
        with pytest.raises(ValueError):
            parse_sample_ids(sample_ids)


class TestSampleSynchronizer:
    """Tests matching the messages of the evaluation inputs into the samples to evaluate."""

    def test_matches_the_messages_of_a_sample_in_input_order(self):
        """A sample is reported once every input has been received, in the order of the inputs."""
        synchronizer, matched_samples = _synchronizer()

        messages = _publish_sample(synchronizer, _NEXT_SCENE[0], topics=list(reversed(_TOPICS)))

        assert matched_samples == [tuple(messages[topic] for topic in _TOPICS)]
        assert not synchronizer.incomplete_samples

    def test_waits_for_the_missing_inputs_of_a_sample(self):
        """A sample of which an input is missing is not reported yet."""
        synchronizer, matched_samples = _synchronizer()

        _publish_sample(synchronizer, _NEXT_SCENE[0], topics=["label", "label_meta_info"])

        assert matched_samples == []

    def test_matches_samples_of_a_scene_recorded_before_the_previous_scene(self):
        """The dataset continues with an older scene, whose samples are matched all the same."""
        synchronizer, matched_samples = _synchronizer()

        _publish_sample(synchronizer, _PREVIOUS_SCENE)
        messages = _publish_sample(synchronizer, _NEXT_SCENE[0])

        assert len(matched_samples) == 2
        assert matched_samples[-1] == tuple(messages[topic] for topic in _TOPICS)

    def test_keeps_a_waiting_sample_older_than_a_matched_one(self):
        """A sample of a new, older scene is not dropped by a late sample of the previous scene."""
        synchronizer, matched_samples = _synchronizer()
        # the last sample of the previous scene still waits for the system under test, while the
        # first sample of the next scene, recorded years earlier, is published already
        pending = _publish_sample(synchronizer, _PREVIOUS_SCENE, topics=["label", "label_meta_info"])
        messages = _publish_sample(synchronizer, _NEXT_SCENE[0], topics=["label", "label_meta_info"])

        synchronizer.add("prediction", _message(_PREVIOUS_SCENE), _PREVIOUS_SCENE)
        synchronizer.add("prediction", _message(_NEXT_SCENE[0]), _NEXT_SCENE[0])

        assert len(matched_samples) == 2
        assert matched_samples[0][1:] == (pending["label"], pending["label_meta_info"])
        assert matched_samples[1][1:] == (messages["label"], messages["label_meta_info"])

    def test_gives_up_on_the_sample_waiting_the_longest(self):
        """Samples are dropped in the order they arrived, not by their stamp."""
        synchronizer, matched_samples = _synchronizer(queue_size=2)

        # a sample of the previous scene waits first, followed by two samples of the older scene
        for stamp in [_PREVIOUS_SCENE, *_NEXT_SCENE[:2]]:
            _publish_sample(synchronizer, stamp, topics=["label"])

        # the queue size is exceeded, so the sample that has been waiting the longest is given up
        # on, even though the samples kept for evaluation were recorded years before it
        assert list(synchronizer.incomplete_samples) == _NEXT_SCENE[:2]

        _publish_sample(synchronizer, _NEXT_SCENE[2], topics=["label"])

        assert list(synchronizer.incomplete_samples) == _NEXT_SCENE[1:]
        assert matched_samples == []

    def test_reports_the_stamp_of_the_first_input_and_the_messages_by_input(self):
        """The sample is identified by its message of the first input, whichever message arrived first."""
        reported: list = []
        synchronizer = SampleSynchronizer(
            ["trajectory", "objects"], callback=lambda stamp, messages: reported.append((stamp, messages)), tolerance=0.05
        )
        objects, trajectory = _message(_NEXT_SCENE[0]), _message(_later(_NEXT_SCENE[0], 20))

        synchronizer.add("objects", objects, _NEXT_SCENE[0])
        synchronizer.add("trajectory", trajectory, _later(_NEXT_SCENE[0], 20))

        assert reported == [(_later(_NEXT_SCENE[0], 20), {"trajectory": trajectory, "objects": objects})]

    def test_a_single_input_reports_every_message_as_a_sample(self):
        """An evaluation of a single topic evaluates each of its messages on its own."""
        synchronizer, matched_samples = _synchronizer(topics=["ego_data"])

        for stamp in _NEXT_SCENE:
            _publish_sample(synchronizer, stamp, topics=["ego_data"])

        assert len(matched_samples) == len(_NEXT_SCENE)

    def test_matches_messages_of_different_stamps_within_the_tolerance(self):
        """Topics a simulation publishes at slightly different times are matched within the tolerance."""
        for tolerance, num_matched_samples in [(0.0, 0), (0.05, 1)]:
            synchronizer, matched_samples = _synchronizer(topics=["ego_data", "objects"], tolerance=tolerance)

            _publish_sample(synchronizer, _NEXT_SCENE[0], topics=["ego_data"])
            _publish_sample(synchronizer, _later(_NEXT_SCENE[0], 30), topics=["objects"])

            assert len(matched_samples) == num_matched_samples

    def test_does_not_match_messages_beyond_the_tolerance(self):
        """Messages whose stamps differ by more than the tolerance belong to different samples."""
        synchronizer, matched_samples = _synchronizer(topics=["ego_data", "objects"], tolerance=0.05)

        _publish_sample(synchronizer, _NEXT_SCENE[0], topics=["ego_data"])
        _publish_sample(synchronizer, _later(_NEXT_SCENE[0], 60), topics=["objects"])

        assert matched_samples == []
        assert len(synchronizer.incomplete_samples) == 2

    def test_evaluates_a_sample_without_an_optional_input_that_is_not_published(self):
        """A dataset that publishes no meta information is evaluated without it."""
        synchronizer, matched_samples = _synchronizer(optional_topics=["label_meta_info"], published_topics=[])

        messages = _publish_sample(synchronizer, _NEXT_SCENE[0], topics=["prediction", "label"])

        assert matched_samples == [(messages["prediction"], messages["label"], None)]
        assert not synchronizer.incomplete_samples

    def test_waits_for_an_optional_input_that_is_published(self):
        """The meta information of a dataset that publishes it is evaluated with its sample."""
        synchronizer, matched_samples = _synchronizer(optional_topics=["label_meta_info"], published_topics=["label_meta_info"])

        messages = _publish_sample(synchronizer, _NEXT_SCENE[0], topics=["prediction", "label"])

        assert matched_samples == []

        meta_info = _message(_NEXT_SCENE[0])
        synchronizer.add("label_meta_info", meta_info, _NEXT_SCENE[0])

        assert matched_samples == [(messages["prediction"], messages["label"], meta_info)]

    def test_keeps_an_optional_message_received_before_the_required_ones(self):
        """Meta information published with the labels joins the sample once the prediction completes it."""
        synchronizer, matched_samples = _synchronizer(optional_topics=["label_meta_info"], published_topics=[])

        messages = _publish_sample(synchronizer, _NEXT_SCENE[0], topics=["label", "label_meta_info", "prediction"])

        assert matched_samples == [tuple(messages[topic] for topic in _TOPICS)]

    def test_optional_inputs_never_complete_a_sample_on_their_own(self):
        """A sample is only evaluated once all its required inputs have been received."""
        synchronizer, matched_samples = _synchronizer(optional_topics=["label_meta_info"], published_topics=[])

        _publish_sample(synchronizer, _NEXT_SCENE[0], topics=["label", "label_meta_info"])

        assert matched_samples == []

    def test_matches_the_closest_message_of_a_topic_published_at_a_higher_rate(self):
        """A message of a slower topic joins the message of a faster topic whose stamp is closest to its own."""
        synchronizer, matched_samples = _synchronizer(topics=["ego_data", "objects"], tolerance=0.05)
        ego_data = {
            offset: _publish_sample(synchronizer, _later(_NEXT_SCENE[0], offset), topics=["ego_data"])
            for offset in range(0, 100, 10)
        }

        objects = _publish_sample(synchronizer, _later(_NEXT_SCENE[0], 42), topics=["objects"])

        assert matched_samples == [(ego_data[40]["ego_data"], objects["objects"])]


class _FakeLogger:
    """Collect the messages the node logs instead of publishing them to ROS."""

    def __init__(self):
        """Start with an empty log."""
        self.messages: list = []

    def info(self, message: str, **kwargs) -> None:
        """Record a logged message, whatever its severity."""
        self.messages.append(message)

    debug = warn = error = fatal = info


class _FakeEvaluationHandler:
    """Stand in for the evaluation whose results the node aggregates and writes."""

    def __init__(self, name: str = "counting"):
        """Start without finalized or written results."""
        self.name = name
        self.finalized_complete = None
        self.written_results = None
        self.written_path = None

    def finalize(self, complete: bool = True) -> dict:
        """Report results that are marked the way the node asked for."""
        self.finalized_complete = complete
        return {"num_samples": 2, "num_scenes": 1, "complete": complete, "metrics": {}}

    def save_results(self, output_path: str, results: dict = None) -> str:
        """Keep the results instead of writing them to a file."""
        self.written_results = results
        self.written_path = output_path
        return output_path


class _RecordingEvaluationHandler:
    """Stand in for the evaluation that records the samples the node evaluates."""

    def __init__(self, name: str = "evaluation", inputs: tuple = tuple(_TOPICS)):
        """Start without recorded samples, reading the given inputs."""
        self.name = name
        self.inputs = list(inputs)
        self.recorded_samples: list = []

    def record_sample(self, sample_id: str, stamp: float = None, **messages) -> dict:
        """Record a sample the way the evaluation stores it, still without a scene."""
        entry = {"sample_id": sample_id, "scene_id": None, "stamp": stamp, "metrics": {}}
        self.recorded_samples.append(entry)
        self.recorded_messages = messages
        return entry


def _evaluating_node(requests_samples: bool, handlers: list = None) -> SimpleNamespace:
    """Stub the node state that evaluating a sample reads, counting the attempts to continue the evaluation."""
    handlers = handlers or [_RecordingEvaluationHandler()]
    node = SimpleNamespace(
        requests_samples=requests_samples,
        evaluation_handlers=handlers,
        evaluation_inputs={handler.name: handler.inputs for handler in handlers},
        num_evaluated_samples=0,
        num_recorded_samples={handler.name: 0 for handler in handlers},
        num_skipped_samples={handler.name: 0 for handler in handlers},
        skip_reasons={handler.name: {} for handler in handlers},
        evaluation_input_definitions={},
        evaluation_synchronizers={},
        sample_info_matcher=None,
        scenes_awaiting_sample=deque(),
        samples_awaiting_scene=deque(),
        samples_of_current_scene=[],
        latest_messages={},
        evaluation_timeout=60.0,
        evaluation_deadline=None,
        results_path="",
        visualization_publishers={},
        num_advances=0,
        static_messages=lambda: {},
        get_logger=lambda logger=_FakeLogger(): logger,
    )
    node.advance_evaluation = lambda: setattr(node, "num_advances", node.num_advances + 1)
    node.skip_sample = partial(AutonomyEvaluation.skip_sample, node)
    node.drop_sample = partial(AutonomyEvaluation.drop_sample, node)
    return node


def _failing(**_):
    """Record no sample, like an evaluation without the transform between the frames of the sample."""
    raise ValueError("no transform from 'odom' to 'map'")


def _sample_messages(stamp: tuple[int, int]) -> dict:
    """Fake the synchronized input messages of one sample, by input name."""
    return {topic: _message(stamp) for topic in _TOPICS}


class TestEvaluateSample:
    """Tests evaluating a sample with the samples requested from the dataset or published by others."""

    def test_passes_the_messages_by_input_name_and_identifies_the_sample_by_its_stamp(self):
        """The evaluation receives each message by the name of its input."""
        node = _evaluating_node(requests_samples=True)
        messages = _sample_messages(_NEXT_SCENE[0])

        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[0], messages)

        assert node.evaluation_handlers[0].recorded_messages == messages
        assert node.evaluation_handlers[0].recorded_samples[0]["sample_id"] == "1531885320.049418000"

    def test_passes_the_static_inputs_with_every_sample(self):
        """Context that holds for many samples, e.g. the map of the current scene, joins the messages of each sample."""
        node = _evaluating_node(requests_samples=True, handlers=[_RecordingEvaluationHandler(inputs=(*_TOPICS, "map"))])
        node.static_messages = lambda: {"map": "map of the scene"}

        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[0], _sample_messages(_NEXT_SCENE[0]))

        assert node.evaluation_handlers[0].recorded_messages["map"] == "map of the scene"

    def test_passes_the_latest_message_of_inputs_not_matched_by_their_stamps(self):
        """A route planned independently of the samples joins every sample with its latest message."""
        node = _evaluating_node(requests_samples=False, handlers=[_RecordingEvaluationHandler(inputs=(*_TOPICS, "route"))])
        node.latest_messages = {"route": None}

        AutonomyEvaluation.receive_latest_message(node, "route", "first route")
        AutonomyEvaluation.receive_latest_message(node, "route", "replanned route")
        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[0], _sample_messages(_NEXT_SCENE[0]))

        assert node.evaluation_handlers[0].recorded_messages["route"] == "replanned route"

    def test_passes_the_stamp_of_the_sample_in_seconds(self):
        """Metrics that depend on the time between samples, e.g. a jerk, read the stamp of each sample."""
        node = _evaluating_node(requests_samples=True)

        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[0], _sample_messages(_NEXT_SCENE[0]))

        assert node.evaluation_handlers[0].recorded_samples[0]["stamp"] == pytest.approx(1531885320.049418, abs=1e-6)

    def test_evaluation_requests_the_next_samples_after_evaluating_one(self):
        """With the dataset as sample source, the evaluation continues with the next samples on its own."""
        node = _evaluating_node(requests_samples=True)

        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[0], _sample_messages(_NEXT_SCENE[0]))

        assert node.num_advances == 1
        # the dataset reports the scene of the sample with the response to the request
        assert list(node.samples_awaiting_scene) == [node.evaluation_handlers[0].recorded_samples]

    def test_sample_that_cannot_be_evaluated_is_skipped(self):
        """A sample without the transform between its frames, e.g. right after a simulation started, is left out."""
        node = _evaluating_node(requests_samples=False)

        node.evaluation_handlers[0].record_sample = _failing
        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[0], _sample_messages(_NEXT_SCENE[0]))

        assert (node.num_evaluated_samples, node.num_skipped_samples) == (0, {"evaluation": 1})
        assert "no transform from 'odom' to 'map'" in node.get_logger().messages[-1]

    def test_skipped_sample_of_the_dataset_drops_its_scene(self):
        """The scene of a skipped sample must not be attributed to the next sample."""
        node = _evaluating_node(requests_samples=True)
        node.scenes_awaiting_sample.extend(["scene_a", "scene_b"])
        record_sample = node.evaluation_handlers[0].record_sample

        node.evaluation_handlers[0].record_sample = _failing
        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[0], _sample_messages(_NEXT_SCENE[0]))
        node.evaluation_handlers[0].record_sample = record_sample
        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[1], _sample_messages(_NEXT_SCENE[1]))

        assert node.evaluation_handlers[0].recorded_samples[0]["scene_id"] == "scene_b"
        assert node.num_advances == 2

    def test_external_sample_source_leaves_publishing_samples_to_others(self):
        """With an external sample source, samples are evaluated as they arrive, without requesting further ones."""
        node = _evaluating_node(requests_samples=False)

        for stamp in _NEXT_SCENE:
            AutonomyEvaluation.evaluate_sample(node, stamp, _sample_messages(stamp))

        assert node.num_evaluated_samples == len(_NEXT_SCENE)
        assert node.num_advances == 0
        # the scenes are only reported to whoever published the samples, so no sample waits for one
        assert not node.samples_awaiting_scene
        # but the samples belong to the current scene, until whoever publishes them starts the next one
        assert node.samples_of_current_scene == [[entry] for entry in node.evaluation_handlers[0].recorded_samples]


class TestEvaluateSampleBySeveralEvaluations:
    """Tests evaluating each sample by all evaluations of the node, e.g. those of an area."""

    def _node(self, requests_samples: bool = True) -> SimpleNamespace:
        """Stub a node running an evaluation of the prediction and the label, and one of the label and its meta information."""
        return _evaluating_node(
            requests_samples,
            handlers=[
                _RecordingEvaluationHandler("detection", inputs=("prediction", "label")),
                _RecordingEvaluationHandler("labels", inputs=("label", "label_meta_info")),
            ],
        )

    def test_passes_each_evaluation_the_messages_of_its_inputs(self):
        """Every evaluation records the sample, from the messages of the inputs it reads only."""
        node = self._node()
        messages = _sample_messages(_NEXT_SCENE[0])

        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[0], messages)

        detection, labels = node.evaluation_handlers
        assert detection.recorded_messages == {"prediction": messages["prediction"], "label": messages["label"]}
        assert labels.recorded_messages == {"label": messages["label"], "label_meta_info": messages["label_meta_info"]}
        assert node.num_evaluated_samples == 1
        assert node.num_recorded_samples == {"detection": 1, "labels": 1}

    def test_attributes_the_scene_of_the_dataset_to_the_entries_of_all_evaluations(self):
        """Each evaluation aggregates the samples of the scene the dataset published them from."""
        node = self._node()
        node.scenes_awaiting_sample.append("scene_a")

        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[0], _sample_messages(_NEXT_SCENE[0]))
        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[1], _sample_messages(_NEXT_SCENE[1]))
        AutonomyEvaluation.assign_scenes(node, ["scene_b"])

        for handler in node.evaluation_handlers:
            assert [entry["scene_id"] for entry in handler.recorded_samples] == ["scene_a", "scene_b"]

    def test_evaluation_that_cannot_evaluate_a_sample_leaves_it_to_the_others(self):
        """A sample one evaluation cannot evaluate is still evaluated by the others, and keeps its scene."""
        node = self._node()
        node.scenes_awaiting_sample.append("scene_a")
        detection, labels = node.evaluation_handlers

        detection.record_sample = _failing
        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[0], _sample_messages(_NEXT_SCENE[0]))

        assert node.num_evaluated_samples == 1
        assert node.num_skipped_samples == {"detection": 1, "labels": 0}
        assert node.num_recorded_samples == {"detection": 0, "labels": 1}
        assert labels.recorded_samples[0]["scene_id"] == "scene_a"
        assert any("Evaluation 'detection' skips sample" in message for message in node.get_logger().messages)

    def test_sample_no_evaluation_can_evaluate_drops_its_scene(self):
        """A sample left out by all evaluations is dropped together with its scene."""
        node = self._node()
        node.scenes_awaiting_sample.extend(["scene_a", "scene_b"])
        for handler in node.evaluation_handlers:
            handler.record_sample = _failing

        AutonomyEvaluation.evaluate_sample(node, _NEXT_SCENE[0], _sample_messages(_NEXT_SCENE[0]))

        assert node.num_evaluated_samples == 0
        assert list(node.scenes_awaiting_sample) == ["scene_b"]


class _FakeRequestClient:
    """Stand in for the client of the sample request service of the dataset."""

    def __init__(self, ready: bool):
        """Start with the service available or not."""
        self.ready = ready
        self.removed_requests: list = []

    def service_is_ready(self) -> bool:
        """Report whether the dataset node offers the service."""
        return self.ready

    def remove_pending_request(self, future) -> None:
        """Record a request that is given up on."""
        self.removed_requests.append(future)


def _advancing_node(service_ready: bool, dataset_available: bool = True, publishing_finished: bool = False):
    """Stub the node state that advancing the evaluation reads, recording what the evaluation does next."""
    node = SimpleNamespace(
        evaluation_finished=False,
        pending_request=None,
        publishing_finished=publishing_finished,
        dataset_available=dataset_available,
        dataset_unavailable_since=None,
        sample_request_client=_FakeRequestClient(ready=service_ready),
        sample_request_service="/datasets/request_samples",
        sample_info_subscription=None,
        actions=[],
        get_logger=lambda logger=_FakeLogger(): logger,
    )
    node.track_dataset_availability = lambda: AutonomyEvaluation.track_dataset_availability(node)
    node.awaiting_evaluations = lambda: False
    node.request_samples = lambda: node.actions.append("request")
    node.finalize_evaluation = lambda: node.actions.append("finalize")
    node.shutdown = lambda: node.actions.append("shutdown")
    return node


class TestAdvanceEvaluation:
    """Tests requesting further samples and finishing the evaluation, with and without the dataset node."""

    @pytest.fixture
    def clock(self, monkeypatch) -> list:
        """Control the steady clock the node measures how long the dataset has been gone with."""
        now = [100.0]
        monkeypatch.setattr(autonomy_evaluation.time, "monotonic", lambda: now[0])
        return now

    def test_requests_samples_while_the_dataset_is_available(self):
        """The next samples are requested as soon as the previous ones have been evaluated."""
        node = _advancing_node(service_ready=True, dataset_available=False)

        AutonomyEvaluation.advance_evaluation(node)

        assert node.actions == ["request"]
        assert node.dataset_available

    def test_waits_for_a_dataset_that_has_not_started_yet(self, clock):
        """A dataset node that never offered its service is waited for, however long it takes."""
        node = _advancing_node(service_ready=False, dataset_available=False)

        clock[0] += 3600.0
        AutonomyEvaluation.advance_evaluation(node)

        assert node.actions == []
        assert not node.publishing_finished

    def test_finishes_after_the_dataset_reported_its_end_and_shut_down(self):
        """The service is only needed to request samples, not to finish once publishing has ended."""
        node = _advancing_node(service_ready=False, publishing_finished=True)

        AutonomyEvaluation.advance_evaluation(node)

        assert node.actions == ["finalize", "shutdown"]

    def test_finishes_once_the_dataset_shut_down_after_its_last_sample(self, clock):
        """A dataset gone for longer than the grace period publishes no further samples."""
        node = _advancing_node(service_ready=False)

        AutonomyEvaluation.advance_evaluation(node)
        clock[0] += autonomy_evaluation._DATASET_SHUTDOWN_GRACE_PERIOD_S / 2
        AutonomyEvaluation.advance_evaluation(node)

        # within the grace period, a response the dataset sent before shutting down may still arrive
        assert node.actions == []

        clock[0] += autonomy_evaluation._DATASET_SHUTDOWN_GRACE_PERIOD_S
        AutonomyEvaluation.advance_evaluation(node)

        assert node.actions == ["finalize", "shutdown"]

    def test_continues_with_a_dataset_that_is_back_within_the_grace_period(self, clock):
        """A service that is briefly unavailable does not end the evaluation."""
        node = _advancing_node(service_ready=False)
        AutonomyEvaluation.advance_evaluation(node)
        clock[0] += autonomy_evaluation._DATASET_SHUTDOWN_GRACE_PERIOD_S / 2

        node.sample_request_client.ready = True
        AutonomyEvaluation.advance_evaluation(node)
        clock[0] += autonomy_evaluation._DATASET_SHUTDOWN_GRACE_PERIOD_S
        AutonomyEvaluation.advance_evaluation(node)

        assert node.actions == ["request", "request"]
        assert not node.publishing_finished

    def test_gives_up_on_a_request_the_shut_down_dataset_did_not_answer(self, clock):
        """A request pending when the dataset shut down would never be answered."""
        node = _advancing_node(service_ready=False)
        request = node.pending_request = object()

        AutonomyEvaluation.advance_evaluation(node)
        clock[0] += 2 * autonomy_evaluation._DATASET_SHUTDOWN_GRACE_PERIOD_S
        AutonomyEvaluation.advance_evaluation(node)

        assert node.sample_request_client.removed_requests == [request]
        assert node.pending_request is None
        assert node.actions == ["finalize", "shutdown"]


class _Distance(Metric):
    """Metric with a list and a floating-point entry in its configuration."""

    NAME = "distance"

    def inputs(self) -> dict:
        """Read the objects."""
        return {"objects": Input(object, EVALUATED)}

    def default_config(self) -> dict:
        """Configure thresholds and a scale."""
        return {"thresholds": [0.5, 1.0], "scale": 1.0}

    def aggregate(self, aggregation: Aggregation) -> dict:
        """Report no value, as only the configuration is tested."""
        return {"_value_": None}


class _Speed(_Distance):
    """Metric of a group, configured like the distance."""

    NAME = "speed"


class _ConfigurableEvaluation(Evaluation):
    """Evaluation of a configurable metric and a group of another one."""

    def __init__(self):
        """Name the evaluation."""
        super().__init__(name="configurable")

    def metrics(self):
        """Compose the evaluation of the distance and a group holding the speed."""
        return [_Distance(), MetricGroup("dynamics", [_Speed()])]


class TestConfigureEvaluation:
    """Tests configuring the evaluation by the ROS parameters named after it."""

    @staticmethod
    def _node(parameters: dict) -> SimpleNamespace:
        """Stub a node started with the given parameter values, recording the parameters it declares."""
        node = SimpleNamespace(declared={}, sync_tolerance=0.0, get_logger=lambda logger=_FakeLogger(): logger)

        def declare_parameter(name, default, descriptor):
            node.declared[name] = descriptor
            return SimpleNamespace(value=parameters.get(name, default))

        node.declare_parameter = declare_parameter
        return node

    def test_declares_a_read_only_parameter_per_entry_named_after_the_evaluation(self):
        """Each entry of the configuration, nested ones joined by '.', is a parameter of the node."""
        node = self._node({})

        AutonomyEvaluation.configure_evaluation(node, _ConfigurableEvaluation())

        assert sorted(node.declared) == [
            "configurable.distance.scale",
            "configurable.distance.thresholds",
            "configurable.dynamics.speed.scale",
            "configurable.dynamics.speed.thresholds",
            "configurable.limits",
            "configurable.max_jump_speed",
            "configurable.max_sample_interval",
            "configurable.max_skew",
            "configurable.metrics",
            "configurable.warm_up",
        ]
        assert all(descriptor.read_only and descriptor.dynamic_typing for descriptor in node.declared.values())

    def test_configures_the_evaluation_by_its_parameters(self):
        """Parameter values reach the metrics, array parameters and integers for floating-point entries included."""
        evaluation = _ConfigurableEvaluation()
        node = self._node(
            {
                "configurable.metrics": ["dynamics"],
                "configurable.dynamics.speed.scale": 2,
                "configurable.dynamics.speed.thresholds": array.array("d", [3.0]),
            }
        )

        AutonomyEvaluation.configure_evaluation(node, evaluation)

        assert list(evaluation.selected_metrics()) == ["dynamics.speed"]
        assert evaluation.available_metrics()["dynamics.speed"].config == {"thresholds": [3.0], "scale": 2.0}

    def test_rejects_a_parameter_of_the_wrong_type(self):
        """A value the evaluation cannot use stops the node with the reason."""
        with pytest.raises(ValueError, match="'distance.scale' to be of type float"):
            AutonomyEvaluation.configure_evaluation(self._node({"configurable.distance.scale": "far"}), _ConfigurableEvaluation())


class TestStaticInputs:
    """Tests providing the static inputs of an evaluation, i.e. the Lanelet2 map of the current scene."""

    @staticmethod
    def _node(map_server: str) -> SimpleNamespace:
        """Stub the node state that setting up the static inputs reads."""
        return SimpleNamespace(map_server=map_server, get_logger=lambda logger=_FakeLogger(): logger)

    def test_optional_map_without_map_server_is_none(self):
        """Without map server, a metric that can do without map is evaluated without it."""
        node = self._node(map_server="")

        AutonomyEvaluation.setup_static_inputs(node, {"map": Input(Lanelet2Map, CONTEXT, optional=True, static=True)})

        assert node.map_client is None
        assert node.static_input_sources == {}
        assert AutonomyEvaluation.static_messages(node) == {"map": None}

    def test_required_map_is_unavailable_without_stopping_other_evaluations(self):
        """Per-evaluation input validation skips the map-dependent evaluation only."""
        node = self._node(map_server="")
        AutonomyEvaluation.setup_static_inputs(node, {"map": Input(Lanelet2Map, CONTEXT, static=True)})
        assert AutonomyEvaluation.static_messages(node) == {"map": None}

    def test_rejects_a_static_input_the_node_cannot_provide(self):
        """The node provides maps only."""
        with pytest.raises(SystemExit):
            AutonomyEvaluation.setup_static_inputs(
                self._node(map_server="/datasets"), {"route": Input(object, CONTEXT, static=True)}
            )

    def test_passes_the_map_of_the_map_client(self, monkeypatch):
        """The map the client received from the map server is passed with every sample."""

        class _FakeClient:
            def __init__(self, node, server):
                self.server, self.map = server, "map of the scene"

        monkeypatch.setattr(autonomy_evaluation, "Lanelet2MapClient", _FakeClient)
        node = self._node(map_server="/datasets")

        AutonomyEvaluation.setup_static_inputs(node, {"map": Input(Lanelet2Map, CONTEXT, optional=True, static=True)})

        assert node.static_input_sources == {"map": "parameters of /datasets"}
        assert AutonomyEvaluation.static_messages(node) == {"map": "map of the scene"}


class TestReceiveMessage:
    """Tests stamping the received messages before they are matched into samples."""

    @staticmethod
    def _receiving_node(now: tuple[int, int]) -> tuple[SimpleNamespace, list]:
        """Stub the node state that receiving a message reads, collecting the stamped messages."""
        received: list = []
        node = SimpleNamespace(
            message_synchronizer=SimpleNamespace(add=lambda name, message, stamp: received.append((name, message, stamp))),
            evaluation_synchronizers={},
            sample_info_matcher=None,
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(seconds_nanoseconds=lambda: now)),
        )
        return node, received

    def test_stamps_a_message_with_its_header_stamp(self):
        """A message is matched by the stamp its publisher gave it."""
        node, received = self._receiving_node(now=_PREVIOUS_SCENE)
        message = _message(_NEXT_SCENE[0])

        AutonomyEvaluation.receive_message(node, "prediction", message)

        assert received == [("prediction", message, _NEXT_SCENE[0])]

    def test_stamps_a_message_without_header_on_reception(self):
        """A message without header, e.g. a std_msgs/Bool, is stamped with the time it is received at."""
        node, received = self._receiving_node(now=_PREVIOUS_SCENE)
        message = SimpleNamespace(data=True)

        AutonomyEvaluation.receive_message(node, "collision", message)

        assert received == [("collision", message, _PREVIOUS_SCENE)]


class TestInputTopic:
    """Tests the topics the inputs of an evaluation are subscribed on."""

    _DERIVED_TOPICS = {"label_meta_info": ("label", "/meta_info")}

    @staticmethod
    def _node(remappings: dict) -> SimpleNamespace:
        """Stub the topic resolution of a node started with the given remappings of its relative names."""

        def resolve_topic_name(topic: str, only_expand: bool = False) -> str:
            return f"/{topic}" if only_expand or topic not in remappings else remappings[topic]

        return SimpleNamespace(resolve_topic_name=resolve_topic_name)

    def test_subscribes_an_input_on_its_name(self):
        """An input is subscribed on its node-relative name, which remappings redirect."""
        node = self._node({"label": "/object_list/lidar_01"})

        assert AutonomyEvaluation.input_topic(node, "label", self._DERIVED_TOPICS) == "label"

    def test_derived_input_follows_the_topic_of_its_source(self):
        """Meta information is subscribed next to the remapped topic of the object list it belongs to."""
        node = self._node({"label": "/object_list/lidar_01"})

        topic = AutonomyEvaluation.input_topic(node, "label_meta_info", self._DERIVED_TOPICS)

        assert topic == "/object_list/lidar_01/meta_info"

    def test_remapped_derived_input_keeps_its_own_topic(self):
        """A derived input that is remapped itself is subscribed where it is remapped to."""
        node = self._node({"label": "/object_list/lidar_01", "label_meta_info": "/meta_info"})

        assert AutonomyEvaluation.input_topic(node, "label_meta_info", self._DERIVED_TOPICS) == "label_meta_info"


class TestIsPublished:
    """Tests deciding whether a sample waits for the message of an optional input."""

    @staticmethod
    def _node(publishers: dict) -> SimpleNamespace:
        """Stub a node whose subscribed topics have the given numbers of publishers."""
        return SimpleNamespace(
            data_subscriptions={"label_meta_info": SimpleNamespace(topic_name="/object_list/lidar_01/meta_info")},
            count_publishers=lambda topic: publishers.get(topic, 0),
            unpublished_optional_topics=set(),
            get_logger=lambda logger=_FakeLogger(): logger,
        )

    def test_waits_for_an_optional_input_that_has_a_publisher(self):
        """The meta information of a dataset that publishes it is awaited."""
        node = self._node({"/object_list/lidar_01/meta_info": 1})

        assert AutonomyEvaluation.is_published(node, "label_meta_info") is True

    def test_logs_once_that_an_optional_input_is_not_published(self):
        """Evaluating without an unpublished optional input is reported once, not for every sample."""
        node = self._node({})

        assert AutonomyEvaluation.is_published(node, "label_meta_info") is False
        assert AutonomyEvaluation.is_published(node, "label_meta_info") is False
        assert len(node.get_logger().messages) == 1
        assert "label_meta_info" in node.get_logger().messages[0]


def _node(
    num_evaluated_samples: int = 2, results_path: str = "/results/evaluation.json", handlers: list = None
) -> SimpleNamespace:
    """Stub the node state that finalizing the evaluations reads, without initializing ROS."""
    handlers = handlers or [_FakeEvaluationHandler()]
    node = SimpleNamespace(
        evaluation="counting",
        evaluation_finished=False,
        evaluation_handlers=handlers,
        num_evaluated_samples=num_evaluated_samples,
        num_recorded_samples={handler.name: num_evaluated_samples for handler in handlers},
        results_path=results_path,
        request_timer=SimpleNamespace(cancel=lambda: None),
        separates_scenes=False,
        num_skipped_samples={handler.name: 0 for handler in handlers},
        skip_reasons={handler.name: {} for handler in handlers},
        get_logger=lambda logger=_FakeLogger(): logger,
    )
    node.report_results = partial(AutonomyEvaluation.report_results, node)
    return node


class TestFinalizeEvaluation:
    """Tests reporting the results of an evaluation that ran to its end or was interrupted."""

    def test_finished_evaluation_writes_complete_results(self):
        """An evaluation that evaluated all its samples reports complete results."""
        node = _node()

        AutonomyEvaluation.finalize_evaluation(node)

        assert node.evaluation_handlers[0].finalized_complete is True
        assert node.evaluation_handlers[0].written_results["complete"] is True

    def test_interrupted_evaluation_writes_incomplete_results(self):
        """An evaluation stopped before its last sample, e.g. with Ctrl-C, still writes its results."""
        node = _node()

        AutonomyEvaluation.finalize_evaluation(node, complete=False)

        assert node.evaluation_handlers[0].finalized_complete is False
        assert node.evaluation_handlers[0].written_results["complete"] is False

    def test_finished_evaluation_is_not_finalized_again_on_shutdown(self):
        """Shutting down after the last sample must not overwrite the results with incomplete ones."""
        node = _node()
        AutonomyEvaluation.finalize_evaluation(node)

        AutonomyEvaluation.finalize_evaluation(node, complete=False)

        assert node.evaluation_handlers[0].finalized_complete is True
        assert node.evaluation_handlers[0].written_results["complete"] is True

    def test_manual_playback_writes_its_results_when_stopped(self):
        """With manual playback, which runs no request timer, the results are written once the node is stopped."""
        node = _node()
        node.request_timer = None

        AutonomyEvaluation.finalize_evaluation(node, complete=False)

        assert node.evaluation_handlers[0].written_results["complete"] is False

    def test_interrupted_evaluation_without_samples_writes_nothing(self):
        """An evaluation interrupted before its first sample has no results to write."""
        node = _node(num_evaluated_samples=0)

        AutonomyEvaluation.finalize_evaluation(node, complete=False)

        assert node.evaluation_handlers[0].written_results is None

    def test_logs_whether_the_metrics_passed_their_limits(self):
        """With limits configured, the verdict over all samples is logged."""
        node = _node()
        verdict = {"passed": False, "num_passed": 1, "num_failed": 1, "checks": [{}, {}]}
        finalize = node.evaluation_handlers[0].finalize
        node.evaluation_handlers[0].finalize = lambda complete=True: {**finalize(complete), "limits": verdict}

        AutonomyEvaluation.finalize_evaluation(node)

        assert "Evaluation 'counting' failed its limits: 1 of 2 limit(s) passed, 1 failed" in node.get_logger().messages

    def test_results_are_only_logged_without_a_results_path(self):
        """Without 'results_path' the interrupted results are logged instead of written."""
        node = _node(results_path="")

        AutonomyEvaluation.finalize_evaluation(node, complete=False)

        assert node.evaluation_handlers[0].finalized_complete is False
        assert node.evaluation_handlers[0].written_results is None

    def test_writes_the_results_of_each_evaluation_to_a_file_of_its_own(self):
        """The name of each evaluation replaces the placeholder in 'results_path'."""
        node = _node(
            results_path="/results/{evaluation}.json",
            handlers=[_FakeEvaluationHandler("criticality"), _FakeEvaluationHandler("comfort")],
        )

        AutonomyEvaluation.finalize_evaluation(node)

        assert [handler.written_path for handler in node.evaluation_handlers] == [
            "/results/criticality.json",
            "/results/comfort.json",
        ]

    def test_evaluation_without_samples_writes_nothing_while_the_others_do(self):
        """An evaluation that could evaluate no sample has no results, the other evaluations still write theirs."""
        node = _node(
            results_path="/results/{evaluation}.json", handlers=[_FakeEvaluationHandler("a"), _FakeEvaluationHandler("b")]
        )
        node.num_recorded_samples["a"] = 0

        AutonomyEvaluation.finalize_evaluation(node)

        assert [handler.written_path for handler in node.evaluation_handlers] == [None, "/results/b.json"]
        assert "Evaluation 'a' evaluated no sample, no metrics are aggregated" in node.get_logger().messages


class TestCheckResultsPath:
    """Tests that each evaluation writes its results to a file of its own."""

    @pytest.mark.parametrize(
        "results_path, names",
        [
            ("/results/evaluation.json", ["criticality"]),
            ("/results/{evaluation}.json", ["criticality"]),
            ("/results/{evaluation}.json", ["criticality", "comfort"]),
            ("", ["criticality", "comfort"]),
        ],
    )
    def test_accepts_a_file_per_evaluation(self, results_path, names):
        """A single evaluation writes to any path, several need the placeholder, and without path results are logged."""
        AutonomyEvaluation.check_results_path(results_path, [SimpleNamespace(name=name) for name in names])

    def test_rejects_several_evaluations_writing_to_the_same_file(self):
        """Several evaluations cannot share a file without the placeholder of their name."""
        with pytest.raises(ValueError, match="'{evaluation}'"):
            AutonomyEvaluation.check_results_path(
                "/results/driving_behavior.json", [SimpleNamespace(name="a"), SimpleNamespace(name="b")]
            )


class TestVisualizationOutputs:
    """Tests collecting the outputs the evaluations of the node publish their visualization on."""

    def test_collects_the_outputs_of_all_evaluations(self):
        """Each evaluation publishes its outputs next to those of the others."""
        evaluations = [
            SimpleNamespace(visualization_outputs=lambda: {"matches": int}),
            SimpleNamespace(visualization_outputs=lambda: {"lead_vehicle": float}),
        ]

        assert AutonomyEvaluation.visualization_outputs(evaluations) == {"matches": int, "lead_vehicle": float}

    def test_rejects_two_evaluations_publishing_the_same_output(self):
        """Two outputs of the same name would publish on the same topic."""
        evaluations = [SimpleNamespace(visualization_outputs=lambda: {"matches": int})] * 2

        with pytest.raises(ValueError, match="'matches' twice"):
            AutonomyEvaluation.visualization_outputs(evaluations)


def _finishing_node(requests_samples: bool, publishing_finished: bool = False) -> SimpleNamespace:
    """Stub the node state that finishing the evaluation on request reads, recording what it does."""
    node = SimpleNamespace(
        evaluation="counting",
        evaluation_finished=False,
        requests_samples=requests_samples,
        publishing_finished=publishing_finished,
        num_evaluated_samples=3,
        results_path="/results/evaluation.json",
        finalized=[],
        timers=[],
        shutdown=lambda: None,
        get_logger=lambda logger=_FakeLogger(): logger,
    )

    def finalize_evaluation(complete: bool = True):
        node.finalized.append(complete)
        node.evaluation_finished = True

    node.finalize_evaluation = finalize_evaluation
    node.create_timer = lambda period, callback, clock=None: node.timers.append((period, callback))
    return node


class TestFinish:
    """Tests finishing the evaluation on request, e.g. by a closed-loop simulation at the end of its scenario."""

    def test_external_sample_source_finishes_with_complete_results(self):
        """Only whoever publishes the samples knows that the last one was published, so its results are complete."""
        node = _finishing_node(requests_samples=False)

        response = AutonomyEvaluation.finish_callback(node, Trigger.Request(), Trigger.Response())

        assert response.success
        assert "complete results written to '/results/evaluation.json'" in response.message
        assert node.finalized == [True]

    def test_shuts_down_once_the_response_was_sent(self):
        """The node shuts down after a delay, so that the response still reaches the client."""
        node = _finishing_node(requests_samples=False)

        AutonomyEvaluation.finish_callback(node, Trigger.Request(), Trigger.Response())

        assert node.timers == [(autonomy_evaluation._FINISH_SHUTDOWN_DELAY_S, node.shutdown)]

    def test_finishing_before_the_last_sample_of_the_dataset_leaves_the_results_incomplete(self):
        """Samples the dataset has not published yet are left unevaluated."""
        node = _finishing_node(requests_samples=True)

        response = AutonomyEvaluation.finish_callback(node, Trigger.Request(), Trigger.Response())

        assert response.success
        assert "incomplete results" in response.message
        assert node.finalized == [False]

    def test_finishing_after_the_last_sample_of_the_dataset_completes_the_results(self):
        """Once the dataset has published its last sample, finishing reports complete results."""
        node = _finishing_node(requests_samples=True, publishing_finished=True)

        AutonomyEvaluation.finish_callback(node, Trigger.Request(), Trigger.Response())

        assert node.finalized == [True]

    def test_rejects_finishing_a_finished_evaluation(self):
        """A finished evaluation has reported its results already and is not finalized again."""
        node = _finishing_node(requests_samples=False)
        node.evaluation_finished = True

        response = AutonomyEvaluation.finish_callback(node, Trigger.Request(), Trigger.Response())

        assert not response.success
        assert node.finalized == []
        assert node.timers == []


def _scene_separating_node(requests_samples: bool = False) -> SimpleNamespace:
    """Stub the node state that starting the next scene on request reads, with an external sample source by default."""
    node = SimpleNamespace(
        evaluation="counting",
        evaluation_finished=False,
        requests_samples=requests_samples,
        separates_scenes=False,
        samples_of_current_scene=[],
        num_separated_scenes=0,
        latest_messages={},
        get_logger=lambda logger=_FakeLogger(): logger,
    )
    node.end_scene = partial(AutonomyEvaluation.end_scene, node)
    return node


def _evaluated_samples(node: SimpleNamespace, num_samples: int) -> list:
    """Evaluate the given number of samples by one evaluation in the current scene of the node, still without a scene."""
    entries = [{"sample_id": str(index), "scene_id": None, "stamp": float(index), "metrics": {}} for index in range(num_samples)]
    node.samples_of_current_scene.extend([entry] for entry in entries)
    return entries


class TestShutdownCompletes:
    """Tests deciding whether the results written when the node is stopped are complete."""

    @pytest.mark.parametrize(
        "requests_samples, shutdown_completes, complete",
        [(False, True, True), (False, False, False), (True, True, False), (True, False, False)],
    )
    def test_only_an_external_evaluation_may_complete_on_shutdown(self, requests_samples, shutdown_completes, complete):
        """An orchestration stopping a simulation and its evaluation at the end of a scenario completes the results."""
        node = SimpleNamespace(requests_samples=requests_samples, shutdown_completes=shutdown_completes)

        assert AutonomyEvaluation.completes_on_shutdown(node) is complete


class TestNextScene:
    """Tests separating the samples published by others into scenes, e.g. the scenarios of a closed-loop simulation."""

    def test_samples_before_the_call_form_the_first_scene(self):
        """A simulation calling the service after every scenario ends its first scenario with the first call."""
        node = _scene_separating_node()
        first = _evaluated_samples(node, 3)

        response = AutonomyEvaluation.next_scene_callback(node, Trigger.Request(), Trigger.Response())

        assert response.success
        assert "'scene_1' ended after 3 evaluated sample(s)" in response.message
        assert [entry["scene_id"] for entry in first] == ["scene_1"] * 3
        assert node.samples_of_current_scene == []

    def test_call_before_the_first_sample_starts_the_first_scene(self):
        """A simulation calling the service before every scenario starts its first scenario with the first call."""
        node = _scene_separating_node()

        response = AutonomyEvaluation.next_scene_callback(node, Trigger.Request(), Trigger.Response())
        first = _evaluated_samples(node, 2)
        AutonomyEvaluation.next_scene_callback(node, Trigger.Request(), Trigger.Response())

        assert response.success
        assert "No sample was evaluated" in response.message
        assert [entry["scene_id"] for entry in first] == ["scene_1"] * 2

    def test_scenes_are_numbered_in_the_order_they_were_evaluated(self):
        """Each call ends the current scene and the following samples form the next one."""
        node = _scene_separating_node()
        first = _evaluated_samples(node, 2)
        AutonomyEvaluation.next_scene_callback(node, Trigger.Request(), Trigger.Response())
        second = _evaluated_samples(node, 1)
        AutonomyEvaluation.next_scene_callback(node, Trigger.Request(), Trigger.Response())

        assert [entry["scene_id"] for entry in first + second] == ["scene_1", "scene_1", "scene_2"]

    def test_finishing_ends_the_last_scene(self):
        """The samples evaluated after the last call form the last scene once the evaluation finishes."""
        node = _node()
        node.requests_samples = False
        node.samples_of_current_scene = []
        node.num_separated_scenes = 0
        node.end_scene = partial(AutonomyEvaluation.end_scene, node)
        node.separates_scenes = True
        last = _evaluated_samples(node, 3)

        AutonomyEvaluation.finalize_evaluation(node)

        assert [entry["scene_id"] for entry in last] == ["scene_1"] * 3

    def test_samples_stay_without_scene_if_scenes_are_never_started(self):
        """Without any call, the samples published by others are evaluated without scenes, as before."""
        node = _node()
        node.samples_of_current_scene = []
        entries = _evaluated_samples(node, 2)

        AutonomyEvaluation.finalize_evaluation(node)

        assert [entry["scene_id"] for entry in entries] == [None, None]

    def test_latest_messages_belong_to_the_scene_that_ended(self):
        """The route of a scenario is not passed with the samples of the next one."""
        node = _scene_separating_node()
        node.latest_messages = {"route": "route of the first scenario"}

        AutonomyEvaluation.next_scene_callback(node, Trigger.Request(), Trigger.Response())

        assert node.latest_messages == {"route": None}

    def test_rejects_separating_the_scenes_of_the_dataset(self):
        """With the dataset as sample source, the dataset reports the scenes of its samples instead."""
        node = _scene_separating_node(requests_samples=True)
        entries = _evaluated_samples(node, 1)

        response = AutonomyEvaluation.next_scene_callback(node, Trigger.Request(), Trigger.Response())

        assert not response.success
        assert entries[0]["scene_id"] is None

    def test_rejects_starting_a_scene_of_a_finished_evaluation(self):
        """A finished evaluation has reported its results already."""
        node = _scene_separating_node()
        node.evaluation_finished = True

        response = AutonomyEvaluation.next_scene_callback(node, Trigger.Request(), Trigger.Response())

        assert not response.success
