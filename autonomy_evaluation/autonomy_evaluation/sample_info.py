# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Assembles the samples the dataset lists in its sample info, and checks them per evaluation."""

from collections import Counter, deque
from typing import Any

from autonomy_datasets_msgs.msg import SampleInfo


def _stamp(header) -> int:
    """Returns the stamp of a header in nanoseconds."""
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


class SampleInfoMatcher:
    """Assembles the samples the dataset lists in its sample info from the messages received on the input topics

    The messages of a sample of recorded data keep their original, differing stamps, so they cannot be matched by a
    shared stamp. The dataset therefore publishes, after the messages of each sample, a sample info listing the topic
    and header of each of them, by which they are assigned to the sample. As the messages and the sample info arrive on
    different topics, a sample is complete once all messages of the input topics it lists have been received; the
    samples are completed in the order the dataset published them. A sample whose messages are still missing once more
    than 'max_pending' samples wait behind it is completed without them, e.g. as they were dropped.
    """

    def __init__(self, input_topics: dict[str, str], max_pending: int = 10):
        """
        Args:
            input_topics (dict[str, str]): resolved topic of each input that is assembled from the sample info
            max_pending (int): number of samples that may wait for their messages
        """
        self.input_of_topic = {topic: name for name, topic in input_topics.items()}
        self.max_pending = max_pending
        # received messages that wait for their sample, by input and stamp, in the order they were received
        self.received: dict[tuple[str, int], deque] = {}
        self.pending: deque[SampleInfo] = deque()

    def add_message(self, name: str, message: Any) -> list[tuple[SampleInfo, dict[str, list]]]:
        """Adds a received message of an input, returning the samples it completes with their messages by input"""
        self.received.setdefault((name, _stamp(message.header)), deque()).append(message)
        return self._complete()

    def add_sample_info(self, sample_info: SampleInfo) -> list[tuple[SampleInfo, dict[str, list]]]:
        """Adds a received sample info, returning the samples it completes with their messages by input"""
        self.pending.append(sample_info)
        return self._complete()

    def _complete(self) -> list[tuple[SampleInfo, dict[str, list]]]:
        completed = []
        while self.pending:
            sample_info = self.pending[0]
            listed = [
                (self.input_of_topic[topic], _stamp(header))
                for topic, header in zip(sample_info.topics, sample_info.headers)
                if topic in self.input_of_topic
            ]
            missing = Counter(listed) - Counter({key: len(self.received.get(key, ())) for key in listed})
            if missing and len(self.pending) <= self.max_pending:
                break
            self.pending.popleft()
            messages: dict[str, list] = {name: [] for name in self.input_of_topic.values()}
            for key in listed:
                if self.received.get(key):
                    messages[key[0]].append(self.received[key].popleft())
                    if not self.received[key]:
                        del self.received[key]
            completed.append((sample_info, messages))
        return completed


def sample_inputs(messages: dict[str, list]) -> tuple[dict[str, Any], dict[str, str]]:
    """Returns the message of each input of an assembled sample, and the errors of inputs with several messages

    An evaluation reads a single message of each input, so that an input with several messages in a sample is an
    error for the evaluations reading it only, which the dataset avoids by selecting the latest message of its topic.
    """
    errors = {
        name: f"multiple_messages: input '{name}' has {len(values)} messages; select the latest message of its topic"
        for name, values in messages.items()
        if len(values) > 1
    }
    return {name: values[0] for name, values in messages.items() if len(values) == 1}, errors


def validate_sample(messages, inputs, tolerance, errors=None):
    """Checks the required inputs of an evaluation and the difference of their stamps, raising a ValueError otherwise

    Args:
        messages (dict[str, Any]): message of each input of the sample, if any
        inputs (dict[str, Input]): inputs of the evaluation
        tolerance (float): seconds by which the stamps of the inputs matched by their stamp may differ
        errors (dict[str, str]): errors of inputs of the sample, raised for the evaluations reading them
    """
    stamps = []
    for name, declared in inputs.items():
        if errors and name in errors:
            raise ValueError(errors[name])
        message = messages.get(name)
        if message is None:
            if not declared.optional:
                raise ValueError(f"missing_input: '{name}'")
            continue
        header = getattr(message, "header", None)
        if header is not None and declared.synchronized:
            stamps.append(_stamp(header))
    if stamps and max(stamps) - min(stamps) > round(tolerance * 1_000_000_000):
        raise ValueError(f"sync_tolerance: stamps of the inputs differ by {(max(stamps) - min(stamps)) / 1e9:.6f} s")
