# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Decode an atomic dataset sample without inferring membership from header timestamps."""

import base64
import json

from rclpy.serialization import deserialize_message
from tf2_msgs.msg import TFMessage


def decode_sample_packet(text, inputs, input_topics):
    """Return metadata, scalar input messages and input-specific errors.

    Missing optional inputs are None. Multiple messages are rejected only for evaluations
    reading that input; unrelated evaluations can still process the packet.
    """
    packet = json.loads(text)
    if not isinstance(packet, dict) or packet.get("version") != 1:
        raise ValueError("Unsupported sample packet version")
    if (
        isinstance(packet.get("sample_id"), bool)
        or not isinstance(packet.get("sample_id"), int)
        or not isinstance(packet.get("timestamp_ns"), int)
        or not isinstance(packet.get("scene_id"), str)
        or not isinstance(packet.get("topics"), dict)
    ):
        raise ValueError("Invalid sample packet metadata")
    messages, errors = {}, {}
    for name, declared in inputs.items():
        if declared.static:
            continue
        content = packet["topics"].get(input_topics[name], {})
        encoded = content.get("messages", []) if isinstance(content, dict) else None
        messages[name] = None
        if not isinstance(encoded, list):
            errors[name] = f"Invalid messages for '{name}'"
        elif len(encoded) > 1:
            errors[name] = f"multiple_messages: input '{name}' contains {len(encoded)} messages; configure latest selection"
        elif encoded:
            try:
                expected_type = declared.msg_type.__module__.split(".")[0] + "/msg/" + declared.msg_type.__name__
                if content.get("type") != expected_type:
                    raise ValueError(f"Expected {expected_type}, got {content.get('type')}")
                messages[name] = deserialize_message(base64.b64decode(encoded[0], validate=True), declared.msg_type)
            except Exception as error:
                errors[name] = f"Cannot decode '{name}': {error}"
    return packet, messages, errors


def validate_sample(messages, inputs, max_skew, errors=None):
    """Check only this evaluation's required inputs and max-minus-min header time."""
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
        if header is not None and not declared.static:
            stamps.append(header.stamp.sec * 1_000_000_000 + header.stamp.nanosec)
    if stamps and max(stamps) - min(stamps) > round(max_skew * 1_000_000_000):
        raise ValueError(f"max_skew: input timestamp skew {(max(stamps) - min(stamps)) / 1e9:.6f} s exceeds {max_skew}")


def restore_transforms(packet, buffer):
    """Install the sample's transforms before computing metrics, independent of cross-topic delivery order."""
    for topic, setter in (("/tf_static", buffer.set_transform_static), ("/tf", buffer.set_transform)):
        for encoded in packet["topics"].get(topic, {}).get("messages", []):
            message = deserialize_message(base64.b64decode(encoded, validate=True), TFMessage)
            for transform in message.transforms:
                setter(transform, "autonomy_datasets_sample")
