# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Builders of the messages the object detection evaluations read, as a detector and a dataset publish them.

Predictions and labels are ``perception_msgs/Object`` entries of the HEXAMOTION state model. A label
lists all its possible classes with the same probability, as ``autonomy_datasets`` publishes a class
its dataset cannot tell, and may carry dataset annotations, which are published next to the labels as
``autonomy_datasets_msgs/ObjectListMetaInfo``, correlated with them by object ID.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from autonomy_datasets_msgs.msg import ObjectListMetaInfo, ObjectMetaInfo
from diagnostic_msgs.msg import KeyValue
from geometry_msgs.msg import TransformStamped
from perception_msgs.msg import HEXAMOTION, Object, ObjectClassification, ObjectList
from perception_msgs_utils import initialize_state, set_continuous_state_covariance_to_unknown_at
from tf2_ros import Buffer

# A ground-truth object paired with its dataset annotations (``None`` when the
# dataset publishes no meta information for it).
GroundTruth = Tuple[Object, Optional[List[Tuple[str, str]]]]


def _object(
    x: float,
    y: float,
    width: float,
    length: float,
    height: float,
    yaw: float,
    vel_lon: float,
    vel_lat: float,
    classes: Sequence[int],
    probability: float,
    velocity_set: bool,
) -> Object:
    """Build an ``Object`` with a HEXAMOTION state, whose covariance marks the velocity as set or not."""
    obj = Object()
    initialize_state(obj, HEXAMOTION.MODEL_ID)
    for index, value in (
        (HEXAMOTION.X, x),
        (HEXAMOTION.Y, y),
        (HEXAMOTION.WIDTH, width),
        (HEXAMOTION.LENGTH, length),
        (HEXAMOTION.HEIGHT, height),
        (HEXAMOTION.YAW, yaw),
        (HEXAMOTION.VEL_LON, vel_lon),
        (HEXAMOTION.VEL_LAT, vel_lat),
    ):
        obj.state.continuous_state[index] = value
    if velocity_set:
        for index in (HEXAMOTION.VEL_LON, HEXAMOTION.VEL_LAT):
            set_continuous_state_covariance_to_unknown_at(obj.state, index, index)
    obj.state.classifications = [ObjectClassification(type=class_type, probability=probability) for class_type in classes]
    return obj


def prediction(
    x=0.0,
    y=0.0,
    width=1.0,
    length=1.0,
    height=1.0,
    yaw=0.0,
    vel_lon=0.0,
    vel_lat=0.0,
    class_type=ObjectClassification.CAR,
    confidence=0.9,
    obj_id=0,
    classes: Optional[Sequence[int]] = None,
    velocity_set=False,
) -> Object:
    """Build a prediction ``Object``.

    Its classes are classified with its confidence, which is also its
    ``existence_probability``; ``classes`` lists several equally probable ones.
    Its velocity is only marked as set by a detector that estimates it.
    Predictions carry no dataset meta information.
    """
    obj = _object(x, y, width, length, height, yaw, vel_lon, vel_lat, classes or (class_type,), confidence, velocity_set)
    obj.id = obj_id
    obj.existence_probability = confidence
    return obj


def ground_truth(
    x=0.0,
    y=0.0,
    width=1.0,
    length=1.0,
    height=1.0,
    yaw=0.0,
    vel_lon=0.0,
    vel_lat=0.0,
    classes: Sequence[int] = (ObjectClassification.CAR,),
    velocity_set=True,
    original_class: Optional[str] = None,
) -> GroundTruth:
    """Build a ground-truth ``Object`` and its dataset annotations.

    All possible classes are classified with probability 1, as the dataset
    publishes them. ``original_class`` becomes the only annotation, turned into
    an ``ObjectMetaInfo`` entry by :func:`labels`.
    """
    obj = _object(x, y, width, length, height, yaw, vel_lon, vel_lat, classes, 1.0, velocity_set)
    obj.existence_probability = 1.0
    return obj, [("original_class", original_class)] if original_class else None


def object_list(objs, frame_id: str = "base_link") -> ObjectList:
    """Wrap objects in a ``perception_msgs/ObjectList`` message."""
    msg = ObjectList(objects=objs)
    msg.header.frame_id = frame_id
    return msg


def labels(gts: List[GroundTruth], frame_id: str = "base_link") -> Tuple[ObjectList, ObjectListMetaInfo]:
    """Split ``ground_truth`` pairs into the label and label meta info messages.

    Object IDs are assigned per frame and are what correlates both messages;
    objects without annotations get no ``ObjectMetaInfo`` entry, as published by
    the dataset.
    """
    objects: List[Object] = []
    meta_entries: List[ObjectMetaInfo] = []
    for object_id, (obj, object_annotations) in enumerate(gts):
        obj.id = object_id
        objects.append(obj)
        if object_annotations:
            info = [KeyValue(key=key, value=value) for key, value in object_annotations]
            meta_entries.append(ObjectMetaInfo(id=object_id, info=info))
    label = object_list(objects, frame_id)
    meta_info = ObjectListMetaInfo(objects=meta_entries)
    meta_info.header.frame_id = frame_id
    return label, meta_info


def lidar_tf_buffer(x: float, yaw: float) -> Buffer:
    """Build a tf2 buffer holding the static transform of a 'lidar_top' frame at ``x`` turned by ``yaw`` in 'base_link'."""
    transform = TransformStamped()
    transform.header.frame_id = "base_link"
    transform.child_frame_id = "lidar_top"
    transform.transform.translation.x = x
    transform.transform.rotation.z = math.sin(yaw / 2.0)
    transform.transform.rotation.w = math.cos(yaw / 2.0)
    tf_buffer = Buffer()
    tf_buffer.set_transform_static(transform, "test")
    return tf_buffer
