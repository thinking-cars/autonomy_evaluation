# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Object detection evaluations."""

from autonomy_evaluation.evaluations.perception.object_detection.ObjectDetection3D import ObjectDetection3D
from autonomy_evaluation.evaluations.perception.object_detection.ObjectDetectionSafety import ObjectDetectionSafety

__all__ = ["ObjectDetection3D", "ObjectDetectionSafety"]
