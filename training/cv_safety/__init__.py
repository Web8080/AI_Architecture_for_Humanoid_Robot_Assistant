"""
Title: CV Safety Package
Author: Victor Ibhafidon

Computer vision training and evaluation pipeline for the mobility safety
scene classifier baseline.

The baseline is trained on synthetic procedural images only (see
dataset.py). It is not a replacement for YOLO or real perception and must
be retrained and validated on real labelled robot camera data before any
deployment. See training/finetune_yolov11.py for the real-data path.
"""

from .dataset import CLASSES, generate_dataset, generate_sample, stratified_split

__all__ = [
    "CLASSES",
    "SafetySceneClassifier",
    "generate_dataset",
    "generate_sample",
    "predict_image",
    "stratified_split",
]


def __getattr__(name: str):
    # Lazy so that running predict.py as a module stays warning free.
    if name in ("SafetySceneClassifier", "predict_image"):
        from . import predict

        return getattr(predict, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
