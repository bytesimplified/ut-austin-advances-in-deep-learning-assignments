"""Public grader entry points; do not initialize models at import time."""
from . import data
from .data import VQADataset, benchmark


def load_clip(*args, **kwargs):
    from .clip import load
    return load(*args, **kwargs)


def load_vlm(*args, **kwargs):
    from .finetune import load
    return load(*args, **kwargs)


def train(*args, **kwargs):
    from .finetune import train as train_model
    return train_model(*args, **kwargs)


def __getattr__(name):
    if name == "BaseVLM":
        from .base_vlm import BaseVLM
        return BaseVLM
    raise AttributeError(name)


__all__ = ["BaseVLM", "VQADataset", "benchmark", "train", "load_vlm", "load_clip"]
