"""Acoustic gesture recognition core package."""

from .augment import augment_training_sample
from .features import FeatureResult, extract_features
from .io_utils import (
    GESTURE_CLASSES,
    GESTURE_DESC_MAP,
    GESTURE_FOLDER_MAP,
    SampleRecord,
    generate_default_probe_template,
    load_dataset_manifest,
    load_phyphox_zip,
    load_wav_with_template,
    parse_sample_filename,
    write_wav_pcm16,
)
from .preprocess import PreprocessConfig, PreprocessResult, preprocess_sample

__all__ = [
    "FeatureResult",
    "GESTURE_CLASSES",
    "GESTURE_DESC_MAP",
    "GESTURE_FOLDER_MAP",
    "PreprocessConfig",
    "PreprocessResult",
    "SampleRecord",
    "augment_training_sample",
    "extract_features",
    "generate_default_probe_template",
    "load_dataset_manifest",
    "load_phyphox_zip",
    "load_wav_with_template",
    "parse_sample_filename",
    "preprocess_sample",
    "write_wav_pcm16",
]
