"""
AUGMENTIX-AI Augmentation Module

Core augmentation engines for tabular data.
"""

from .numeric_augmenter import NumericAugmenter
from .categorical_augmenter import CategoricalAugmenter
from .imbalance_handler import ImbalanceHandler
from .time_series_augmenter import TimeSeriesAugmenter
from .synthetic_generator import SyntheticGenerator

__all__ = [
    'NumericAugmenter',
    'CategoricalAugmenter',
    'ImbalanceHandler',
    'TimeSeriesAugmenter',
    'SyntheticGenerator'
]
