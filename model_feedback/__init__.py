"""
AUGMENTIX-AI Model Feedback Module

Model-aware augmentation using ML feedback.
"""

from .weak_sample_detector import WeakSampleDetector
from .confidence_analyzer import ConfidenceAnalyzer

__all__ = [
    'WeakSampleDetector',
    'ConfidenceAnalyzer'
]
