"""
Evaluation modules for Scientific Paper Classification System

This module contains evaluation and testing components:
- metrics: Performance metrics
- validator: Cross-validation utilities
- external_test: External validation testing
"""

from .metrics import ClassificationMetrics, RecommendationMetrics
from .validator import ModelValidator
from .external_test import ExternalValidator

__all__ = ['ClassificationMetrics', 'RecommendationMetrics', 'ModelValidator', 'ExternalValidator']