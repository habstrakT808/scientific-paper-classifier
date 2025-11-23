"""
Feature engineering modules for Scientific Paper Classification

This module contains feature extraction and engineering components:
- tfidf_features: TF-IDF based text features
- numeric_features: Numeric feature processing
- domain_features: Domain-specific feature extraction
"""

from .tfidf_features import TfidfFeatureExtractor
from .numeric_features import NumericFeatureExtractor
from .domain_features import DomainFeatureExtractor

__all__ = ['TfidfFeatureExtractor', 'NumericFeatureExtractor', 'DomainFeatureExtractor']