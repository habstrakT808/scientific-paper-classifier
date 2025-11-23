"""
Core functionality for Scientific Paper Classification System

This module contains the main components:
- classifier: Main classification system
- recommender: Recommendation system
- pipeline: End-to-end processing pipeline
"""

from .classifier import PaperClassifier
from .recommender import PaperRecommender
from .pipeline import ClassificationPipeline

__all__ = ['PaperClassifier', 'PaperRecommender', 'ClassificationPipeline']