"""
API modules for Scientific Paper Classification System

This module contains API components for future development:
- endpoints: REST API endpoints
- schemas: Data schemas and validation
"""

from .endpoints import create_app
from .schemas import PaperSchema, ClassificationRequest, RecommendationRequest

__all__ = ['create_app', 'PaperSchema', 'ClassificationRequest', 'RecommendationRequest']