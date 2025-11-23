"""
Scientific Paper Classification System

An AI-powered system for classifying and recommending scientific papers
using Natural Language Processing and Machine Learning techniques.

Main modules:
- core: Core classification and recommendation functionality
- data: Data processing and generation utilities
- models: Machine learning model implementations
- features: Feature engineering modules
- evaluation: Model evaluation and testing utilities
- utils: Utility functions and helpers
- api: API components for future development
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .core import PaperClassifier, PaperRecommender, ClassificationPipeline
# from .data import DataGenerator, Preprocessor
# from .evaluation import ClassificationMetrics, ModelValidator
# from .utils import Config, setup_logger

__all__ = [
    # Classes
    "PaperClassifier",
    "PaperRecommender",
    "ClassificationPipeline",
    # "DataGenerator",
    # "Preprocessor",
    # "ClassificationMetrics",
    # "ModelValidator",
    # "Config",
    # "setup_logger",

    # Version info
    "__version__",
    "__author__",
    "__email__",
]