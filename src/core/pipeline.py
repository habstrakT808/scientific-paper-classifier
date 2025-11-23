"""
Classification Pipeline Module

This module contains the ClassificationPipeline class for end-to-end
processing of paper classification tasks.
"""

import pandas as pd
import numpy as np
from .classifier import PaperClassifier
from .recommender import PaperRecommender


class ClassificationPipeline:
    """
    End-to-end classification and recommendation pipeline
    """

    def __init__(self):
        self.classifier = PaperClassifier()
        self.recommender = PaperRecommender()
        self.is_initialized = False

    def initialize(self):
        """Initialize all components"""
        try:
            # Load classifier
            classifier_loaded = self.classifier.load_model()

            # Load recommender
            recommender_loaded = self.recommender.load_models()

            self.is_initialized = classifier_loaded and recommender_loaded
            return self.is_initialized

        except Exception as e:
            print(f"❌ Error initializing pipeline: {e}")
            return False

    def process_paper(self, title, abstract):
        """
        Process a single paper through classification and recommendation

        Args:
            title (str): Paper title
            abstract (str): Paper abstract

        Returns:
            dict: Complete processing results
        """
        if not self.is_initialized:
            self.initialize()

        paper_data = {'title': title, 'abstract': abstract}

        # Classification
        category, confidence = self.classifier.classify(paper_data)
        probabilities = self.classifier.get_class_probabilities(paper_data)

        # Recommendations
        recommendations = self.recommender.get_recommendations(
            paper_data, top_k=5
        )

        results = {
            'classification': {
                'category': category,
                'confidence': confidence,
                'probabilities': probabilities
            },
            'recommendations': recommendations,
            'paper_data': paper_data
        }

        return results

    def batch_process(self, papers):
        """
        Process multiple papers

        Args:
            papers (list): List of paper dictionaries

        Returns:
            list: Results for each paper
        """
        results = []

        for paper in papers:
            title = paper.get('title', '')
            abstract = paper.get('abstract', '')

            result = self.process_paper(title, abstract)
            results.append(result)

        return results

    def classify_only(self, title, abstract):
        """Classify only, without recommendations"""
        if not self.is_initialized:
            self.initialize()

        paper_data = {'title': title, 'abstract': abstract}
        return self.classifier.classify(paper_data)

    def recommend_only(self, title, abstract, top_k=5):
        """Get recommendations only"""
        if not self.is_initialized:
            self.initialize()

        paper_data = {'title': title, 'abstract': abstract}
        return self.recommender.get_recommendations(paper_data, top_k=top_k)


# Convenience functions
def quick_classify(title, abstract):
    """Quick classification"""
    pipeline = ClassificationPipeline()
    return pipeline.classify_only(title, abstract)


def quick_recommend(title, abstract, top_k=5):
    """Quick recommendation"""
    pipeline = ClassificationPipeline()
    return pipeline.recommend_only(title, abstract, top_k)


def quick_process(title, abstract):
    """Quick full processing"""
    pipeline = ClassificationPipeline()
    return pipeline.process_paper(title, abstract)