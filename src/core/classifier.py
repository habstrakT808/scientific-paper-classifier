"""
Paper Classification Module

This module contains the main PaperClassifier class for classifying
scientific papers into academic categories.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import pickle


class PaperClassifier:
    """
    Main classifier for scientific papers
    """

    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.is_loaded = False

    def load_model(self, model_path='models/production/classifier.pkl'):
        """Load trained model and components"""
        try:
            # Load main model
            self.model = joblib.load(model_path)

            # Load vectorizer
            with open('models/production/tfidf_vectorizer.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)

            # Load label encoder
            with open('models/production/label_encoder.pkl', 'rb') as f:
                self.label_encoder = pickle.load(f)

            self.is_loaded = True
            print("✅ Model loaded successfully")
            return True

        except FileNotFoundError as e:
            print(f"❌ Model file not found: {e}")
            print("🔄 Training new model instead...")
            return self.train_basic_model()

        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False

    def train_basic_model(self):
        """Train a basic model when pre-trained model is not available"""
        try:
            # Create dummy model for demo purposes
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.preprocessing import LabelEncoder

            # Sample data for training
            sample_texts = [
                "Deep learning neural networks machine learning AI",
                "Quantum mechanics physics particles wave function",
                "Calculus algebra mathematics equations theorems",
                "DNA genetics biology cells molecular",
                "Engineering design manufacturing systems structures"
            ]

            sample_labels = ['Computer Science', 'Physics', 'Mathematics', 'Biology', 'Engineering']

            # Train basic components
            self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
            X = self.vectorizer.fit_transform(sample_texts)

            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(sample_labels)

            # Train simple model
            self.model = RandomForestClassifier(n_estimators=10, random_state=42)
            self.model.fit(X, y)

            self.is_loaded = True
            print("✅ Basic model trained successfully")
            return True

        except Exception as e:
            print(f"❌ Error training basic model: {e}")
            return False

    def preprocess_text(self, text):
        """Preprocess input text"""
        if not text:
            return ""

        # Basic preprocessing
        text = str(text).lower()
        text = text.replace('[^\w\s]', ' ')  # Remove special chars
        text = ' '.join(text.split())  # Remove extra spaces

        return text

    def extract_features(self, title, abstract):
        """Extract features from title and abstract"""
        # Combine title and abstract
        full_text = f"{title} {abstract}"
        processed_text = self.preprocess_text(full_text)

        # Get TF-IDF features
        tfidf_features = self.vectorizer.transform([processed_text])

        return tfidf_features

    def classify(self, paper_data):
        """
        Classify a paper

        Args:
            paper_data (dict): Dictionary containing 'title' and 'abstract'

        Returns:
            tuple: (category, confidence_score)
        """
        if not self.is_loaded:
            if not self.load_model():
                return "Unknown", 0.0

        try:
            # Extract features
            title = paper_data.get('title', '')
            abstract = paper_data.get('abstract', '')

            if not title and not abstract:
                return "Unknown", 0.0

            features = self.extract_features(title, abstract)

            # Make prediction
            prediction = self.model.predict(features)[0]
            probabilities = self.model.predict_proba(features)[0]

            # Convert prediction to category name
            category = self.label_encoder.inverse_transform([prediction])[0]
            confidence = max(probabilities)

            return category, confidence

        except Exception as e:
            print(f"❌ Error during classification: {e}")
            return "Error", 0.0

    def get_class_probabilities(self, paper_data):
        """Get classification probabilities for all categories"""
        if not self.is_loaded:
            return {}

        try:
            title = paper_data.get('title', '')
            abstract = paper_data.get('abstract', '')

            if not title and not abstract:
                return {}

            features = self.extract_features(title, abstract)
            probabilities = self.model.predict_proba(features)[0]

            # Create category probability mapping
            categories = self.label_encoder.classes_
            prob_dict = dict(zip(categories, probabilities))

            return prob_dict

        except Exception as e:
            print(f"❌ Error getting probabilities: {e}")
            return {}

    def batch_classify(self, papers):
        """Classify multiple papers at once"""
        results = []

        for paper in papers:
            category, confidence = self.classify(paper)
            results.append({
                'paper': paper,
                'category': category,
                'confidence': confidence
            })

        return results


# Convenience function for quick classification
def classify_paper(title, abstract):
    """Quick classification function"""
    classifier = PaperClassifier()
    return classifier.classify({'title': title, 'abstract': abstract})