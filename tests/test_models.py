#!/usr/bin/env python3
"""
Simple test script untuk trained models
"""

import pickle
import numpy as np
from scipy.sparse import load_npz
import pandas as pd

def test_models():
    print("Testing Trained Models")
    print("=" * 50)

    try:
        # Load model
        with open('models/model_randomforest.pkl', 'rb') as f:
            model = pickle.load(f)
        print("✓ Random Forest model loaded")

        # Load label encoder
        with open('models/label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        print("✓ Label encoder loaded")

        # Load TF-IDF vectorizer
        with open('models/tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        print("✓ TF-IDF vectorizer loaded")

        # Test data
        test_title = "Deep Learning for Quantum Physics Analysis"
        test_abstract = "This paper presents a novel approach to quantum physics using machine learning techniques and neural networks."

        # Preprocess
        combined_text = test_title.lower() + " " + test_abstract.lower()

        # Transform
        X_test = tfidf.transform([combined_text])

        # Predict
        prediction = model.predict(X_test)
        prediction_proba = model.predict_proba(X_test)

        # Results
        category = label_encoder.inverse_transform(prediction)[0]
        confidence = np.max(prediction_proba) * 100

        print(f"\nTest Input:")
        print(f"Title: {test_title}")
        print(f"Abstract: {test_abstract}")
        print(f"\nPrediction: {category}")
        print(f"Confidence: {confidence:.1f}%")

        print(f"\nAll probabilities:")
        for i, cat in enumerate(label_encoder.classes_):
            prob = prediction_proba[0][i] * 100
            print(f"  {cat}: {prob:.1f}%")

        print(f"\n✓ Model test completed successfully!")

    except Exception as e:
        print(f"✗ Error: {str(e)}")

if __name__ == "__main__":
    test_models()