#!/usr/bin/env python3
"""
Simple test without unicode characters
"""

import joblib
import numpy as np

def test_simple():
    print("Simple Model Test")
    print("=" * 30)

    try:
        # Load model with joblib
        model = joblib.load('models/model_randomforest.pkl')
        print("Model loaded successfully")

        # Load label encoder
        import pickle
        with open('models/label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        print("Label encoder loaded")

        # Load TF-IDF vectorizer
        with open('models/tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        print("TF-IDF vectorizer loaded")

        # Test with computer science example
        test_text = "Deep Learning Neural Network Algorithm Computer Science Machine Learning AI"

        # Transform
        X_test = tfidf.transform([test_text])

        # Predict
        prediction = model.predict(X_test)
        category = label_encoder.inverse_transform(prediction)[0]

        print(f"Test text: {test_text}")
        print(f"Predicted category: {category}")

        # Test with physics example
        test_text2 = "Quantum Mechanics Particle Physics Wave Function Energy Field Theory"
        X_test2 = tfidf.transform([test_text2])
        prediction2 = model.predict(X_test2)
        category2 = label_encoder.inverse_transform(prediction2)[0]

        print(f"Test text: {test_text2}")
        print(f"Predicted category: {category2}")

        print("Test completed successfully!")

    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    test_simple()