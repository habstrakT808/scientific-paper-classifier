#!/usr/bin/env python3
"""
Test the text-only model results
"""

import joblib
import pickle
import numpy as np
import re

def test_text_only_model():
    print("TESTING TEXT-ONLY MODEL WITH EXTERNAL DATA")
    print("=" * 50)

    # Load model
    try:
        model = joblib.load('models/model_text_only_randomforest.pkl')
        with open('models/label_encoder.pkl', 'rb') as f:
            encoder = pickle.load(f)
        with open('models/tfidf_text_only.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        print("Models loaded successfully")
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    # Test cases
    tests = [
        {
            'name': 'Computer Science',
            'text': 'deep learning neural networks machine learning artificial intelligence tensorflow pytorch optimization algorithms data science',
            'expected': 'Computer Science'
        },
        {
            'name': 'Physics',
            'text': 'quantum mechanics particle physics wave function energy field theory electrons protons atoms molecular physics',
            'expected': 'Physics'
        },
        {
            'name': 'Mathematics',
            'text': 'mathematical theorem proof equation algebraic structure analysis topology geometry calculus differential equations',
            'expected': 'Mathematics'
        },
        {
            'name': 'Biology',
            'text': 'molecular biology DNA replication cell structure genetic engineering protein synthesis gene expression evolution',
            'expected': 'Biology'
        },
        {
            'name': 'Engineering',
            'text': 'mechanical design structural analysis fluid dynamics heat transfer material science control systems optimization',
            'expected': 'Engineering'
        }
    ]

    print("\nTesting external data with text-only model:")
    print("-" * 50)

    results = []
    for i, test in enumerate(tests, 1):
        print(f"\nTest {i}: {test['name']}")

        # Clean text
        clean_text = test['text'].lower().replace('[^a-zA-Z\\s]', ' ')
        clean_text = ' '.join(clean_text.split())

        # Transform
        X = tfidf.transform([clean_text])

        # Handle feature mismatch
        if X.shape[1] != model.n_features_in_:
            if X.shape[1] < model.n_features_in_:
                from scipy.sparse import hstack, csr_matrix
                padding = csr_matrix(np.zeros((1, model.n_features_in_ - X.shape[1])))
                X = hstack([X, padding])
            else:
                X = X[:, :model.n_features_in_]

        # Predict
        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]
        confidence = np.max(probabilities)
        category = encoder.inverse_transform([prediction])[0]

        # Check result
        correct = category == test['expected']
        status = "CORRECT" if correct else "WRONG"

        print(f"Expected: {test['expected']}")
        print(f"Predicted: {category}")
        print(f"Confidence: {confidence:.1%}")
        print(f"Status: {status}")

        # Show probabilities
        print("Probabilities:")
        for j, cat in enumerate(encoder.classes_):
            prob = probabilities[j]
            marker = ">>" if cat == category else "  "
            print(f"  {marker} {cat}: {prob:.1%}")

        results.append({
            'expected': test['expected'],
            'predicted': category,
            'confidence': confidence,
            'correct': correct
        })

    # Summary
    total_tests = len(results)
    correct_count = sum(1 for r in results if r['correct'])
    accuracy = correct_count / total_tests
    avg_confidence = np.mean([r['confidence'] for r in results])

    print("\n" + "=" * 50)
    print("TEXT-ONLY MODEL RESULTS SUMMARY")
    print("=" * 50)
    print(f"Total tests: {total_tests}")
    print(f"Correct: {correct_count}")
    print(f"Text-Only External Accuracy: {accuracy:.1%}")
    print(f"Average Confidence: {avg_confidence:.1%}")

    print(f"\nComparison:")
    print(f"Original model accuracy: 25-28% (broken)")
    print(f"Text-only model accuracy: {accuracy:.1%}")

    if accuracy >= 0.8:
        print(f"EXCELLENT! {accuracy:.1%} accuracy on external data")
    elif accuracy >= 0.6:
        print(f"GOOD! {accuracy:.1%} accuracy - model generalizes well")
    elif accuracy >= 0.4:
        print(f"MODERATE {accuracy:.1%} - some improvement")
    else:
        print(f"NEEDS WORK - {accuracy:.1%} is still low")

    return results

if __name__ == "__main__":
    test_text_only_model()