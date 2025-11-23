#!/usr/bin/env python3
"""
Simple external data test without unicode
"""

import joblib
import pickle
import numpy as np
import re

def test_external():
    print("EXTERNAL DATA TESTING")
    print("=" * 40)

    # Load model
    try:
        model = joblib.load('models/model_randomforest.pkl')
        print("Model loaded successfully")
    except Exception as e:
        print(f"Model loading failed: {e}")
        return

    # Load encoder
    try:
        with open('models/label_encoder.pkl', 'rb') as f:
            encoder = pickle.load(f)
        print("Encoder loaded successfully")
    except Exception as e:
        print(f"Encoder loading failed: {e}")
        return

    # Load vectorizer
    try:
        with open('models/tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        print("Vectorizer loaded successfully")
    except Exception as e:
        print(f"Vectorizer loading failed: {e}")
        return

    # Test cases
    tests = [
        {
            'text': 'deep learning neural network artificial intelligence computer science machine learning algorithms neural networks',
            'expected': 'Computer Science'
        },
        {
            'text': 'quantum mechanics particle physics wave function energy field theory electrons protons atoms molecules',
            'expected': 'Physics'
        },
        {
            'text': 'theorem proof equation algebraic structure mathematical analysis linear algebra abstract algebra real analysis',
            'expected': 'Mathematics'
        },
        {
            'text': 'molecular biology DNA replication cell structure genetic engineering protein synthesis gene expression cellular metabolism',
            'expected': 'Biology'
        },
        {
            'text': 'mechanical design structural analysis fluid dynamics heat transfer material science civil engineering electrical circuits control systems',
            'expected': 'Engineering'
        },
        # Challenging cases
        {
            'text': 'statistical analysis complex systems optimization algorithms mathematical modeling computational methods',
            'expected': 'Mathematics'  # Could be Computer Science
        },
        {
            'text': 'biomedical devices material science medical engineering computational biology healthcare applications',
            'expected': 'Engineering'  # Could be Biology
        }
    ]

    results = []
    correct_count = 0

    print("\nTest Results:")
    print("-" * 40)

    for i, test in enumerate(tests, 1):
        print(f"\nTest {i}:")
        print(f"Expected: {test['expected']}")
        print(f"Text: {test['text'][:80]}...")

        try:
            # Preprocess
            text = test['text'].lower()
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            text = re.sub(r'\s+', ' ', text).strip()

            # Transform
            X = vectorizer.transform([text])

            # Handle feature mismatch
            expected_features = model.n_features_in_
            actual_features = X.shape[1]

            if actual_features != expected_features:
                if actual_features < expected_features:
                    # Pad with zeros
                    from scipy.sparse import hstack, csr_matrix
                    padding = csr_matrix(np.zeros((1, expected_features - actual_features)))
                    X = hstack([X, padding])
                else:
                    # Truncate
                    X = X[:, :expected_features]

            # Predict
            prediction = model.predict(X)[0]
            category = encoder.inverse_transform([prediction])[0]
            probabilities = model.predict_proba(X)[0]
            confidence = np.max(probabilities)

            # Check result
            correct = category == test['expected']
            if correct:
                correct_count += 1
                status = "CORRECT"
            else:
                status = "WRONG"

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

        except Exception as e:
            print(f"Error processing test {i}: {e}")
            results.append({
                'expected': test['expected'],
                'predicted': 'ERROR',
                'confidence': 0,
                'correct': False
            })

    # Summary
    total_tests = len(tests)
    accuracy = correct_count / total_tests if total_tests > 0 else 0
    avg_confidence = np.mean([r['confidence'] for r in results if r['confidence'] > 0])

    print(f"\n" + "=" * 40)
    print("SUMMARY")
    print("=" * 40)
    print(f"Total tests: {total_tests}")
    print(f"Correct: {correct_count}")
    print(f"External Data Accuracy: {accuracy:.1%}")
    print(f"Average Confidence: {avg_confidence:.1%}")

    # Performance breakdown
    print(f"\nPerformance by category:")
    categories = set([r['expected'] for r in results])
    for cat in categories:
        cat_results = [r for r in results if r['expected'] == cat]
        cat_correct = sum(1 for r in cat_results if r['correct'])
        cat_total = len(cat_results)
        if cat_total > 0:
            cat_acc = cat_correct / cat_total
            print(f"  {cat}: {cat_correct}/{cat_total} ({cat_acc:.1%})")

    # Conclusion
    print(f"\nCONCLUSION:")
    if accuracy == 1.0:
        print(f"Perfect score on external test! (This is unusual)")
        print(f"This suggests either:")
        print(f"  1. Models are very well trained")
        print(f"  2. Test cases are too easy/similar to training data")
        print(f"  3. Need more challenging external tests")
    elif accuracy >= 0.8:
        print(f"Excellent performance! (Realistic: 70-90%)")
    elif accuracy >= 0.6:
        print(f"Good performance! (Realistic: 50-80%)")
    else:
        print(f"Lower than expected performance")
        print(f"Expected realistic range: 50-90%")

    print(f"Expected real-world accuracy: 60-85%")

if __name__ == "__main__":
    test_external()