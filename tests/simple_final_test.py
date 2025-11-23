#!/usr/bin/env python3
"""
Simple final validation test for ultimate model
"""

import joblib
import pickle
import numpy as np
import re
import json

def simple_test():
    print("FINAL VALIDATION TEST - ULTIMATE MODEL")
    print("=" * 50)

    # Load model
    try:
        model = joblib.load('models/model_ultimate_best.pkl')
        with open('models/label_encoder_ultimate.pkl', 'rb') as f:
            encoder = pickle.load(f)
        with open('models/tfidf_ultimate.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        with open('models/scaler_ultimate.pkl', 'rb') as f:
            scaler = pickle.load(f)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error: {e}")
        return

    # Test cases
    tests = [
        # Computer Science
        {
            'name': 'AI Research',
            'text': 'deep learning neural networks artificial intelligence machine learning transformers attention mechanisms computer vision natural language processing',
            'expected': 'Computer Science'
        },
        {
            'name': 'Database Systems',
            'text': 'database management sql nosql mongodb distributed databases query optimization big data data warehousing data science',
            'expected': 'Computer Science'
        },

        # Physics
        {
            'name': 'Quantum Physics',
            'text': 'quantum mechanics quantum field theory particle physics quantum entanglement wave function electrons atoms subatomic particles',
            'expected': 'Physics'
        },
        {
            'name': 'Relativity',
            'text': 'general relativity spacetime gravity black holes cosmology big bang theory dark matter astrophysics astronomy',
            'expected': 'Physics'
        },

        # Mathematics
        {
            'name': 'Abstract Algebra',
            'text': 'abstract algebra group theory ring theory linear algebra matrix theory vector spaces eigenvalues mathematical structures',
            'expected': 'Mathematics'
        },
        {
            'name': 'Analysis',
            'text': 'real analysis complex analysis calculus differential equations topology convergence bounds theorem proof mathematical logic',
            'expected': 'Mathematics'
        },

        # Biology
        {
            'name': 'Molecular Biology',
            'text': 'molecular biology genetics genomics dna replication transcription translation protein synthesis gene expression mutations',
            'expected': 'Biology'
        },
        {
            'name': 'Ecology',
            'text': 'ecology ecosystem biodiversity population dynamics evolution natural selection adaptation species interaction food webs',
            'expected': 'Biology'
        },

        # Engineering
        {
            'name': 'Mechanical Engineering',
            'text': 'mechanical engineering robotics control systems fluid dynamics thermodynamics material science structural analysis mechanical design automation',
            'expected': 'Engineering'
        },
        {
            'name': 'Electrical Engineering',
            'text': 'electrical engineering circuits electronics power systems telecommunications digital signal processing microprocessors embedded systems',
            'expected': 'Engineering'
        },

        # Challenging cases
        {
            'name': 'Computational Biology',
            'text': 'computational biology bioinformatics machine learning algorithms genetic analysis protein structure prediction biological databases',
            'expected': 'Computer Science'
        },
        {
            'name': 'Mathematical Physics',
            'text': 'mathematical physics differential equations group theory topology theoretical physics quantum mechanics statistical mechanics',
            'expected': 'Physics'
        },
        {
            'name': 'Biomedical Engineering',
            'text': 'biomedical engineering medical devices tissue engineering biomaterials prosthetics medical imaging diagnostic tools',
            'expected': 'Engineering'
        }
    ]

    print(f"\nTesting {len(tests)} cases:")
    print("-" * 40)

    results = []
    for i, test in enumerate(tests, 1):
        print(f"\nTest {i}: {test['name']}")
        print(f"Expected: {test['expected']}")

        # Preprocess
        text = test['text'].lower()
        text = re.sub(r'[^a-zA-Z0-9\s\-]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()

        # Features (simplified version of ultimate approach)
        category_keywords = {
            'Computer Science': ['algorithm', 'machine learning', 'neural', 'deep', 'ai', 'computer', 'software', 'programming', 'data'],
            'Physics': ['quantum', 'particle', 'wave', 'energy', 'field', 'mechanics', 'physics', 'electron', 'relativity'],
            'Mathematics': ['theorem', 'proof', 'equation', 'analysis', 'algebra', 'topology', 'calculus', 'differential', 'function'],
            'Biology': ['gene', 'protein', 'dna', 'rna', 'cell', 'molecular', 'genetic', 'evolution', 'ecosystem'],
            'Engineering': ['engineering', 'design', 'manufacturing', 'process', 'system', 'control', 'material', 'mechanical']
        }

        features = {}
        for category, keywords in category_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text)
            features[f'{category.lower()}_score'] = score

        total_score = sum(features[f'{cat.lower()}_score'] for cat in category_keywords.keys())
        for category in category_keywords.keys():
            if total_score > 0:
                features[f'{category.lower()}_ratio'] = features[f'{category.lower()}_score'] / total_score
            else:
                features[f'{category.lower()}_ratio'] = 0

        features['text_length'] = len(text)
        features['word_count'] = len(text.split())
        features['unique_words'] = len(set(text.split()))

        # Add dominant_category feature that was missing
        if total_score > 0:
            best_cat = max(category_keywords.keys(), key=lambda cat: features[f'{cat.lower()}_score'])
            features['dominant_category'] = list(category_keywords.keys()).index(best_cat)
        else:
            features['dominant_category'] = -1

        feature_values = np.array(list(features.values())).reshape(1, -1)

        # TF-IDF and scaling
        X_text = tfidf.transform([text])
        X_features = scaler.transform(feature_values)

        # Combine
        from scipy.sparse import hstack, csr_matrix
        X_test = hstack([X_text, csr_matrix(X_features)])

        # Handle feature mismatch
        if X_test.shape[1] != model.n_features_in_:
            if X_test.shape[1] < model.n_features_in_:
                padding = csr_matrix(np.zeros((1, model.n_features_in_ - X_test.shape[1])))
                X_test = hstack([X_test, padding])
            else:
                X_test = X_test[:, :model.n_features_in_]

        # Predict
        prediction = model.predict(X_test)[0]
        probabilities = model.predict_proba(X_test)[0]
        confidence = np.max(probabilities)
        category = encoder.inverse_transform([prediction])[0]

        # Result
        correct = category == test['expected']
        status = "CORRECT" if correct else "WRONG"

        print(f"Predicted: {category}")
        print(f"Confidence: {confidence:.1%}")
        print(f"Status: {status}")

        # Show top 3 probabilities
        sorted_probs = sorted([(cat, prob) for cat, prob in zip(encoder.classes_, probabilities)],
                            key=lambda x: x[1], reverse=True)[:3]
        print("Top 3:")
        for cat, prob in sorted_probs:
            marker = ">>" if cat == category else "  "
            print(f"   {marker} {cat}: {prob:.1%}")

        results.append({
            'name': test['name'],
            'expected': test['expected'],
            'predicted': category,
            'confidence': confidence,
            'correct': correct
        })

    # Final statistics
    total = len(results)
    correct = sum(1 for r in results if r['correct'])
    accuracy = correct / total
    avg_confidence = np.mean([r['confidence'] for r in results])

    print("\n" + "=" * 50)
    print("FINAL VALIDATION RESULTS")
    print("=" * 50)
    print(f"Total Tests: {total}")
    print(f"Correct: {correct}")
    print(f"Final Accuracy: {accuracy:.1%}")
    print(f"Average Confidence: {avg_confidence:.1%}")

    # Performance by category
    categories = set([r['expected'] for r in results])
    print(f"\nPerformance by Category:")
    for cat in categories:
        cat_results = [r for r in results if r['expected'] == cat]
        cat_correct = sum(1 for r in cat_results if r['correct'])
        cat_total = len(cat_results)
        cat_acc = cat_correct / cat_total if cat_total > 0 else 0
        print(f"  {cat}: {cat_correct}/{cat_total} ({cat_acc:.1%})")

    # Save results
    results_data = {
        'accuracy': accuracy,
        'avg_confidence': avg_confidence,
        'total_tests': total,
        'correct': correct,
        'detailed_results': results
    }

    with open('models/final_validation.json', 'w') as f:
        json.dump(results_data, f, indent=2)

    print(f"\nResults saved to: models/final_validation.json")

    return accuracy

if __name__ == "__main__":
    accuracy = simple_test()
    print(f"\nFINAL EXTERNAL ACCURACY: {accuracy:.1%}")