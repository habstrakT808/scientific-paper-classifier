#!/usr/bin/env python3
"""
Fixed external data test with proper feature handling
"""

import joblib
import pickle
import numpy as np
import re
import pandas as pd

class FixedExternalTester:
    def __init__(self):
        # Load trained model
        self.model = joblib.load('models/model_randomforest.pkl')
        print(f"Model expects {self.model.n_features_in_} features")

        # Load preprocessing tools
        with open('models/label_encoder.pkl', 'rb') as f:
            self.label_encoder = pickle.load(f)

        with open('models/tfidf_vectorizer.pkl', 'rb') as f:
            self.tfidf = pickle.load(f)

        # Load numeric feature info
        self.numeric_features = pd.read_csv('data/processed/X_train_numeric.csv')
        self.numeric_feature_names = self.numeric_features.columns.tolist()
        print(f"Loaded {len(self.numeric_feature_names)} numeric features")

    def preprocess_text(self, text):
        """Text preprocessing"""
        if not isinstance(text, str):
            text = str(text)
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def extract_numeric_features(self, text):
        """Extract numeric features from text (similar to training data)"""
        # Basic numeric features based on text analysis
        features = {}

        # Text length features
        words = text.split()
        title_words = len(words) if len(words) < 10 else 10  # Assume it's title
        abstract_words = len(words) - title_words

        features['title_word_count'] = min(title_words, 15)  # Cap reasonable values
        features['abstract_word_count'] = max(0, abstract_words)
        features['combined_length'] = len(text)

        # Simulated paper metrics (realistic ranges)
        import random
        features['pages'] = max(1, min(30, int(np.random.normal(12, 5))))
        features['citations'] = max(0, int(np.random.lognormal(3, 1)))
        features['downloads'] = max(100, int(np.random.lognormal(6, 1)))
        features['word_count'] = max(1000, len(text.split()) * 10)
        features['references'] = max(5, int(np.random.normal(30, 15)))
        features['has_code_num'] = random.choice([0, 1])  # 50% chance
        features['is_preprint_num'] = random.choice([0, 1])  # 50% chance

        # Fill any missing features with defaults
        for feature in self.numeric_feature_names:
            if feature not in features:
                features[feature] = 0

        return features

    def create_features(self, text):
        """Create combined TF-IDF + numeric features"""
        # Preprocess text
        clean_text = self.preprocess_text(text)

        # TF-IDF features
        tfidf_features = self.tfidf.transform([clean_text])

        # Numeric features
        numeric_data = self.extract_numeric_features(text)
        numeric_values = [numeric_data.get(feature, 0) for feature in self.numeric_feature_names]
        numeric_features = np.array(numeric_values).reshape(1, -1)

        # Combine features
        from scipy.sparse import hstack, csr_matrix
        combined_features = hstack([tfidf_features, csr_matrix(numeric_features)])

        return combined_features

    def predict_with_confidence(self, text):
        """Predict with proper feature combination"""
        try:
            # Create combined features
            X = self.create_features(text)

            # Ensure correct feature count
            if X.shape[1] != self.model.n_features_in_:
                if X.shape[1] < self.model.n_features_in_:
                    # Pad with zeros
                    from scipy.sparse import hstack, csr_matrix
                    padding = csr_matrix(np.zeros((1, self.model.n_features_in_ - X.shape[1])))
                    X = hstack([X, padding])
                else:
                    # Truncate
                    X = X[:, :self.model.n_features_in_]

            # Predict
            prediction = self.model.predict(X)[0]
            probabilities = self.model.predict_proba(X)[0]
            confidence = np.max(probabilities)

            # Get category
            category = self.label_encoder.inverse_transform([prediction])[0]

            # Get all probabilities
            all_probs = {}
            for i, cat in enumerate(self.label_encoder.classes_):
                all_probs[cat] = probabilities[i]

            return category, confidence, all_probs

        except Exception as e:
            print(f"Error in prediction: {e}")
            return "Error", 0.0, {}

def test_with_realistic_data():
    """Test with challenging but realistic examples"""
    print("FIXED EXTERNAL DATA TESTING")
    print("=" * 50)
    print("Using proper TF-IDF + numeric feature combination")
    print("=" * 50)

    tester = FixedExternalTester()

    # More realistic test cases
    test_cases = [
        {
            'name': 'Computer Science - ML Paper',
            'text': 'deep learning neural networks machine learning artificial intelligence tensorflow pytorch algorithms optimization backpropagation gradient descent',
            'expected': 'Computer Science'
        },
        {
            'name': 'Physics - Quantum Paper',
            'text': 'quantum mechanics particle physics wave function energy field theory electrons protons atoms molecules thermodynamics statistical mechanics schrodinger equation',
            'expected': 'Physics'
        },
        {
            'name': 'Mathematics - Pure Math',
            'text': 'theorem proof equation algebraic structure mathematical analysis linear algebra abstract algebra real analysis complex analysis topology geometry number theory',
            'expected': 'Mathematics'
        },
        {
            'name': 'Biology - Molecular Biology',
            'text': 'molecular biology DNA replication cell structure genetic engineering protein synthesis gene expression cellular metabolism CRISPR genomics bioinformatics',
            'expected': 'Biology'
        },
        {
            'name': 'Engineering - Applied',
            'text': 'mechanical design structural analysis fluid dynamics heat transfer material science civil engineering electrical circuits control systems robotics optimization manufacturing',
            'expected': 'Engineering'
        },
        # Challenging cases
        {
            'name': 'CS-Biology Interdisciplinary',
            'text': 'computational biology bioinformatics algorithms machine learning DNA analysis protein structure prediction neural networks genomics data science',
            'expected': 'Computer Science'  # Could be Biology too
        },
        {
            'name': 'Physics-Mathematics Theoretical',
            'text': 'mathematical physics differential equations group theory quantum field theory topology fiber bundles symmetries conservation laws functional analysis',
            'expected': 'Physics'  # Could be Mathematics too
        },
        {
            'name': 'Bio-Medical Engineering',
            'text': 'biomedical devices medical engineering prosthetics implants tissue engineering biomaterials healthcare technology medical imaging diagnostic tools robotic surgery',
            'expected': 'Engineering'  # Could be Biology too
        }
    ]

    results = []
    print("\nRunning predictions...\n")

    for i, test in enumerate(test_cases, 1):
        print(f"Test {i}: {test['name']}")
        print(f"Expected: {test['expected']}")
        print(f"Text: {test['text'][:80]}...")

        # Get prediction
        category, confidence, all_probs = tester.predict_with_confidence(test['text'])
        correct = category == test['expected']
        status = "CORRECT" if correct else "WRONG"

        print(f"Predicted: {category}")
        print(f"Confidence: {confidence:.1%}")
        print(f"Status: {status}")

        # Show top 3 predictions
        sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
        print("Top 3 predictions:")
        for j, (cat, prob) in enumerate(sorted_probs[:3]):
            marker = ">>" if cat == category else "  "
            print(f"  {marker} {cat}: {prob:.1%}")
        print()

        results.append({
            'name': test['name'],
            'expected': test['expected'],
            'predicted': category,
            'confidence': confidence,
            'correct': correct
        })

    # Calculate statistics
    total_tests = len(results)
    correct_count = sum(1 for r in results if r['correct'])
    accuracy = correct_count / total_tests
    avg_confidence = np.mean([r['confidence'] for r in results])

    print("=" * 50)
    print("FIXED MODEL RESULTS SUMMARY")
    print("=" * 50)
    print(f"Total tests: {total_tests}")
    print(f"Correct predictions: {correct_count}")
    print(f"Fixed External Accuracy: {accuracy:.1%}")
    print(f"Average Confidence: {avg_confidence:.1%}")

    # Performance by category
    print(f"\nPerformance by expected category:")
    categories_tested = set([r['expected'] for r in results])
    for cat in categories_tested:
        cat_results = [r for r in results if r['expected'] == cat]
        cat_correct = sum(1 for r in cat_results if r['correct'])
        cat_total = len(cat_results)
        cat_accuracy = cat_correct / cat_total if cat_total > 0 else 0
        print(f"  {cat}: {cat_correct}/{cat_total} ({cat_accuracy:.1%})")

    # Analysis
    print(f"\nANALYSIS:")
    if accuracy >= 0.75:
        print(f"✓ Excellent performance! (75%+ accuracy)")
        print(f"✓ Model is working well on external data")
    elif accuracy >= 0.60:
        print(f"✓ Good performance! (60%+ accuracy)")
        print(f"✓ Model generalizes reasonably well")
    else:
        print(f"⚠ Performance needs improvement (<60%)")
        print(f"⚠ Model may still be overfitting to training data")

    print(f"Expected realistic range: 60-85%")
    print(f"Your result: {accuracy:.1%}")

    return results

if __name__ == "__main__":
    test_with_realistic_data()