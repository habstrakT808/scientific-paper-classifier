#!/usr/bin/env python3
"""
Train text-only model (TF-IDF features only) for better generalization
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
import joblib
import pickle

def train_text_only_model():
    print("TRAINING TEXT-ONLY MODEL")
    print("=" * 40)
    print("Using only TF-IDF features (no numeric features)")
    print("=" * 40)

    # Load data
    df = pd.read_csv('data/raw/large_arxiv_dataset.csv')
    print(f"Loaded {len(df)} papers")

    # Clean text
    def clean_text(text):
        if pd.isna(text):
            return ''
        text = str(text).lower()
        text = text.replace('[^a-zA-Z\\s]', ' ')
        text = ' '.join(text.split())
        return text

    # Combine title and abstract
    df['clean_text'] = df['title'].apply(clean_text) + ' ' + df['abstract'].apply(clean_text)

    # Encode labels
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(df['category'])

    # Create TF-IDF features (text only)
    from sklearn.feature_extraction.text import TfidfVectorizer
    tfidf = TfidfVectorizer(
        max_features=2000,  # Reduced to prevent overfitting
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.85
    )

    X = tfidf.fit_transform(df['clean_text'])
    print(f"TF-IDF features shape: {X.shape}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")

    # Train models
    print("\nTraining text-only models...")

    models = {}

    # Random Forest (text only)
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,  # Reduced depth to prevent overfitting
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    rf_score = cross_val_score(rf, X_train, y_train, cv=5, scoring='accuracy').mean()
    rf.fit(X_train, y_train)
    models['RandomForest'] = rf
    print(f"RandomForest CV Score: {rf_score:.4f}")

    # SVM (text only)
    svm = SVC(
        kernel='linear',
        C=0.5,  # More regularization
        random_state=42,
        probability=True
    )
    svm_score = cross_val_score(svm, X_train, y_train, cv=5, scoring='accuracy').mean()
    svm.fit(X_train, y_train)
    models['SVM'] = svm
    print(f"SVM CV Score: {svm_score:.4f}")

    # Naive Bayes (good for text)
    from sklearn.naive_bayes import MultinomialNB
    nb = MultinomialNB(alpha=0.5)
    nb_score = cross_val_score(nb, X_train, y_train, cv=5, scoring='accuracy').mean()
    nb.fit(X_train, y_train)
    models['NaiveBayes'] = nb
    print(f"NaiveBayes CV Score: {nb_score:.4f}")

    # Evaluate on test set
    print("\n" + "=" * 40)
    print("TEST SET EVALUATION")
    print("=" * 40)

    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n{name} Test Accuracy: {acc:.4f}")

        # Show classification report for best model
        if name == 'RandomForest':
            print("Classification Report:")
            print(classification_report(y_test, y_pred,
                target_names=le.classes_, digits=4))

    # Save best model (RandomForest)
    best_model = models['RandomForest']
    joblib.dump(best_model, 'models/model_text_only_randomforest.pkl')
    print(f"\nSaved text-only RandomForest model")

    # Save encoder and vectorizer
    with open('models/label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    with open('models/tfidf_text_only.pkl', 'wb') as f:
        pickle.dump(tfidf, f)

    print("Saved preprocessing tools")

    return best_model, le, tfidf, X_test, y_test

def test_text_only_model():
    print("\n" + "=" * 50)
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
    except:
        print("Models not found - training first...")
        train_text_only_model()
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
    # Train text-only model first
    train_text_only_model()

    # Then test with external data
    test_text_only_model()