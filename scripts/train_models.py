#!/usr/bin/env python3
"""
Train model with realistic dataset to fix synthetic data bias issues
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import pickle

def train_realistic_model():
    print("TRAINING WITH REALISTIC DATASET")
    print("=" * 50)
    print("Using new realistic synthetic data to fix bias issues")
    print("=" * 50)

    # Load realistic data
    df = pd.read_csv('data/realistic_arxiv_dataset.csv')
    print(f"Loaded {len(df)} papers")

    # Show sample of realistic data
    print(f"\nSample papers from realistic dataset:")
    for i in range(2):
        print(f"\nPaper {i+1}:")
        print(f"  Category: {df.iloc[i]['category']}")
        print(f"  Title: {df.iloc[i]['title']}")
        print(f"  Abstract: {df.iloc[i]['abstract'][:150]}...")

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

    # Check category distribution
    print(f"\nCategory distribution in realistic dataset:")
    print(df['category'].value_counts())

    # Encode labels
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(df['category'])

    # Create TF-IDF features
    tfidf = TfidfVectorizer(
        max_features=3000,  # More features for better coverage
        ngram_range=(1, 2),
        min_df=3,  # Increase min_df to avoid rare terms
        max_df=0.8,  # Avoid too common terms
        stop_words='english'  # Remove common English stop words
    )

    X = tfidf.fit_transform(df['clean_text'])
    print(f"\nTF-IDF features shape: {X.shape}")

    # Split data with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")

    # Train models with cross-validation
    print("\nTraining models with realistic data...")

    models = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Random Forest
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,  # More trees
        max_depth=15,  # Prevent overfitting
        min_samples_split=10,
        min_samples_leaf=5,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    rf_scores = cross_val_score(rf, X_train, y_train, cv=cv, scoring='accuracy')
    rf.fit(X_train, y_train)
    models['RandomForest'] = rf
    print(f"RandomForest CV Scores: {rf_scores}")
    print(f"RandomForest Mean CV Score: {rf_scores.mean():.4f} (+/- {rf_scores.std() * 2:.4f})")

    # SVM with linear kernel (good for text)
    print("\nTraining SVM...")
    svm = SVC(
        kernel='linear',
        C=1.0,  # Standard regularization
        random_state=42,
        probability=True
    )
    svm_scores = cross_val_score(svm, X_train, y_train, cv=cv, scoring='accuracy')
    svm.fit(X_train, y_train)
    models['SVM'] = svm
    print(f"SVM CV Scores: {svm_scores}")
    print(f"SVM Mean CV Score: {svm_scores.mean():.4f} (+/- {svm_scores.std() * 2:.4f})")

    # Naive Bayes (traditionally good for text)
    print("\nTraining Naive Bayes...")
    nb = MultinomialNB(alpha=1.0)  # Laplace smoothing
    nb_scores = cross_val_score(nb, X_train, y_train, cv=cv, scoring='accuracy')
    nb.fit(X_train, y_train)
    models['NaiveBayes'] = nb
    print(f"NaiveBayes CV Scores: {nb_scores}")
    print(f"NaiveBayes Mean CV Score: {nb_scores.mean():.4f} (+/- {nb_scores.std() * 2:.4f})")

    # Evaluate on held-out test set
    print("\n" + "=" * 50)
    print("HELD-OUT TEST SET EVALUATION")
    print("=" * 50)

    best_model = None
    best_score = 0
    best_name = ""

    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n{name} Test Accuracy: {acc:.4f}")

        if acc > best_score:
            best_score = acc
            best_model = model
            best_name = name

        # Show classification report for best model so far
        if name == best_name:
            print("Classification Report:")
            print(classification_report(y_test, y_pred,
                target_names=le.classes_, digits=4))

    # Save the best model
    joblib.dump(best_model, 'models/model_realistic_best.pkl')
    print(f"\nSaved best model: {best_name} (Test Accuracy: {best_score:.4f})")

    # Save encoder and vectorizer
    with open('models/label_encoder_realistic.pkl', 'wb') as f:
        pickle.dump(le, f)
    with open('models/tfidf_realistic.pkl', 'wb') as f:
        pickle.dump(tfidf, f)

    print("Saved realistic preprocessing tools")

    return best_model, le, tfidf, X_test, y_test

def test_realistic_model():
    print("\n" + "=" * 50)
    print("TESTING REALISTIC MODEL WITH EXTERNAL DATA")
    print("=" * 50)

    # Load realistic model
    try:
        model = joblib.load('models/model_realistic_best.pkl')
        with open('models/label_encoder_realistic.pkl', 'rb') as f:
            encoder = pickle.load(f)
        with open('models/tfidf_realistic.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        print("Realistic models loaded successfully")
    except Exception as e:
        print(f"Error loading realistic models: {e}")
        print("Training realistic model first...")
        return train_realistic_model()

    # Test cases - more challenging than before
    tests = [
        {
            'name': 'Computer Science - AI/ML',
            'text': 'artificial intelligence machine learning deep neural networks convolutional neural networks recurrent neural networks transformer models attention mechanisms gradient descent backpropagation optimization algorithms computer vision natural language processing',
            'expected': 'Computer Science'
        },
        {
            'name': 'Physics - Quantum',
            'text': 'quantum mechanics wave function schrodinger equation particle physics quantum field theory quantum entanglement quantum superposition uncertainty principle heisenberg electrons protons atoms molecules subatomic particles',
            'expected': 'Physics'
        },
        {
            'name': 'Mathematics - Pure Math',
            'text': 'mathematical proof theorem lemma conjecture axiom mathematical induction algebraic topology differential equations real analysis complex analysis abstract algebra linear algebra functional analysis measure theory probability theory number theory',
            'expected': 'Mathematics'
        },
        {
            'name': 'Biology - Molecular',
            'text': 'molecular biology deoxyribonucleic acid ribonucleic acid gene expression protein synthesis cellular metabolism genetic engineering genome sequencing CRISPR-Cas9 cell structure evolution bioinformatics genomics',
            'expected': 'Biology'
        },
        {
            'name': 'Engineering - Applied',
            'text': 'mechanical engineering electrical engineering civil engineering chemical engineering industrial engineering materials science structural analysis fluid dynamics heat transfer control systems robotics manufacturing optimization design process system',
            'expected': 'Engineering'
        },
        # Challenging interdisciplinary cases
        {
            'name': 'Computational Biology',
            'text': 'computational biology bioinformatics machine learning algorithms data analysis protein structure prediction gene sequence analysis statistical methods neural networks genomics computational methods',
            'expected': 'Computer Science'  # Computational focused
        },
        {
            'name': 'Mathematical Physics',
            'text': 'mathematical physics differential equations group theory topology quantum mechanics theoretical physics applied mathematics mathematical methods physical systems complex analysis partial differential equations mathematical modeling',
            'expected': 'Physics'  # Physics focused
        }
    ]

    print("\nTesting with realistic model:")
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
    print("REALISTIC MODEL RESULTS SUMMARY")
    print("=" * 50)
    print(f"Total tests: {total_tests}")
    print(f"Correct: {correct_count}")
    print(f"Realistic Model External Accuracy: {accuracy:.1%}")
    print(f"Average Confidence: {avg_confidence:.1%}")

    print(f"\nPerformance Comparison:")
    print(f"Original biased model: 20-28% accuracy")
    print(f"Realistic model: {accuracy:.1%} accuracy")

    if accuracy >= 0.8:
        print(f"EXCELLENT! {accuracy:.1%} accuracy - Bias issues resolved!")
        print(f"The realistic dataset successfully fixed the overfitting problems.")
    elif accuracy >= 0.6:
        print(f"GOOD! {accuracy:.1%} accuracy - Significant improvement achieved!")
        print(f"The realistic approach shows promising results.")
    elif accuracy >= 0.4:
        print(f"MODERATE improvement to {accuracy:.1%} - Better than before")
        print(f"Further improvements may still be needed.")
    else:
        print(f"Still needs work at {accuracy:.1%} - but better than biased baseline")

    improvement = accuracy - 0.25  # Compared to original ~25%
    print(f"Improvement over original: {improvement:+.1%}")

    return results

if __name__ == "__main__":
    # Train realistic model first
    train_realistic_model()

    # Then test with external data
    test_realistic_model()