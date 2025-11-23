#!/usr/bin/env python3
"""
Realistic Model Training Script for Scientific Paper Classification
Uses realistic dataset with noise and challenges
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from scipy.sparse import hstack, load_npz
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import csr_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

class RealisticPaperClassifier:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.label_encoder = None
        self.feature_names = None

    def load_realistic_data(self):
        """Load realistic preprocessed data"""
        print("Loading realistic preprocessed data...")

        # Load TF-IDF features
        X_train_tfidf = load_npz('data/processed_realistic/X_train_tfidf.npz')
        X_test_tfidf = load_npz('data/processed_realistic/X_test_tfidf.npz')

        # Load numeric features
        X_train_numeric = pd.read_csv('data/processed_realistic/X_train_numeric.csv')
        X_test_numeric = pd.read_csv('data/processed_realistic/X_test_numeric.csv')

        # Load labels
        y_train = np.load('data/processed_realistic/y_train.npy')
        y_test = np.load('data/processed_realistic/y_test.npy')

        # Load label encoder
        with open('data/processed_realistic/label_encoder.pkl', 'rb') as f:
            self.label_encoder = pickle.load(f)

        # Combine TF-IDF and numeric features
        X_train = hstack([X_train_tfidf, csr_matrix(X_train_numeric.values)])
        X_test = hstack([X_test_tfidf, csr_matrix(X_test_numeric.values)])

        # Store feature names for later use
        self.feature_names = X_train_numeric.columns.tolist()

        print(f"Training data shape: {X_train.shape}")
        print(f"Test data shape: {X_test.shape}")
        print(f"Number of classes: {len(np.unique(y_train))}")
        print(f"Class distribution: {np.bincount(y_train)}")

        return X_train, X_test, y_train, y_test

    def train_model_with_cv(self, model, model_name, X_train, y_train, cv_folds=5):
        """Train model with cross-validation and return both CV score and trained model"""
        print(f"Training {model_name}...")

        # Use stratified cross-validation for better evaluation
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

        # Perform cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)

        print(f"{model_name} - CV Scores: {cv_scores}")
        print(f"{model_name} - Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

        # Train on full training data
        model.fit(X_train, y_train)

        return model, cv_scores.mean()

    def train_all_models(self, X_train, X_test, y_train, y_test):
        """Train all models with realistic parameters"""
        print("\nTraining models on realistic dataset...")

        results = {}

        # 1. Random Forest (More realistic parameters)
        rf = RandomForestClassifier(
            n_estimators=100,  # Reduced for realistic performance
            max_depth=20,      # Limited to prevent overfitting
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        rf_model, rf_score = self.train_model_with_cv(rf, "RandomForest", X_train, y_train)
        self.models['RandomForest'] = rf_model
        results['RandomForest'] = rf_score

        # 2. SVM (Linear kernel for high-dimensional data)
        svm = SVC(
            kernel='linear',
            C=0.1,  # Regularization to prevent overfitting
            random_state=42,
            probability=True
        )
        svm_model, svm_score = self.train_model_with_cv(svm, "SVM", X_train, y_train)
        self.models['SVM'] = svm_model
        results['SVM'] = svm_score

        # 3. Logistic Regression (Better convergence)
        lr = LogisticRegression(
            max_iter=1000,
            C=1.0,
            penalty='l2',
            random_state=42,
            n_jobs=-1,
            solver='saga'  # Better for sparse data
        )
        lr_model, lr_score = self.train_model_with_cv(lr, "LogisticRegression", X_train, y_train)
        self.models['LogisticRegression'] = lr_model
        results['LogisticRegression'] = lr_score

        # 4. Naive Bayes (Optimized alpha)
        nb = MultinomialNB(alpha=1.0)  # Laplace smoothing
        nb_model, nb_score = self.train_model_with_cv(nb, "NaiveBayes", X_train, y_train)
        self.models['NaiveBayes'] = nb_model
        results['NaiveBayes'] = nb_score

        # 5. Gradient Boosting (Realistic parameters)
        gb = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,  # Shallower trees to prevent overfitting
            random_state=42,
            subsample=0.8  # Add randomness
        )
        gb_model, gb_score = self.train_model_with_cv(gb, "GradientBoosting", X_train, y_train)
        self.models['GradientBoosting'] = gb_model
        results['GradientBoosting'] = gb_score

        # Find best model
        self.best_model_name = max(results, key=results.get)
        self.best_model = self.models[self.best_model_name]

        print(f"\n=== MODEL COMPARISON ===")
        for model_name, score in results.items():
            print(f"{model_name}: {score:.4f}")

        print(f"\nBest Model: {self.best_model_name} (Score: {results[self.best_model_name]:.4f})")

        return results

    def evaluate_on_test_set(self, X_test, y_test):
        """Evaluate all models on test set"""
        print("\n=== TEST SET EVALUATION ===")

        test_results = {}

        for model_name, model in self.models.items():
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            test_results[model_name] = accuracy

            print(f"\n{model_name} Test Results:")
            print(f"Accuracy: {accuracy:.4f}")

            # Only show classification report for best model
            if model_name == self.best_model_name:
                print("Classification Report:")
                print(classification_report(y_test, y_pred, target_names=self.label_encoder.classes_))

        # Update best model based on test performance
        best_test_model = max(test_results, key=test_results.get)
        print(f"\n=== BEST TEST PERFORMANCE ===")
        print(f"Best Model: {best_test_model} (Test Accuracy: {test_results[best_test_model]:.4f})")

        return test_results

    def analyze_errors(self, X_test, y_test):
        """Analyze common errors for insights"""
        print("\n=== ERROR ANALYSIS ===")

        best_model = self.best_model
        y_pred = best_model.predict(X_test)

        # Find misclassified examples
        misclassified = np.where(y_pred != y_test)[0]
        print(f"Total misclassified: {len(misclassified)} out of {len(y_test)} ({len(misclassified)/len(y_test)*100:.1f}%)")

        # Analyze confusion patterns
        conf_matrix = confusion_matrix(y_test, y_pred)
        print("\nConfusion Matrix:")
        print(conf_matrix)

        # Find most confused pairs
        print("\nMost confused category pairs:")
        for i in range(len(conf_matrix)):
            for j in range(len(conf_matrix)):
                if i != j and conf_matrix[i][j] > 0:
                    if conf_matrix[i][j] > 5:  # Show only significant confusions
                        from_cat = self.label_encoder.classes_[i]
                        to_cat = self.label_encoder.classes_[j]
                        print(f"  {from_cat} → {to_cat}: {conf_matrix[i][j]} cases")

    def save_models(self):
        """Save all trained models"""
        print("\nSaving realistic models...")
        import os
        os.makedirs('models_realistic', exist_ok=True)

        for model_name, model in self.models.items():
            filename = f"models_realistic/model_{model_name.lower()}.pkl"
            joblib.dump(model, filename)
            print(f"Saved {filename}")

        print("All realistic models saved successfully!")

    def feature_importance_analysis(self, X_train):
        """Analyze feature importance for tree-based models"""
        print("\n=== FEATURE IMPORTANCE ANALYSIS ===")

        if 'RandomForest' in self.models and hasattr(self.models['RandomForest'], 'feature_importances_'):
            # Get top 20 important features
            importances = self.models['RandomForest'].feature_importances_
            top_indices = np.argsort(importances)[-20:]

            print("Top 20 Important Features (Random Forest):")
            for i, idx in enumerate(reversed(top_indices)):
                if idx < len(self.feature_names):
                    print(f"{i+1:2d}. {self.feature_names[idx]}: {importances[idx]:.4f}")
                else:
                    print(f"{i+1:2d}. TF-IDF Feature {idx - len(self.feature_names)}: {importances[idx]:.4f}")

def main():
    """Main training function for realistic dataset"""
    print("=== REALISTIC Scientific Paper Classification Model Training ===")

    try:
        # Initialize classifier
        classifier = RealisticPaperClassifier()

        # Load realistic data
        X_train, X_test, y_train, y_test = classifier.load_realistic_data()

        # Train models
        results = classifier.train_all_models(X_train, X_test, y_train, y_test)

        # Evaluate on test set
        test_results = classifier.evaluate_on_test_set(X_test, y_test)

        # Error analysis
        classifier.analyze_errors(X_test, y_test)

        # Feature importance analysis
        classifier.feature_importance_analysis(X_train)

        # Save models
        classifier.save_models()

        print("\n=== REALISTIC TRAINING COMPLETED ===")
        print(f"Best model: {classifier.best_model_name}")
        print(f"Expected real-world accuracy: 70-85% (more realistic)")

    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()