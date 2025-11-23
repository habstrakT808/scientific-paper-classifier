import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from scipy.sparse import hstack, load_npz
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import csr_matrix
import joblib

class PaperClassifier:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.label_encoder = None
        self.feature_names = None

    def load_preprocessed_data(self):
        """Load preprocessed data"""
        print("Loading preprocessed data...")

        # Load TF-IDF features
        X_train_tfidf = load_npz('data/processed/X_train_tfidf.npz')
        X_test_tfidf = load_npz('data/processed/X_test_tfidf.npz')

        # Load numeric features
        X_train_numeric = pd.read_csv('data/processed/X_train_numeric.csv')
        X_test_numeric = pd.read_csv('data/processed/X_test_numeric.csv')

        # Load labels
        y_train = np.load('data/processed/y_train.npy')
        y_test = np.load('data/processed/y_test.npy')

        # Load label encoder
        with open('models/label_encoder.pkl', 'rb') as f:
            self.label_encoder = pickle.load(f)

        # Combine TF-IDF and numeric features
        X_train = hstack([X_train_tfidf, csr_matrix(X_train_numeric.values)])
        X_test = hstack([X_test_tfidf, csr_matrix(X_test_numeric.values)])

        # Store feature names for later use
        self.feature_names = X_train_numeric.columns.tolist()

        print(f"Training data shape: {X_train.shape}")
        print(f"Test data shape: {X_test.shape}")

        return X_train, X_test, y_train, y_test

    def initialize_models(self):
        """Initialize multiple classification models"""
        self.models = {
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                random_state=42,
                n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=42
            ),
            'LogisticRegression': LogisticRegression(
                max_iter=1000,
                random_state=42,
                n_jobs=-1
            ),
            'MultinomialNB': MultinomialNB(alpha=0.1),
            'SVM': SVC(
                kernel='linear',
                C=1.0,
                random_state=42,
                probability=True
            )
        }

    def train_models(self, X_train, y_train):
        """Train all models"""
        print("Training models...")

        results = {}

        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)

            # Perform cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }

            print(f"{name} - CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

        return results

    def evaluate_models(self, X_test, y_test):
        """Evaluate all models on test set"""
        print("\nEvaluating models on test set...")

        evaluation_results = {}
        best_score = 0

        for name, model_data in self.models.items():
            model = model_data['model']
            y_pred = model.predict(X_test)

            accuracy = accuracy_score(y_test, y_pred)
            evaluation_results[name] = {
                'accuracy': accuracy,
                'predictions': y_pred,
                'model': model
            }

            print(f"{name} - Test Accuracy: {accuracy:.4f}")

            # Track best model
            if accuracy > best_score:
                best_score = accuracy
                self.best_model = model
                self.best_model_name = name

        print(f"\nBest model: {self.best_model_name} with accuracy: {best_score:.4f}")

        return evaluation_results

    def generate_classification_report(self, y_test, y_pred, model_name):
        """Generate detailed classification report"""
        class_names = self.label_encoder.classes_

        report = classification_report(
            y_test, y_pred,
            target_names=class_names,
            output_dict=True
        )

        # Print report
        print(f"\n=== {model_name} Classification Report ===")
        print(classification_report(y_test, y_pred, target_names=class_names))

        return report

    def plot_confusion_matrix(self, y_test, y_pred, model_name):
        """Plot confusion matrix"""
        class_names = self.label_encoder.classes_

        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(f'results/confusion_matrix_{model_name.lower().replace(" ", "_")}.png', dpi=300)
        plt.show()

    def hyperparameter_tuning(self, X_train, y_train, model_name='RandomForest'):
        """Perform hyperparameter tuning for best model"""
        print(f"\nPerforming hyperparameter tuning for {model_name}...")

        if model_name == 'RandomForest':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, 30],
                'min_samples_split': [2, 5, 10]
            }
            model = RandomForestClassifier(random_state=42, n_jobs=-1)

        elif model_name == 'GradientBoosting':
            param_grid = {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
            model = GradientBoostingClassifier(random_state=42)

        else:
            print(f"Hyperparameter tuning not implemented for {model_name}")
            return

        grid_search = GridSearchCV(
            model, param_grid, cv=3,
            scoring='accuracy', n_jobs=-1, verbose=1
        )

        grid_search.fit(X_train, y_train)

        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

        # Update the best model
        self.best_model = grid_search.best_estimator_
        self.models[model_name]['model'] = grid_search.best_estimator_

        return grid_search

    def save_models(self):
        """Save trained models"""
        import os
        os.makedirs('models', exist_ok=True)

        # Save best model
        joblib.dump(self.best_model, f'models/best_model_{self.best_model_name}.pkl')

        # Save all models
        for name, model_data in self.models.items():
            joblib.dump(model_data['model'], f'models/model_{name.lower().replace(" ", "_")}.pkl')

        print(f"Models saved to 'models/' directory")
        print(f"Best model: {self.best_model_name}")

    def load_model(self, model_path):
        """Load a saved model"""
        return joblib.load(model_path)

    def predict_category(self, model, text_vectorizer, numeric_features, preprocessor):
        """Make predictions on new data"""
        # This would be used for real-time prediction
        prediction = model.predict(text_vectorizer)[0]
        prediction_proba = model.predict_proba(text_vectorizer)[0]

        category_name = preprocessor.label_encoder.inverse_transform([prediction])[0]

        return {
            'category': category_name,
            'probabilities': dict(zip(
                preprocessor.label_encoder.classes_,
                prediction_proba
            ))
        }

def main():
    """Main training pipeline"""
    print("=== Scientific Paper Classification Model Training ===")

    # Create results directory
    import os
    os.makedirs('results', exist_ok=True)

    # Initialize classifier
    classifier = PaperClassifier()

    # Load data
    X_train, X_test, y_train, y_test = classifier.load_preprocessed_data()

    # Initialize models
    classifier.initialize_models()

    # Train models
    results = classifier.train_models(X_train, y_train)

    # Evaluate models
    evaluation_results = classifier.evaluate_models(X_test, y_test)

    # Generate reports and plots for best model
    best_name = classifier.best_model_name
    best_predictions = evaluation_results[best_name]['predictions']

    # Classification report
    classifier.generate_classification_report(y_test, best_predictions, best_name)

    # Confusion matrix
    classifier.plot_confusion_matrix(y_test, best_predictions, best_name)

    # Save models
    classifier.save_models()

    # Print final summary
    print("\n=== Training Summary ===")
    print(f"Trained {len(classifier.models)} models")
    print(f"Best performing model: {classifier.best_model_name}")

    print("\nModel Performance Summary:")
    for name, result in evaluation_results.items():
        print(f"{name}: {result['accuracy']:.4f}")

    return classifier, evaluation_results

if __name__ == "__main__":
    classifier, results = main()