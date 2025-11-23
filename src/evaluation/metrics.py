import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.model_selection import learning_curve
from scipy.sparse import load_npz
import joblib
import pickle
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    def __init__(self):
        self.models = {}
        self.label_encoder = None
        self.class_names = None

    def load_models_and_data(self):
        """Load trained models and test data"""
        print("Loading models and data for evaluation...")

        # Load label encoder and class names
        with open('models/label_encoder.pkl', 'rb') as f:
            self.label_encoder = pickle.load(f)
        self.class_names = self.label_encoder.classes_

        # Load test data
        X_test_tfidf = load_npz('data/processed/X_test_tfidf.npz')
        X_test_numeric = pd.read_csv('data/processed/X_test_numeric.csv')
        y_test = np.load('data/processed/y_test.npy')

        # Combine features
        from scipy.sparse import hstack, csr_matrix
        X_test = hstack([X_test_tfidf, csr_matrix(X_test_numeric.values)])

        # Load trained models
        model_names = ['randomforest', 'gradientboosting', 'logisticregression', 'multinomialnb', 'svm']
        for model_name in model_names:
            try:
                model_path = f'models/model_{model_name}.pkl'
                self.models[model_name.replace('_', ' ').title()] = joblib.load(model_path)
                print(f"Loaded {model_name.replace('_', ' ').title()}")
            except FileNotFoundError:
                print(f"Warning: {model_path} not found")

        return X_test, y_test

    def comprehensive_evaluation(self, X_test, y_test):
        """Perform comprehensive evaluation of all models"""
        print("\n=== Comprehensive Model Evaluation ===")

        evaluation_results = {}

        for model_name, model in self.models.items():
            print(f"\nEvaluating {model_name}...")
            results = self.evaluate_single_model(model, X_test, y_test, model_name)
            evaluation_results[model_name] = results

        # Compare models
        self.compare_models(evaluation_results)

        return evaluation_results

    def evaluate_single_model(self, model, X_test, y_test, model_name):
        """Evaluate a single model comprehensively"""
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

        # Basic metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        # Per-class metrics
        report = classification_report(y_test, y_pred, target_names=self.class_names, output_dict=True)

        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'classification_report': report
        }

        # Print results
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")

        return results

    def compare_models(self, evaluation_results):
        """Compare all models and create comparison visualizations"""
        print("\n=== Model Comparison ===")

        # Create comparison dataframe
        comparison_data = []
        for model_name, results in evaluation_results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score']
            })

        comparison_df = pd.DataFrame(comparison_data)

        # Sort by accuracy
        comparison_df = comparison_df.sort_values('Accuracy', ascending=False)
        print("\nModel Performance Ranking:")
        print(comparison_df.to_string(index=False))

        # Create comparison plot
        self.plot_model_comparison(comparison_df)

        # Identify best model
        best_model = comparison_df.iloc[0]['Model']
        best_accuracy = comparison_df.iloc[0]['Accuracy']
        print(f"\nBest performing model: {best_model} (Accuracy: {best_accuracy:.4f})")

        return comparison_df

    def plot_model_comparison(self, comparison_df):
        """Create comparison plots for models"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # Accuracy comparison
        comparison_df.plot(x='Model', y='Accuracy', kind='bar', ax=ax1, color='skyblue')
        ax1.set_title('Model Accuracy Comparison')
        ax1.set_ylabel('Accuracy')
        ax1.tick_params(axis='x', rotation=45)

        # Precision comparison
        comparison_df.plot(x='Model', y='Precision', kind='bar', ax=ax2, color='lightgreen')
        ax2.set_title('Model Precision Comparison')
        ax2.set_ylabel('Precision')
        ax2.tick_params(axis='x', rotation=45)

        # Recall comparison
        comparison_df.plot(x='Model', y='Recall', kind='bar', ax=ax3, color='lightcoral')
        ax3.set_title('Model Recall Comparison')
        ax3.set_ylabel('Recall')
        ax3.tick_params(axis='x', rotation=45)

        # F1-Score comparison
        comparison_df.plot(x='Model', y='F1-Score', kind='bar', ax=ax4, color='gold')
        ax4.set_title('Model F1-Score Comparison')
        ax4.set_ylabel('F1-Score')
        ax4.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig('results/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_confusion_matrices(self, evaluation_results):
        """Plot confusion matrices for all models"""
        n_models = len(evaluation_results)
        n_cols = 2
        n_rows = (n_models + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_models == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        for i, (model_name, results) in enumerate(evaluation_results.items()):
            cm = confusion_matrix(self.load_true_labels(), results['predictions'])

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=self.class_names, yticklabels=self.class_names,
                       ax=axes[i])
            axes[i].set_title(f'Confusion Matrix - {model_name}')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')

        # Hide empty subplots
        for i in range(n_models, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        plt.savefig('results/confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()

    def load_true_labels(self):
        """Load true labels for evaluation"""
        return np.load('data/processed/y_test.npy')

    def plot_learning_curves(self, model, X_test, y_test, model_name):
        """Plot learning curves for a model"""
        # For learning curves, we need training data
        try:
            X_train_tfidf = load_npz('data/processed/X_train_tfidf.npz')
            X_train_numeric = pd.read_csv('data/processed/X_train_numeric.csv')
            y_train = np.load('data/processed/y_train.npy')

            from scipy.sparse import hstack, csr_matrix
            X_train = hstack([X_train_tfidf, csr_matrix(X_train_numeric.values)])

            # Calculate learning curve
            train_sizes, train_scores, val_scores = learning_curve(
                model, X_train, y_train, cv=3,
                train_sizes=np.linspace(0.1, 1.0, 5),
                scoring='accuracy', n_jobs=-1
            )

            # Plot learning curve
            plt.figure(figsize=(10, 6))
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)

            plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
            plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')

            plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
            plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')

            plt.title(f'Learning Curve - {model_name}')
            plt.xlabel('Training Examples')
            plt.ylabel('Accuracy Score')
            plt.legend()
            plt.grid(True)
            plt.savefig(f'results/learning_curve_{model_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
            plt.show()

        except Exception as e:
            print(f"Could not generate learning curve for {model_name}: {str(e)}")

    def plot_class_performance(self, evaluation_results):
        """Plot performance metrics per class"""
        # Get best model
        best_model_name = max(evaluation_results.keys(), key=lambda x: evaluation_results[x]['accuracy'])
        best_results = evaluation_results[best_model_name]

        # Extract per-class metrics
        class_metrics = []
        for class_name in self.class_names:
            class_data = best_results['classification_report'][class_name]
            class_metrics.append({
                'Class': class_name,
                'Precision': class_data['precision'],
                'Recall': class_data['recall'],
                'F1-Score': class_data['f1-score'],
                'Support': class_data['support']
            })

        class_df = pd.DataFrame(class_metrics)

        # Plot per-class performance
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # Precision
        class_df.plot(x='Class', y='Precision', kind='bar', ax=ax1, color='skyblue')
        ax1.set_title(f'Per-Class Precision - {best_model_name}')
        ax1.set_ylabel('Precision')
        ax1.tick_params(axis='x', rotation=45)

        # Recall
        class_df.plot(x='Class', y='Recall', kind='bar', ax=ax2, color='lightgreen')
        ax2.set_title(f'Per-Class Recall - {best_model_name}')
        ax2.set_ylabel('Recall')
        ax2.tick_params(axis='x', rotation=45)

        # F1-Score
        class_df.plot(x='Class', y='F1-Score', kind='bar', ax=ax3, color='lightcoral')
        ax3.set_title(f'Per-Class F1-Score - {best_model_name}')
        ax3.set_ylabel('F1-Score')
        ax3.tick_params(axis='x', rotation=45)

        # Support (number of samples)
        class_df.plot(x='Class', y='Support', kind='bar', ax=ax4, color='gold')
        ax4.set_title('Number of Samples per Class')
        ax4.set_ylabel('Count')
        ax4.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig('results/per_class_performance.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_evaluation_report(self, evaluation_results):
        """Generate a comprehensive evaluation report"""
        print("\n=== COMPREHENSIVE EVALUATION REPORT ===")

        # Best model
        best_model_name = max(evaluation_results.keys(), key=lambda x: evaluation_results[x]['accuracy'])
        best_results = evaluation_results[best_model_name]

        print(f"\n📊 BEST MODEL: {best_model_name}")
        print(f"   Overall Accuracy: {best_results['accuracy']:.4f}")
        print(f"   Weighted Precision: {best_results['precision']:.4f}")
        print(f"   Weighted Recall: {best_results['recall']:.4f}")
        print(f"   Weighted F1-Score: {best_results['f1_score']:.4f}")

        print(f"\n📈 PER-CLASS PERFORMANCE ({best_model_name}):")
        for class_name in self.class_names:
            class_data = best_results['classification_report'][class_name]
            print(f"   {class_name}:")
            print(f"     Precision: {class_data['precision']:.4f}")
            print(f"     Recall: {class_data['recall']:.4f}")
            print(f"     F1-Score: {class_data['f1-score']:.4f}")
            print(f"     Support: {class_data['support']}")

        print(f"\n🏆 MODEL RANKING:")
        ranking = sorted(evaluation_results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
        for i, (model_name, results) in enumerate(ranking, 1):
            print(f"   {i}. {model_name}: {results['accuracy']:.4f}")

        # Save detailed report
        self.save_evaluation_report(evaluation_results, best_model_name)

        return evaluation_results

    def save_evaluation_report(self, evaluation_results, best_model_name):
        """Save evaluation results to files"""
        import os
        os.makedirs('results', exist_ok=True)

        # Save summary table
        comparison_data = []
        for model_name, results in evaluation_results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score']
            })

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df.to_csv('results/model_comparison.csv', index=False)

        # Save best model detailed report
        best_results = evaluation_results[best_model_name]
        with open('results/best_model_report.txt', 'w') as f:
            f.write(f"Best Model Evaluation Report\n")
            f.write(f"============================\n\n")
            f.write(f"Model: {best_model_name}\n")
            f.write(f"Accuracy: {best_results['accuracy']:.4f}\n")
            f.write(f"Precision: {best_results['precision']:.4f}\n")
            f.write(f"Recall: {best_results['recall']:.4f}\n")
            f.write(f"F1-Score: {best_results['f1_score']:.4f}\n\n")

            f.write("Per-Class Performance:\n")
            for class_name in self.class_names:
                class_data = best_results['classification_report'][class_name]
                f.write(f"\n{class_name}:\n")
                f.write(f"  Precision: {class_data['precision']:.4f}\n")
                f.write(f"  Recall: {class_data['recall']:.4f}\n")
                f.write(f"  F1-Score: {class_data['f1-score']:.4f}\n")
                f.write(f"  Support: {class_data['support']}\n")

        print(f"\n📁 Evaluation results saved to 'results/' directory")

def main():
    """Main evaluation pipeline"""
    print("=== Scientific Paper Classification Model Evaluation ===")

    # Create results directory
    import os
    os.makedirs('results', exist_ok=True)

    # Initialize evaluator
    evaluator = ModelEvaluator()

    # Load models and data
    X_test, y_test = evaluator.load_models_and_data()

    if not evaluator.models:
        print("No trained models found. Please run the training first.")
        return

    # Comprehensive evaluation
    evaluation_results = evaluator.comprehensive_evaluation(X_test, y_test)

    # Generate visualizations
    evaluator.plot_confusion_matrices(evaluation_results)

    # Plot per-class performance for best model
    evaluator.plot_class_performance(evaluation_results)

    # Generate learning curves for best model
    best_model_name = max(evaluation_results.keys(), key=lambda x: evaluation_results[x]['accuracy'])
    best_model = evaluator.models[best_model_name]
    evaluator.plot_learning_curves(best_model, X_test, y_test, best_model_name)

    # Generate comprehensive report
    evaluator.generate_evaluation_report(evaluation_results)

    return evaluator, evaluation_results

if __name__ == "__main__":
    evaluator, results = main()