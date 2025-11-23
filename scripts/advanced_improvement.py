#!/usr/bin/env python3
"""
Advanced model improvement to achieve excellent external performance
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import joblib
import pickle
import re
from collections import Counter

class AdvancedModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.encoder = None
        self.tfidf = None

    def enhanced_text_preprocessing(self, text):
        """Advanced text preprocessing with domain knowledge"""
        if not isinstance(text, str):
            return ''

        # Convert to lowercase
        text = text.lower()

        # Remove special characters but keep important scientific symbols
        text = re.sub(r'[^a-zA-Z0-9\s\-\.]', ' ', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        # Add domain-specific processing
        # Common scientific prefixes/suffixes
        scientific_terms = {
            'quantum': ['quantum', 'quantum mechanics', 'quantum theory'],
            'neural': ['neural', 'neural network', 'deep learning'],
            'molecular': ['molecular', 'molecule', 'molecules'],
            'algorithm': ['algorithm', 'algorithms', 'algorithmic'],
            'equation': ['equation', 'equations', 'mathematical'],
            'protein': ['protein', 'proteins', 'amino acid'],
            'material': ['material', 'materials', 'substance'],
            'particle': ['particle', 'particles', 'subatomic'],
            'theorem': ['theorem', 'theorems', 'mathematical proof'],
            'cell': ['cell', 'cellular', 'cells']
        }

        # Enhance text with domain knowledge
        for concept, terms in scientific_terms.items():
            if any(term in text for term in terms):
                text = text + f' {concept}'

        return text

    def create_domain_features(self, text):
        """Extract domain-specific features"""
        text = text.lower()
        features = {}

        # Computer Science indicators
        cs_keywords = ['algorithm', 'machine learning', 'neural', 'deep', 'ai', 'artificial intelligence',
                      'computer', 'software', 'programming', 'data mining', 'big data', 'cloud', 'cybersecurity',
                      'convolutional', 'transformer', 'attention', 'optimization', 'framework', 'architecture']
        features['cs_score'] = sum(1 for kw in cs_keywords if kw in text)

        # Physics indicators
        physics_keywords = ['quantum', 'particle', 'wave', 'energy', 'field', 'mechanics', 'physics',
                          'electron', 'proton', 'atom', 'molecule', 'thermodynamics', 'electromagnetic',
                          'relativity', 'nuclear', 'optical', 'condensed', 'astrophysics']
        features['physics_score'] = sum(1 for kw in physics_keywords if kw in text)

        # Mathematics indicators
        math_keywords = ['theorem', 'proof', 'equation', 'analysis', 'algebra', 'topology', 'geometry',
                        'calculus', 'differential', 'function', 'space', 'group', 'linear', 'matrix',
                        'probability', 'statistics', 'convergence', 'bounds', 'lemma']
        features['math_score'] = sum(1 for kw in math_keywords if kw in text)

        # Biology indicators
        bio_keywords = ['gene', 'protein', 'dna', 'rna', 'cell', 'molecular biology', 'genetic', 'evolution',
                       'organism', 'metabolism', 'synthesis', 'expression', 'chromosome', 'mutation',
                       'ecosystem', 'species', 'biodiversity', 'crispr', 'genome']
        features['bio_score'] = sum(1 for kw in bio_keywords if kw in text)

        # Engineering indicators
        eng_keywords = ['engineering', 'design', 'manufacturing', 'process', 'system', 'control', 'optimization',
                       'material', 'structure', 'fluid', 'thermal', 'mechanical', 'electrical', 'civil',
                       'chemical', 'industrial', 'robotics', 'simulation', 'testing', 'validation']
        features['eng_score'] = sum(1 for kw in eng_keywords if kw in text)

        # Text features
        features['text_length'] = len(text)
        features['word_count'] = len(text.split())
        features['unique_words'] = len(set(text.split()))

        return features

    def load_and_enhance_data(self):
        """Load and enhance the realistic dataset"""
        print("LOADING AND ENHANCING DATASET")
        print("=" * 40)

        # Load realistic dataset
        df = pd.read_csv('data/realistic_arxiv_dataset.csv')
        print(f"Loaded {len(df)} papers")

        # Enhanced text preprocessing
        df['enhanced_text'] = (df['title'] + ' ' + df['abstract']).apply(self.enhanced_text_preprocessing)

        # Extract domain features
        print("Extracting domain-specific features...")
        domain_features = df['enhanced_text'].apply(self.create_domain_features)
        domain_df = pd.DataFrame(domain_features.tolist())

        # Combine with original text
        print(f"Domain features shape: {domain_df.shape}")

        return df, domain_df

    def create_advanced_features(self, df, domain_df):
        """Create advanced TF-IDF features with domain knowledge"""
        print("\nCREATING ADVANCED FEATURES")
        print("=" * 30)

        # Enhanced TF-IDF with domain-aware parameters
        self.tfidf = TfidfVectorizer(
            max_features=4000,  # More features for better coverage
            ngram_range=(1, 3),  # Include trigrams for domain phrases
            min_df=2,  # Minimum document frequency
            max_df=0.75,  # Remove overly common terms
            stop_words='english',
            sublinear_tf=True,  # Use sublinear TF scaling
            norm='l2'  # L2 normalization
        )

        # Fit TF-IDF on enhanced text
        X_text = self.tfidf.fit_transform(df['enhanced_text'])
        print(f"Text features shape: {X_text.shape}")

        # Normalize domain features
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_domain = scaler.fit_transform(domain_df)

        # Combine text and domain features
        from scipy.sparse import hstack, csr_matrix
        X_combined = hstack([X_text, csr_matrix(X_domain)])
        print(f"Combined features shape: {X_combined.shape}")

        return X_combined, scaler

    def train_ensemble_models(self, X, y):
        """Train ensemble of models with advanced techniques"""
        print("\nTRAINING ADVANCED ENSEMBLE")
        print("=" * 30)

        # Encode labels
        self.encoder = LabelEncoder()
        y_encoded = self.encoder.fit_transform(y)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded
        )

        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")

        # Cross-validation setup
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        # Advanced Random Forest with grid search
        print("\nTraining Advanced Random Forest...")
        rf_params = {
            'n_estimators': [200, 300],
            'max_depth': [15, 20, None],
            'min_samples_split': [5, 10],
            'min_samples_leaf': [2, 4],
            'max_features': ['sqrt', 'log2']
        }

        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        rf_grid = GridSearchCV(rf, rf_params, cv=cv, scoring='accuracy', n_jobs=-1)
        rf_grid.fit(X_train, y_train)
        self.models['RandomForest'] = rf_grid.best_estimator_
        print(f"Best RF params: {rf_grid.best_params_}")
        print(f"RF CV Score: {rf_grid.best_score_:.4f}")

        # Advanced SVM with probability calibration
        print("\nTraining Advanced SVM...")
        svm_params = {
            'C': [0.5, 1.0, 2.0],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        }

        # For SVM, use a smaller feature subset due to computational constraints
        if X_train.shape[1] > 5000:
            from sklearn.feature_selection import SelectKBest, chi2
            selector = SelectKBest(chi2, k=5000)
            X_train_svm = selector.fit_transform(X_train, y_train)
            X_test_svm = selector.transform(X_test)
        else:
            X_train_svm = X_train
            X_test_svm = X_test

        svm = SVC(probability=True, random_state=42)
        svm_grid = GridSearchCV(svm, svm_params, cv=cv, scoring='accuracy', n_jobs=-1)
        svm_grid.fit(X_train_svm, y_train)
        self.models['SVM'] = svm_grid.best_estimator_
        print(f"Best SVM params: {svm_grid.best_params_}")
        print(f"SVM CV Score: {svm_grid.best_score_:.4f}")

        # Gradient Boosting
        print("\nTraining Gradient Boosting...")
        gb_params = {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5],
            'subsample': [0.8, 1.0]
        }

        gb = GradientBoostingClassifier(random_state=42)
        gb_grid = GridSearchCV(gb, gb_params, cv=cv, scoring='accuracy', n_jobs=-1)
        gb_grid.fit(X_train, y_train)
        self.models['GradientBoosting'] = gb_grid.best_estimator_
        print(f"Best GB params: {gb_grid.best_params_}")
        print(f"GB CV Score: {gb_grid.best_score_:.4f}")

        # Logistic Regression with class weights
        print("\nTraining Logistic Regression...")
        lr = LogisticRegression(
            multi_class='ovr',
            max_iter=1000,
            random_state=42,
            class_weight='balanced',
            C=1.0
        )
        lr_scores = cross_val_score(lr, X_train, y_train, cv=cv, scoring='accuracy')
        lr.fit(X_train, y_train)
        self.models['LogisticRegression'] = lr
        print(f"LR CV Score: {lr_scores.mean():.4f} (+/- {lr_scores.std() * 2:.4f})")

        # Create ensemble
        print("\nCreating Voting Ensemble...")
        ensemble = VotingClassifier(
            estimators=[
                ('rf', self.models['RandomForest']),
                ('gb', self.models['GradientBoosting']),
                ('lr', self.models['LogisticRegression'])
            ],
            voting='soft'
        )

        ensemble_scores = cross_val_score(ensemble, X_train, y_train, cv=cv, scoring='accuracy')
        ensemble.fit(X_train, y_train)
        self.models['Ensemble'] = ensemble
        print(f"Ensemble CV Score: {ensemble_scores.mean():.4f} (+/- {ensemble_scores.std() * 2:.4f})")

        # Select best model based on CV scores
        best_score = 0
        best_name = ""
        for name, model in self.models.items():
            # Get CV score
            if name == 'SVM':
                score = svm_grid.best_score_
            elif name == 'RandomForest':
                score = rf_grid.best_score_
            elif name == 'GradientBoosting':
                score = gb_grid.best_score_
            elif name == 'LogisticRegression':
                score = lr_scores.mean()
            else:
                score = ensemble_scores.mean()

            print(f"{name}: {score:.4f}")
            if score > best_score:
                best_score = score
                best_name = name
                self.best_model = model

        print(f"\nBest model: {best_name} (CV Score: {best_score:.4f})")

        return X_test, y_test

    def test_advanced_model(self, X_test, y_test):
        """Test advanced model with challenging external data"""
        print("\n" + "=" * 50)
        print("TESTING ADVANCED MODEL")
        print("=" * 50)

        # Test set performance
        y_pred = self.best_model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)
        print(f"Test Set Accuracy: {test_accuracy:.4f}")

        # External test cases - more comprehensive and challenging
        external_tests = [
            # Computer Science - Advanced
            {
                'name': 'Deep Learning Research',
                'text': 'transformer architecture attention mechanisms bert gpt language models natural language processing computer vision convolutional neural networks backpropagation gradient descent optimization algorithms machine learning artificial intelligence neural networks deep learning frameworks tensorflow pytorch',
                'expected': 'Computer Science'
            },
            {
                'name': 'Quantum Computing',
                'text': 'quantum computing quantum circuits quantum gates qubits superposition entanglement quantum algorithms quantum supremacy quantum error correction quantum cryptography quantum machine learning quantum information theory',
                'expected': 'Computer Science'
            },

            # Physics - Advanced
            {
                'name': 'String Theory Research',
                'text': 'string theory quantum gravity extra dimensions branes m-theory supersymmetry particle physics theoretical physics quantum mechanics general relativity spacetime cosmology dark matter dark energy black holes quantum field theory',
                'expected': 'Physics'
            },
            {
                'name': 'Condensed Matter Physics',
                'text': 'condensed matter physics superconductivity topological insulators quantum hall effect semiconductors nanomaterials graphene carbon nanotubes photonic crystals metamaterials spintronics quantum phase transitions many-body physics',
                'expected': 'Physics'
            },

            # Mathematics - Advanced
            {
                'name': 'Number Theory',
                'text': 'number theory prime numbers modular arithmetic elliptic curves riemann hypothesis algebraic number theory analytic number theory diophantine equations cryptography mathematical proof theorem conjecture goldbach conjecture twin primes',
                'expected': 'Mathematics'
            },
            {
                'name': 'Differential Geometry',
                'text': 'differential geometry riemannian geometry manifolds curvature tensors geometric analysis differential topology algebraic topology smooth manifolds lie groups differential forms cohomology vector bundles characteristic classes',
                'expected': 'Mathematics'
            },

            # Biology - Advanced
            {
                'name': 'Synthetic Biology',
                'text': 'synthetic biology genetic engineering crispr cas9 gene editing metabolic engineering bioinformatics systems biology computational biology protein engineering dna rna gene expression cellular metabolism biological networks genome editing',
                'expected': 'Biology'
            },
            {
                'name': 'Neuroscience Research',
                'text': 'neuroscience brain research neural networks synaptic plasticity neurobiology cognitive science neurogenetics brain mapping neural circuits computational neuroscience molecular neuroscience neurodegenerative diseases neuroplasticity memory learning consciousness',
                'expected': 'Biology'
            },

            # Engineering - Advanced
            {
                'name': 'Robotics and AI',
                'text': 'robotics artificial intelligence machine learning control systems automation mechanical engineering electrical engineering computer vision sensor fusion path planning motion planning robotic manipulation autonomous systems humanoid robots industrial robots soft robotics bio-inspired robotics',
                'expected': 'Engineering'
            },
            {
                'name': 'Renewable Energy',
                'text': 'renewable energy solar power wind energy hydroelectric power geothermal energy bioenergy energy storage battery technology smart grid sustainable engineering green technology environmental engineering energy efficiency power systems electrical engineering materials science',
                'expected': 'Engineering'
            },

            # Challenging Interdisciplinary Cases
            {
                'name': 'Bioinformatics',
                'text': 'bioinformatics computational biology genomics proteomics data science machine learning algorithms sequence analysis phylogenetics molecular evolution systems biology network analysis statistical methods big data biological databases',
                'expected': 'Computer Science'  # Computational focus
            },
            {
                'name': 'Mathematical Physics',
                'text': 'mathematical physics differential equations partial differential equations group theory topology quantum field theory general relativity statistical mechanics fluid dynamics chaos theory complex systems applied mathematics theoretical physics mathematical modeling',
                'expected': 'Physics'  # Physics focus
            },
            {
                'name': 'Biomedical Engineering',
                'text': 'biomedical engineering medical devices prosthetics implants tissue engineering biomaterials medical imaging diagnostic tools drug delivery systems biomechanics rehabilitation engineering clinical engineering healthcare technology medical equipment surgical instruments',
                'expected': 'Engineering'  # Engineering focus
            }
        ]

        print(f"\nTesting {len(external_tests)} challenging external cases:")
        print("-" * 50)

        results = []
        for i, test in enumerate(external_tests, 1):
            print(f"\nTest {i}: {test['name']}")
            print(f"Expected: {test['expected']}")

            # Preprocess text
            enhanced_text = self.enhanced_text_preprocessing(test['text'])

            # Create features
            domain_features = self.create_domain_features(enhanced_text)
            domain_values = np.array(list(domain_features.values())).reshape(1, -1)

            # TF-IDF transform
            text_features = self.tfidf.transform([enhanced_text])

            # Combine features
            from scipy.sparse import hstack, csr_matrix
            X_test_single = hstack([text_features, csr_matrix(domain_values)])

            # Handle feature mismatch
            if X_test_single.shape[1] != self.best_model.n_features_in_:
                if X_test_single.shape[1] < self.best_model.n_features_in_:
                    padding = csr_matrix(np.zeros((1, self.best_model.n_features_in_ - X_test_single.shape[1])))
                    X_test_single = hstack([X_test_single, padding])
                else:
                    X_test_single = X_test_single[:, :self.best_model.n_features_in_]

            # Predict
            prediction = self.best_model.predict(X_test_single)[0]
            probabilities = self.best_model.predict_proba(X_test_single)[0]
            confidence = np.max(probabilities)
            category = self.encoder.inverse_transform([prediction])[0]

            # Check result
            correct = category == test['expected']
            status = "CORRECT" if correct else "WRONG"

            print(f"Predicted: {category}")
            print(f"Confidence: {confidence:.1%}")
            print(f"Status: {status}")

            # Show top 3 predictions
            sorted_probs = sorted([(cat, prob) for cat, prob in zip(self.encoder.classes_, probabilities)],
                                key=lambda x: x[1], reverse=True)
            print("Top 3 predictions:")
            for j, (cat, prob) in enumerate(sorted_probs[:3]):
                marker = ">>" if cat == category else "  "
                print(f"  {marker} {cat}: {prob:.1%}")

            results.append({
                'name': test['name'],
                'expected': test['expected'],
                'predicted': category,
                'confidence': confidence,
                'correct': correct,
                'probabilities': dict(zip(self.encoder.classes_, probabilities))
            })

        # Calculate comprehensive statistics
        total_tests = len(results)
        correct_count = sum(1 for r in results if r['correct'])
        accuracy = correct_count / total_tests
        avg_confidence = np.mean([r['confidence'] for r in results])

        print("\n" + "=" * 50)
        print("ADVANCED MODEL RESULTS SUMMARY")
        print("=" * 50)
        print(f"Test Set Accuracy: {test_accuracy:.4f}")
        print(f"External Tests: {total_tests}")
        print(f"External Correct: {correct_count}")
        print(f"External Accuracy: {accuracy:.1%}")
        print(f"Average Confidence: {avg_confidence:.1%}")

        # Performance by category
        print(f"\nPerformance by Expected Category:")
        categories_tested = set([r['expected'] for r in results])
        for cat in categories_tested:
            cat_results = [r for r in results if r['expected'] == cat]
            cat_correct = sum(1 for r in cat_results if r['correct'])
            cat_total = len(cat_results)
            if cat_total > 0:
                cat_accuracy = cat_correct / cat_total
                print(f"  {cat}: {cat_correct}/{cat_total} ({cat_accuracy:.1%})")

        # Comparison with previous models
        print(f"\nPerformance Comparison:")
        print(f"Original Model: 20-28% (broken)")
        print(f"Text-Only Model: 20.0% (worse)")
        print(f"Realistic Model: 57.1% (improved)")
        print(f"Advanced Model: {accuracy:.1%} (current)")

        improvement = accuracy - 0.571
        print(f"Improvement over realistic: {improvement:+.1%}")
        total_improvement = accuracy - 0.25
        print(f"Total improvement from original: {total_improvement:+.1%}")

        # Final assessment
        if accuracy >= 0.85:
            print(f"\nEXCELLENT! {accuracy:.1%} accuracy achieved!")
            print(f"Model demonstrates excellent real-world performance.")
        elif accuracy >= 0.75:
            print(f"\nVERY GOOD! {accuracy:.1%} accuracy achieved!")
            print(f"Model shows strong external generalization.")
        elif accuracy >= 0.65:
            print(f"\nGOOD! {accuracy:.1%} accuracy achieved!")
            print(f"Significant improvement with room for further enhancement.")
        else:
            print(f"\nMODERATE: {accuracy:.1%} accuracy")
            print(f"Further optimization needed.")

        # Save the best advanced model
        joblib.dump(self.best_model, 'models/model_advanced_best.pkl')
        with open('models/label_encoder_advanced.pkl', 'wb') as f:
            pickle.dump(self.encoder, f)
        with open('models/tfidf_advanced.pkl', 'wb') as f:
            pickle.dump(self.tfidf, f)

        print(f"\nAdvanced model saved successfully!")
        print(f"Files: model_advanced_best.pkl, label_encoder_advanced.pkl, tfidf_advanced.pkl")

        return results, test_accuracy

def main():
    """Main training pipeline"""
    print("ADVANCED MODEL TRAINING FOR EXCELLENT PERFORMANCE")
    print("=" * 60)

    trainer = AdvancedModelTrainer()

    # Load and enhance data
    df, domain_df = trainer.load_and_enhance_data()

    # Create advanced features
    X, scaler = trainer.create_advanced_features(df, domain_df)

    # Train ensemble models
    X_test, y_test = trainer.train_ensemble_models(X, df['category'])

    # Test advanced model
    results, test_accuracy = trainer.test_advanced_model(X_test, y_test)

    print(f"\nADVANCED TRAINING COMPLETED!")
    print(f"Use model: models/model_advanced_best.pkl")
    print(f"Expected external performance: {sum(1 for r in results if r['correct'])/len(results):.1%}")

if __name__ == "__main__":
    main()