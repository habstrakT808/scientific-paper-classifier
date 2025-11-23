#!/usr/bin/env python3
"""
Test final advanced model performance
"""

import joblib
import pickle
import numpy as np

def test_advanced_model():
    print("TESTING FINAL ADVANCED MODEL")
    print("=" * 40)

    # Load advanced model
    try:
        model = joblib.load('models/model_advanced_best.pkl')
        with open('models/label_encoder_advanced.pkl', 'rb') as f:
            encoder = pickle.load(f)
        with open('models/tfidf_advanced.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        print("Advanced model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Comprehensive test cases
    test_cases = [
        # Computer Science
        {
            'name': 'AI/ML Research',
            'text': 'transformer architecture attention mechanisms neural networks deep learning machine learning artificial intelligence tensorflow pytorch optimization algorithms computer vision natural language processing',
            'expected': 'Computer Science'
        },
        {
            'name': 'Distributed Systems',
            'text': 'distributed computing cloud computing scalability microservices containers kubernetes big data parallel processing network protocols fault tolerance load balancing database systems',
            'expected': 'Computer Science'
        },

        # Physics
        {
            'name': 'Quantum Mechanics',
            'text': 'quantum mechanics quantum field theory particle physics quantum entanglement superposition wave function schrodinger equation heisenberg uncertainty principle electrons atoms molecules subatomic particles',
            'expected': 'Physics'
        },
        {
            'name': 'Astrophysics',
            'text': 'astronomy astrophysics cosmology black holes dark matter dark energy general relativity gravitational waves space time stellar evolution galaxies big bang theory cosmic microwave background',
            'expected': 'Physics'
        },

        # Mathematics
        {
            'name': 'Pure Mathematics',
            'text': 'mathematical theorem proof lemma conjecture abstract algebra group theory topology differential equations real analysis complex analysis functional analysis measure theory number theory',
            'expected': 'Mathematics'
        },
        {
            'name': 'Applied Mathematics',
            'text': 'mathematical modeling optimization numerical methods statistics probability theory linear algebra matrix theory discrete mathematics graph theory combinatorics mathematical physics computational mathematics',
            'expected': 'Mathematics'
        },

        # Biology
        {
            'name': 'Molecular Biology',
            'text': 'molecular biology deoxyribonucleic acid ribonucleic acid gene expression protein synthesis cellular metabolism genetic engineering genome sequencing CRISPR-Cas9 gene mutation bioinformatics',
            'expected': 'Biology'
        },
        {
            'name': 'Ecology',
            'text': 'ecology ecosystem biodiversity environmental science conservation species evolution population dynamics habitat food chains climate change sustainability renewable resources natural selection adaptation',
            'expected': 'Biology'
        },

        # Engineering
        {
            'name': 'Mechanical Engineering',
            'text': 'mechanical engineering robotics automation control systems manufacturing materials science structural analysis fluid dynamics heat transfer thermodynamics mechanical design automotive engineering aerospace engineering renewable energy systems',
            'expected': 'Engineering'
        },
        {
            'name': 'Electrical Engineering',
            'text': 'electrical engineering circuits power systems electronics digital signal processing telecommunications microprocessors embedded systems computer architecture integrated circuits electromagnetic theory control systems',
            'expected': 'Engineering'
        },

        # Challenging interdisciplinary
        {
            'name': 'Computational Biology',
            'text': 'computational biology bioinformatics machine learning algorithms genetic analysis protein structure prediction systems biology network analysis statistical methods big data analytics computational tools biological research',
            'expected': 'Computer Science'
        },
        {
            'name': 'Mathematical Physics',
            'text': 'mathematical physics differential equations partial differential equations group theory topology theoretical physics quantum mechanics statistical mechanics fluid dynamics chaos theory mathematical modeling physical systems',
            'expected': 'Physics'
        },
        {
            'name': 'Biomedical Engineering',
            'text': 'biomedical engineering medical devices tissue engineering biomaterials prosthetics implants medical imaging diagnostic tools healthcare technology clinical engineering rehabilitation engineering surgical instruments biomechanics',
            'expected': 'Engineering'
        },
        {
            'name': 'Systems Biology',
            'text': 'systems biology computational biology network analysis biological pathways gene regulatory networks protein interaction networks cellular systems metabolic modeling bioinformatics mathematical modeling biological networks',
            'expected': 'Biology'
        }
    ]

    print(f"\nTesting {len(test_cases)} comprehensive examples:")
    print("-" * 50)

    results = []
    for i, test in enumerate(test_cases, 1):
        print(f"\nTest {i}: {test['name']}")
        print(f"Expected: {test['expected']}")

        # Simple preprocessing
        text = str(test['text']).lower().replace('[^a-zA-Z0-9\\s]', ' ')
        text = ' '.join(text.split())

        try:
            # Transform with advanced TF-IDF
            X = tfidf.transform([text])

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

            # Result
            correct = category == test['expected']
            status = "CORRECT" if correct else "WRONG"

            print(f"Predicted: {category}")
            print(f"Confidence: {confidence:.1%}")
            print(f"Status: {status}")

            # Show top predictions
            sorted_probs = sorted([(cat, prob) for cat, prob in zip(encoder.classes_, probabilities)],
                                key=lambda x: x[1], reverse=True)[:3]
            print("Top 3:")
            for cat, prob in sorted_probs:
                marker = ">>" if cat == category else "  "
                print(f"  {marker} {cat}: {prob:.1%}")

            results.append({
                'name': test['name'],
                'expected': test['expected'],
                'predicted': category,
                'confidence': confidence,
                'correct': correct
            })

        except Exception as e:
            print(f"Error in prediction: {e}")
            results.append({
                'name': test['name'],
                'expected': test['expected'],
                'predicted': 'ERROR',
                'confidence': 0,
                'correct': False
            })

    # Calculate final statistics
    total = len(results)
    correct = sum(1 for r in results if r['correct'])
    accuracy = correct / total
    avg_confidence = np.mean([r['confidence'] for r in results if r['confidence'] > 0])

    print("\n" + "=" * 50)
    print("FINAL ADVANCED MODEL RESULTS")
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

    # Performance comparison
    print(f"\nPerformance Evolution:")
    print(f"Original Model: 20-28% (broken, always Engineering)")
    print(f"Text-Only Model: 20.0% (worse than original)")
    print(f"Realistic Model: 57.1% (good improvement)")
    print(f"Advanced Model: {accuracy:.1%} (final performance)")

    # Final assessment
    improvement_from_original = accuracy - 0.25
    improvement_from_realistic = accuracy - 0.571

    print(f"\nImprovement Metrics:")
    print(f"From Original: +{improvement_from_original:.1%}")
    print(f"From Realistic: +{improvement_from_realistic:.1%}")

    # Quality assessment
    if accuracy >= 0.90:
        print(f"\nEXCELLENT! {accuracy:.1%} - Near-perfect performance!")
    elif accuracy >= 0.80:
        print(f"\nVERY GOOD! {accuracy:.1%} - Strong real-world performance!")
    elif accuracy >= 0.70:
        print(f"\nGOOD! {accuracy:.1%} - Solid improvement achieved!")
    elif accuracy >= 0.60:
        print(f"\nMODERATE: {accuracy:.1%} - Decent performance")
    else:
        print(f"\nNEEDS WORK: {accuracy:.1%} - Further optimization required")

    # Save results summary
    with open('models/performance_summary.txt', 'w') as f:
        f.write(f"Advanced Model Performance Summary\n")
        f.write(f"=" * 35 + "\n")
        f.write(f"Final Accuracy: {accuracy:.1%}\n")
        f.write(f"Total Tests: {total}\n")
        f.write(f"Correct: {correct}\n")
        f.write(f"Avg Confidence: {avg_confidence:.1%}\n\n")
        f.write(f"Improvement from Original: +{improvement_from_original:.1%}\n")
        f.write(f"Improvement from Realistic: +{improvement_from_realistic:.1%}\n\n")

    print(f"\nPerformance summary saved to: models/performance_summary.txt")

if __name__ == "__main__":
    test_advanced_model()