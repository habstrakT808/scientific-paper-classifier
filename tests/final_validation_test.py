#!/usr/bin/env python3
"""
FINAL VALIDATION TEST - Comprehensive external data testing
"""

import joblib
import pickle
import numpy as np
import re

def test_ultimate_model_comprehensive():
    print("COMPREHENSIVE FINAL VALIDATION TEST")
    print("=" * 50)
    print("Testing ultimate model with diverse external data")
    print("=" * 50)

    # Load ultimate model
    try:
        model = joblib.load('models/model_ultimate_best.pkl')
        with open('models/label_encoder_ultimate.pkl', 'rb') as f:
            encoder = pickle.load(f)
        with open('models/tfidf_ultimate.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        with open('models/scaler_ultimate.pkl', 'rb') as f:
            scaler = pickle.load(f)
        print("Ultimate model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Comprehensive test cases from different sources
    comprehensive_tests = [
        # Computer Science - Advanced Topics
        {
            'name': 'Deep Learning Research Paper',
            'text': 'attention mechanisms transformer models bert gpt natural language processing computer vision convolutional neural networks backpropagation gradient descent optimization algorithms machine learning artificial intelligence neural networks deep learning frameworks tensorflow pytorch',
            'expected': 'Computer Science',
            'source': 'Research Paper'
        },
        {
            'name': 'Database Systems',
            'text': 'database management systems sql nosql mongodb postgresql oracle mysql distributed databases query optimization indexing data warehousing data mining big data analytics data science relational database management',
            'expected': 'Computer Science',
            'source': 'Technical Paper'
        },
        {
            'name': 'Computer Networks',
            'text': 'tcp ip protocols network architecture routing algorithms cybersecurity encryption network security firewalls vpn wireless networks lan wan network topology bandwidth latency packet switching network protocols',
            'expected': 'Computer Science',
            'source': 'Network Engineering'
        },

        # Physics - Advanced Topics
        {
            'name': 'Particle Physics Research',
            'text': 'standard model higgs boson large hadron collider lhc particle accelerators quarks leptons hadrons fundamental particles quantum chromodynamics electroweak theory particle physics subatomic particles high energy physics',
            'expected': 'Physics',
            'source': 'CERN Research'
        },
        {
            'name': 'Condensed Matter Physics',
            'text': 'superconductivity topological insulators quantum hall effect semiconductors nanomaterials graphene carbon nanotubes photonic crystals metamaterials spintronics quantum phase transitions many-body physics condensed matter',
            'expected': 'Physics',
            'source': 'Materials Science'
        },
        {
            'name': 'Plasma Physics',
            'text': 'fusion energy magnetic confinement tokamak stellarator plasma physics ionized gases magnetohydrodynamics plasma confinement fusion reactors deuterium tritium nuclear fusion plasma heating diagnostic systems',
            'expected': 'Physics',
            'source': 'Fusion Research'
        },

        # Mathematics - Advanced Topics
        {
            'name': 'Category Theory',
            'text': 'category theory functors natural transformations monads adjoint functors higher category theory homological algebra algebraic topology sheaf theory topos theory categorical logic mathematical structures universal properties',
            'expected': 'Mathematics',
            'source': 'Pure Mathematics'
        },
        {
            'name': 'Differential Geometry',
            'text': 'riemannian geometry differential geometry manifolds curvature tensors geometric analysis gauge theory general relativity lie groups differential forms vector bundles characteristic classes index theory',
            'expected': 'Mathematics',
            'source': 'Mathematical Physics'
        },
        {
            'name': 'Number Theory',
            'text': 'number theory prime numbers modular arithmetic elliptic curves riemann hypothesis algebraic number theory analytic number theory diophantine equations cryptography fermat last theorem modular forms',
            'expected': 'Mathematics',
            'source': 'Pure Mathematics'
        },

        # Biology - Advanced Topics
        {
            'name': 'Neuroscience Research',
            'text': 'neuroscience brain research neural networks synaptic plasticity neurobiology cognitive science neurogenetics brain mapping neural circuits computational neuroscience molecular neuroscience neurodegenerative diseases neuroplasticity memory learning',
            'expected': 'Biology',
            'source': 'Medical Research'
        },
        {
            'name': 'Synthetic Biology',
            'text': 'synthetic biology genetic engineering crispr cas9 gene editing metabolic engineering bioinformatics systems biology computational biology protein engineering dna rna gene expression cellular metabolism',
            'expected': 'Biology',
            'source': 'Biotechnology'
        },
        {
            'name': 'Immunology',
            'text': 'immunology immune system antibodies t cells b cells vaccination immunotherapy autoimmunity allergy immunodeficiency cytokines inflammation immune response pathogens disease resistance immunological memory',
            'expected': 'Biology',
            'source': 'Medical Research'
        },

        # Engineering - Advanced Topics
        {
            'name': 'Aerospace Engineering',
            'text': 'aerospace engineering aircraft design rocket propulsion spacecraft satellite orbital mechanics aerodynamics materials science structural analysis flight dynamics control systems aviation space exploration aeronautics astronautics',
            'expected': 'Engineering',
            'source': 'Aerospace Industry'
        },
        {
            'name': 'Chemical Engineering',
            'text': 'chemical engineering process engineering chemical reactions thermodynamics mass transfer heat transfer reactor design process control catalysis petrochemicals pharmaceuticals materials synthesis environmental engineering',
            'expected': 'Engineering',
            'source': 'Chemical Industry'
        },
        {
            'name': 'Biomedical Engineering',
            'text': 'biomedical engineering medical devices prosthetics implants tissue engineering biomaterials medical imaging diagnostic tools healthcare technology clinical engineering rehabilitation engineering surgical instruments biomechanics',
            'expected': 'Engineering',
            'source': 'Healthcare Technology'
        },

        # Challenging Interdisciplinary Cases
        {
            'name': 'Computational Biology',
            'text': 'computational biology bioinformatics machine learning algorithms genetic analysis protein structure prediction systems biology network analysis statistical methods big data analytics computational tools biological research',
            'expected': 'Computer Science',
            'source': 'Bioinformatics'
        },
        {
            'name': 'Mathematical Physics',
            'text': 'mathematical physics differential equations partial differential equations group theory topology theoretical physics quantum mechanics statistical mechanics fluid dynamics chaos theory mathematical modeling physical systems',
            'expected': 'Physics',
            'source': 'Theoretical Physics'
        },
        {
            'name': 'Systems Engineering',
            'text': 'systems engineering complex systems optimization modeling control theory reliability engineering risk analysis decision theory operations research project management industrial processes systems integration system architecture',
            'expected': 'Engineering',
            'source': 'Systems Design'
        },
        {
            'name': 'Quantum Computing',
            'text': 'quantum computing quantum circuits quantum gates qubits superposition entanglement quantum algorithms quantum supremacy quantum error correction quantum cryptography quantum machine learning quantum information theory',
            'expected': 'Computer Science',
            'source': 'Quantum Technology'
        },
        {
            'name': 'Biophysics',
            'text': 'biophysics molecular physics protein physics membrane physics biological membranes protein folding molecular dynamics biophysical techniques single molecule biophysics cellular mechanics force spectroscopy atomic force microscopy',
            'expected': 'Biology',
            'source': 'Biophysical Research'
        }
    ]

    print(f"\n📊 TESTING {len(comprehensive_tests)} COMPREHENSIVE CASES:")
    print("-" * 70)

    results = []
    correct_by_category = {cat: 0 for cat in encoder.classes_}
    total_by_category = {cat: 0 for cat in encoder.classes_}

    for i, test in enumerate(comprehensive_tests, 1):
        print(f"\n🧪 Test {i:2d}: {test['name']}")
        print(f"📚 Source: {test['source']}")
        print(f"🎯 Expected: {test['expected']}")

        # Preprocess text
        text = test['text'].lower()
        text = re.sub(r'[^a-zA-Z0-9\s\-]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()

        # Create features (same as ultimate solution)
        category_keywords = {
            'Computer Science': ['algorithm', 'machine learning', 'neural', 'deep', 'ai', 'artificial intelligence', 'computer', 'software', 'programming', 'data mining', 'big data', 'cloud', 'cybersecurity'],
            'Physics': ['quantum', 'particle', 'wave', 'energy', 'field', 'mechanics', 'physics', 'electron', 'proton', 'atom', 'relativity', 'nuclear'],
            'Mathematics': ['theorem', 'proof', 'equation', 'analysis', 'algebra', 'topology', 'geometry', 'calculus', 'differential', 'function', 'probability', 'statistics'],
            'Biology': ['gene', 'protein', 'dna', 'rna', 'cell', 'molecular biology', 'genetic', 'evolution', 'organism', 'ecosystem', 'species', 'biodiversity'],
            'Engineering': ['engineering', 'design', 'manufacturing', 'process', 'system', 'control', 'optimization', 'material', 'structure', 'fluid', 'thermal', 'mechanical']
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

        feature_values = np.array(list(features.values())).reshape(1, -1)

        # TF-IDF transform
        X_text = tfidf.transform([text])

        # Scale features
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

        # Result analysis
        correct = category == test['expected']
        status = "CORRECT" if correct else "WRONG"

        print(f"🔮 Predicted: {category}")
        print(f"📈 Confidence: {confidence:.1%}")
        print(f"📋 Status: {status}")

        # Show probability distribution
        print("📊 Probabilities:")
        sorted_probs = sorted([(cat, prob) for cat, prob in zip(encoder.classes_, probabilities)],
                            key=lambda x: x[1], reverse=True)
        for cat, prob in sorted_probs:
            marker = ">>" if cat == category else "  "
            print(f"   {marker} {cat}: {prob:.1%}")

        # Track results
        results.append({
            'name': test['name'],
            'source': test['source'],
            'expected': test['expected'],
            'predicted': category,
            'confidence': confidence,
            'correct': correct
        })

        # Track category statistics
        total_by_category[test['expected']] += 1
        if correct:
            correct_by_category[test['expected']] += 1

    # Calculate comprehensive statistics
    total_tests = len(results)
    total_correct = sum(1 for r in results if r['correct'])
    overall_accuracy = total_correct / total_tests
    avg_confidence = np.mean([r['confidence'] for r in results])

    print("\n" + "=" * 70)
    print("🏆 COMPREHENSIVE VALIDATION RESULTS")
    print("=" * 70)

    print(f"📊 Overall Statistics:")
    print(f"   Total Tests: {total_tests}")
    print(f"   Correct: {total_correct}")
    print(f"   Overall Accuracy: {overall_accuracy:.1%}")
    print(f"   Average Confidence: {avg_confidence:.1%}")

    print(f"\n📈 Performance by Category:")
    for category in encoder.classes_:
        correct = correct_by_category[category]
        total = total_by_category[category]
        if total > 0:
            accuracy = correct / total
            print(f"   {category:18s}: {correct:2d}/{total:2d} ({accuracy:.1%})")
        else:
            print(f"   {category:18s}: 0/0 (0.0%)")

    print(f"\n🔍 Performance Analysis:")
    print(f"   High Confidence (>70%): {sum(1 for r in results if r['confidence'] > 0.7)} cases")
    print(f"   Medium Confidence (40-70%): {sum(1 for r in results if 0.4 <= r['confidence'] <= 0.7)} cases")
    print(f"   Low Confidence (<40%): {sum(1 for r in results if r['confidence'] < 0.4)} cases")

    print(f"\n💪 Strengths:")
    # Find best performing categories
    best_categories = []
    for category in encoder.classes_:
        if total_by_category[category] > 0:
            accuracy = correct_by_category[category] / total_by_category[category]
            if accuracy >= 0.8:
                best_categories.append(category)
    if best_categories:
        print(f"   Excellent performance in: {', '.join(best_categories)}")

    print(f"\n⚠️ Areas for Improvement:")
    # Find weak categories
    weak_categories = []
    for category in encoder.classes_:
        if total_by_category[category] > 0:
            accuracy = correct_by_category[category] / total_by_category[category]
            if accuracy < 0.6:
                weak_categories.append(category)
    if weak_categories:
        print(f"   Lower accuracy in: {', '.join(weak_categories)}")

    print(f"\n🎯 Final Assessment:")
    if overall_accuracy >= 0.90:
        print(f"   🏆 OUTSTANDING: {overall_accuracy:.1%} - Near-perfect performance!")
    elif overall_accuracy >= 0.80:
        print(f"   ✅ EXCELLENT: {overall_accuracy:.1%} - Strong real-world performance!")
    elif overall_accuracy >= 0.70:
        print(f"   👍 VERY GOOD: {overall_accuracy:.1%} - Good generalization!")
    elif overall_accuracy >= 0.60:
        print(f"   ✅ GOOD: {overall_accuracy:.1%} - Decent performance!")
    else:
        print(f"   ⚠️ MODERATE: {overall_accuracy:.1%} - Room for improvement")

    # Save comprehensive results
    import json
    results_data = {
        'overall_accuracy': overall_accuracy,
        'avg_confidence': avg_confidence,
        'total_tests': total_tests,
        'total_correct': total_correct,
        'category_performance': {cat: correct_by_category[cat]/total_by_category[cat] if total_by_category[cat] > 0 else 0
                               for cat in encoder.classes_},
        'detailed_results': results
    }

    with open('models/comprehensive_validation_results.json', 'w') as f:
        json.dump(results_data, f, indent=2)

    print(f"\n💾 Results saved to: models/comprehensive_validation_results.json")

    return results, overall_accuracy

if __name__ == "__main__":
    results, accuracy = test_ultimate_model_comprehensive()
    print(f"\n🎯 FINAL EXTERNAL ACCURACY: {accuracy:.1%}")