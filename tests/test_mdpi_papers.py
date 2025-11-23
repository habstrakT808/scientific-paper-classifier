#!/usr/bin/env python3
"""
Test script with realistic MDPI paper samples
Testing classification accuracy with diverse scientific papers
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts', 'demos'))
from app_streamlit import SimplePaperClassifier

def test_mdpi_papers():
    classifier = SimplePaperClassifier()

    # Realistic MDPI paper samples from various categories
    test_papers = [
        # Computer Science Papers
        {
            'title': 'Understanding Consumer Perception and Acceptance of AI Art Through Eye Tracking and Bidirectional Encoder Representations from Transformers-Based Sentiment Analysis',
            'abstract': 'This study explores how consumers perceive artificial intelligence-generated artwork using advanced eye-tracking technology combined with BERT-based sentiment analysis. We developed a deep learning framework to analyze visual attention patterns and emotional responses to AI art versus human-created art. The computational analysis reveals significant differences in gaze patterns and sentiment scores.',
            'expected': 'Computer Science',
            'source': 'Journal of Eye Movement Research'
        },
        {
            'title': 'Intelligent Standalone Eye Blinking Monitoring System for Computer Users',
            'abstract': 'We present an artificial intelligence-powered system for monitoring eye blinking behavior in computer users to prevent digital eye strain. The system uses machine learning algorithms to detect blinking patterns and provide real-time feedback. Our deep learning model achieves 95% accuracy in blink detection and reduces eye strain symptoms by 78% in user testing.',
            'expected': 'Computer Science',
            'source': 'Journal of Eye Movement Research'
        },
        {
            'title': 'Big Data and Cognitive Computing for Fake Account Detection in Social Networks',
            'abstract': 'This paper presents a novel approach using big data analytics and cognitive computing to detect fraudulent accounts on social media platforms. Our machine learning algorithm processes millions of user profiles and behavioral patterns to identify suspicious activities with 92% precision. The system combines natural language processing with network analysis.',
            'expected': 'Computer Science',
            'source': 'Big Data and Cognitive Computing'
        },

        # Mathematics Papers
        {
            'title': 'Mathematical Analysis of Nonlinear Differential Equations in Population Dynamics',
            'abstract': 'We provide rigorous mathematical proofs for the existence and uniqueness of solutions to nonlinear differential equations using calculus and optimization theory. The mathematical framework combines real analysis with probability theory to model population growth patterns. Our theorem extends existing results in the field of dynamical systems.',
            'expected': 'Mathematics',
            'source': 'Mathematics'
        },
        {
            'title': 'Statistical Analysis of Climate Data Using Bayesian Inference and Matrix Computations',
            'abstract': 'This study applies advanced statistical methods including Bayesian probability theory and linear algebra to analyze climate change patterns. We developed new mathematical models using differential equations and optimization techniques. The statistical significance of our results is validated through hypothesis testing and confidence intervals.',
            'expected': 'Mathematics',
            'source': 'Statistics and Probability'
        },
        {
            'title': 'Numerical Solutions of Partial Differential Equations Using Finite Element Methods',
            'abstract': 'We present a comprehensive mathematical framework for solving complex partial differential equations using numerical analysis. The algorithm combines calculus principles with computational mathematics to achieve high accuracy. Our mathematical proof demonstrates convergence and stability of the proposed method.',
            'expected': 'Mathematics',
            'source': 'Applied Mathematics'
        },

        # Physics Papers
        {
            'title': 'Quantum Mechanics Applications in Modern Computing Systems',
            'abstract': 'This paper explores quantum physics principles applied to computational problems, focusing on quantum entanglement and superposition in information processing. We investigate Schrödinger equation solutions for quantum computing architectures. The energy levels and wave functions are analyzed using quantum mechanical calculations.',
            'expected': 'Physics',
            'source': 'Quantum Physics'
        },
        {
            'title': 'Electromagnetic Wave Propagation in Complex Media: A Maxwell Equation Analysis',
            'abstract': 'We present a theoretical analysis of electromagnetic wave behavior using Maxwell equations and quantum mechanical principles. The study examines wave propagation through various materials with different optical properties. Energy conservation and momentum transfer are analyzed using fundamental physics laws.',
            'expected': 'Physics',
            'source': 'Journal of Electromagnetics'
        },
        {
            'title': 'Thermodynamic Analysis of Renewable Energy Systems',
            'abstract': 'This study applies thermodynamics principles to analyze energy conversion in renewable systems. We calculate energy efficiency using the laws of thermodynamics and heat transfer mechanisms. The molecular dynamics of energy carriers are modeled using statistical mechanics.',
            'expected': 'Physics',
            'source': 'Energy Physics'
        },

        # Biology Papers
        {
            'title': 'CRISPR-Cas9 Gene Editing: Molecular Biology and Genetic Engineering Applications',
            'abstract': 'This study explores the molecular mechanisms of CRISPR-Cas9 in genome editing, focusing on DNA repair pathways and genetic modification techniques in living cells. Our research investigates protein-DNA interactions and the evolution of gene editing technologies. The biological implications for treating genetic diseases are profound.',
            'expected': 'Biology',
            'source': 'Molecular Biology'
        },
        {
            'title': 'Microbiome Analysis and its Impact on Human Health: A Metabolomics Study',
            'abstract': 'We present comprehensive analysis of gut microbiota using metagenomics and metabolomics approaches. The study examines bacterial diversity and its relationship to human physiology and disease. Our findings reveal significant correlations between microbial composition and metabolic health outcomes.',
            'expected': 'Biology',
            'source': 'Microbiology'
        },
        {
            'title': 'Protein Structure Prediction Using Deep Learning and Bioinformatics',
            'abstract': 'This research combines bioinformatics with molecular biology to predict protein folding patterns using artificial intelligence. We analyze amino acid sequences and their relationship to three-dimensional protein structures. The biological significance extends to drug discovery and disease treatment.',
            'expected': 'Biology',
            'source': 'Biochemistry'
        },

        # Engineering Papers
        {
            'title': 'Sustainable Materials Engineering for Green Construction',
            'abstract': 'Design and manufacturing of composite materials for civil engineering applications, including structural analysis and process optimization in construction. We focus on renewable energy integration and sustainable design principles in building systems. The materials science aspects include nanotechnology applications in construction.',
            'expected': 'Engineering',
            'source': 'Materials Engineering'
        },
        {
            'title': 'Process Optimization in Chemical Engineering: A Systems Approach',
            'abstract': 'This study presents advanced process control methods for chemical engineering applications. We developed automation systems for manufacturing processes using control theory and signal processing. The industrial applications include pharmaceutical production and petrochemical refining with improved efficiency.',
            'expected': 'Engineering',
            'source': 'Chemical Engineering'
        },
        {
            'title': 'Robotic Systems Design for Industrial Automation',
            'abstract': 'We present innovative mechanical engineering solutions for robotics and automation systems. The design incorporates electrical engineering principles for control systems and materials science for structural components. Our prototype demonstrates improved performance in manufacturing and assembly applications.',
            'expected': 'Engineering',
            'source': 'Mechanical Engineering'
        }
    ]

    print("=== Testing Classifier with Realistic MDPI Papers ===\n")

    correct = 0
    total = len(test_papers)
    category_results = {
        'Computer Science': {'correct': 0, 'total': 0},
        'Mathematics': {'correct': 0, 'total': 0},
        'Physics': {'correct': 0, 'total': 0},
        'Biology': {'correct': 0, 'total': 0},
        'Engineering': {'correct': 0, 'total': 0}
    }

    for i, paper in enumerate(test_papers, 1):
        predicted, confidence = classifier.classify(paper)
        expected = paper['expected']
        category = paper['expected']

        status = "CORRECT" if predicted == expected else "INCORRECT"

        # Update category statistics
        category_results[category]['total'] += 1
        if predicted == expected:
            category_results[category]['correct'] += 1
            correct += 1

        print(f"Test {i}: {status}")
        print(f"Category: {category}")
        print(f"Title: {paper['title'][:80]}...")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")
        print(f"Confidence: {confidence:.2%}")
        print(f"Source: {paper['source']}")
        print("-" * 70)

    overall_accuracy = correct / total * 100
    print(f"\n=== OVERALL RESULTS ===")
    print(f"Total Accuracy: {overall_accuracy:.1f}% ({correct}/{total})")

    print(f"\n=== BY CATEGORY ===")
    for category, results in category_results.items():
        cat_accuracy = results['correct'] / results['total'] * 100 if results['total'] > 0 else 0
        print(f"{category}: {cat_accuracy:.1f}% ({results['correct']}/{results['total']})")

    return overall_accuracy, category_results

def analyze_misclassifications():
    """Analyze common misclassification patterns"""
    print(f"\n=== MISCLASSIFICATION ANALYSIS ===")

    # Test edge cases that commonly cause confusion
    edge_cases = [
        {
            'title': 'Computational Biology: Algorithm Design for DNA Sequence Analysis',
            'abstract': 'Development of efficient algorithms for analyzing genomic data using computer science techniques and machine learning methods for biological research applications.',
            'expected': 'Computer Science',  # Should be CS due to algorithm focus
            'note': 'Algorithm focus vs Biology content'
        },
        {
            'title': 'Mathematical Modeling of Biological Systems',
            'abstract': 'Mathematical equations and statistical methods applied to population dynamics and ecological systems using differential equations and probability theory.',
            'expected': 'Mathematics',  # Should be Math due to math focus
            'note': 'Math methods vs Biology topic'
        },
        {
            'title': 'Engineering Mathematics for Control Systems',
            'abstract': 'Advanced mathematical techniques including calculus and linear algebra applied to control theory and signal processing in engineering applications.',
            'expected': 'Engineering',  # Should be Engineering due to application
            'note': 'Math tools vs Engineering application'
        }
    ]

    classifier = SimplePaperClassifier()

    for case in edge_cases:
        predicted, confidence = classifier.classify(case)
        print(f"\nEdge Case: {case['note']}")
        print(f"Title: {case['title']}")
        print(f"Expected: {case['expected']}")
        print(f"Predicted: {predicted}")
        print(f"Confidence: {confidence:.2%}")
        print(f"Status: {'CORRECT' if predicted == case['expected'] else 'MISCLASSIFIED'}")

if __name__ == "__main__":
    accuracy, category_results = test_mdpi_papers()
    analyze_misclassifications()

    print(f"\n=== RECOMMENDATIONS ===")
    if accuracy < 80:
        print("❌ Low accuracy detected. Classifier needs significant improvement.")
    elif accuracy < 90:
        print("⚠️ Moderate accuracy. Some improvements needed.")
    else:
        print("✅ Good accuracy achieved. Minor refinements possible.")

    # Identify problematic categories
    for category, results in category_results.items():
        cat_accuracy = results['correct'] / results['total'] * 100 if results['total'] > 0 else 0
        if cat_accuracy < 80:
            print(f"⚠️ {category} category needs improvement ({cat_accuracy:.1f}% accuracy)")