#!/usr/bin/env python3
"""
Test script for the improved SimplePaperClassifier
Testing with typical MDPI paper samples
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts', 'demos'))
from app_streamlit import SimplePaperClassifier

def test_classifier():
    classifier = SimplePaperClassifier()

    # Test samples from different MDPI categories
    test_papers = [
        {
            'title': 'Deep Learning Approach for Image Recognition in Medical Diagnosis',
            'abstract': 'This paper presents a novel convolutional neural network architecture for medical image analysis using artificial intelligence and machine learning techniques.',
            'expected': 'Computer Science'
        },
        {
            'title': 'Mathematical Analysis of Differential Equations in Population Dynamics',
            'abstract': 'We provide a rigorous mathematical proof for the existence and uniqueness of solutions to nonlinear differential equations using calculus and optimization theory.',
            'expected': 'Mathematics'
        },
        {
            'title': 'Quantum Computing Applications in Cryptography and Security',
            'abstract': 'An investigation into quantum mechanics principles applied to computational problems, focusing on quantum entanglement and superposition in cryptographic systems.',
            'expected': 'Physics'
        },
        {
            'title': 'CRISPR-Cas9 Gene Editing: Molecular Biology and Genetic Engineering Applications',
            'abstract': 'This study explores the molecular mechanisms of CRISPR-Cas9 in genome editing, focusing on DNA repair pathways and genetic modification techniques in cells.',
            'expected': 'Biology'
        },
        {
            'title': 'Sustainable Materials Engineering for Green Construction',
            'abstract': 'Design and manufacturing of composite materials for civil engineering applications, including structural analysis and process optimization in construction.',
            'expected': 'Engineering'
        }
    ]

    print("=== Testing Improved SimplePaperClassifier ===\n")

    correct = 0
    total = len(test_papers)

    for i, paper in enumerate(test_papers, 1):
        predicted, confidence = classifier.classify(paper)
        expected = paper['expected']

        status = "CORRECT" if predicted == expected else "INCORRECT"

        print(f"Test {i}: {status}")
        print(f"Title: {paper['title'][:60]}...")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")
        print(f"Confidence: {confidence:.2%}")
        print("-" * 50)

        if predicted == expected:
            correct += 1

    accuracy = correct / total * 100
    print(f"\nOverall Accuracy: {accuracy:.1f}% ({correct}/{total})")

    return accuracy

if __name__ == "__main__":
    test_classifier()