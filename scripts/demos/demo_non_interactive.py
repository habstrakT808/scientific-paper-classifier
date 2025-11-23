#!/usr/bin/env python3
"""
Non-interactive demo for testing - outputs to file
"""

import sys
from demo import CLIClassifier, print_header, print_classification_result, print_performance_metrics

def main():
    """Run non-interactive demo with sample inputs"""
    
    # Redirect output to file
    output_file = 'demo_output.txt'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        # Save original stdout
        original_stdout = sys.stdout
        sys.stdout = f
        
        try:
            print_header()
            
            # Initialize classifier
            classifier = CLIClassifier()
            
            if classifier.model is None:
                return
            
            # Print performance metrics
            print_performance_metrics()
            
            # Sample classification
            print("\n" + "=" * 70)
            print("  SAMPLE CLASSIFICATION")
            print("=" * 70)
            print("\n📄 Paper Title: Deep Learning for Natural Language Processing")
            print("📝 Abstract: This paper presents a novel approach to natural language processing")
            print("using deep neural networks and transformer architectures. We demonstrate")
            print("state-of-the-art performance on multiple benchmark datasets.")
            print("\n🔍 Classifying paper...")
            
            title = "Deep Learning for Natural Language Processing"
            abstract = "This paper presents a novel approach to natural language processing using deep neural networks and transformer architectures. We demonstrate state-of-the-art performance on multiple benchmark datasets."
            
            category, confidence, probabilities = classifier.classify(title, abstract)
            
            if category:
                print_classification_result(title, abstract, category, confidence, probabilities)
            
            # Another example
            print("\n" + "-" * 70)
            print("\n📄 Paper Title: Quantum Mechanics and Particle Physics")
            print("📝 Abstract: We investigate quantum field theory and particle interactions")
            print("in high-energy physics experiments. Our results provide new insights")
            print("into fundamental particle behavior.")
            print("\n🔍 Classifying paper...")
            
            title2 = "Quantum Mechanics and Particle Physics"
            abstract2 = "We investigate quantum field theory and particle interactions in high-energy physics experiments. Our results provide new insights into fundamental particle behavior."
            
            category2, confidence2, probabilities2 = classifier.classify(title2, abstract2)
            
            if category2:
                print_classification_result(title2, abstract2, category2, confidence2, probabilities2)
            
            # Summary
            print("\n" + "=" * 70)
            print("  DEMO SUMMARY")
            print("=" * 70)
            print(f"\n✅ Total Classifications: 2")
            print("✅ Demo completed successfully!")
            print("\n" + "=" * 70)
        
        finally:
            # Restore stdout
            sys.stdout = original_stdout
    
    print(f"Demo output saved to: {output_file}")

if __name__ == "__main__":
    main()

