#!/usr/bin/env python3
"""
Simple Demo script for Scientific Paper Classification and Recommendation System
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def main():
    """Simple demo function"""
    print("SCIENTIFIC PAPER CLASSIFICATION & RECOMMENDATION SYSTEM")
    print("SIMPLE DEMO")
    print("=" * 60)

    try:
        # Test data generation
        print("\n1. Testing Data Generation...")
        from src.data_generator import ArxivDataGenerator
        generator = ArxivDataGenerator()
        df = generator.generate_dataset(num_papers=100)
        print(f"   Generated {len(df)} papers")
        print(f"   Categories: {df['category'].nunique()}")
        print(f"   Sample: {df.iloc[0]['title']}")

        # Test preprocessing
        print("\n2. Testing Preprocessing...")
        from src.preprocessing import TextPreprocessor
        preprocessor = TextPreprocessor()
        sample_text = df.iloc[0]['abstract']
        processed = preprocessor.preprocess_text(sample_text)
        print(f"   Original length: {len(sample_text)}")
        print(f"   Processed length: {len(processed)}")

        # Test recommendation system
        print("\n3. Testing Recommendation System...")
        from src.recommendation import PaperRecommender
        recommender = PaperRecommender()
        recommender.load_data()
        recommender.compute_similarity_matrix()
        recommendations = recommender.get_recommendations_by_text("machine learning", 3)
        print(f"   Found {len(recommendations)} recommendations")
        if len(recommendations) > 0:
            print(f"   Top recommendation: {recommendations.iloc[0]['title']}")

        print("\n" + "=" * 60)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("All system components are working correctly.")

    except Exception as e:
        print(f"\nError: {str(e)}")
        print("Please check dependencies and data files.")

if __name__ == "__main__":
    main()