#!/usr/bin/env python3
"""
Check current training status
"""

import os

def check_status():
    print("TRAINING STATUS")
    print("=" * 30)

    # Check realistic model files
    realistic_files = [
        'models/model_realistic_best.pkl',
        'models/label_encoder_realistic.pkl',
        'models/tfidf_realistic.pkl'
    ]

    print("Realistic model files:")
    all_realistic_ready = True
    for file_path in realistic_files:
        exists = "READY" if os.path.exists(file_path) else "NOT FOUND"
        print(f"  {file_path}: {exists}")
        if not os.path.exists(file_path):
            all_realistic_ready = False

    print("\nNext Steps:")
    if all_realistic_ready:
        print("✓ REALISTIC MODEL TRAINING COMPLETED!")
        print("✓ Ready for testing with external data")
        print("✓ Run: python train_realistic_model.py (for testing)")
        print("✓ Model should achieve 60-90% external accuracy")
    else:
        print("⏳ REALISTIC MODEL TRAINING IN PROGRESS...")
        print("⏳ Please wait for completion")
        print("⏳ Expected completion: 5-10 more minutes")

    # Check if data files exist
    if os.path.exists('data/realistic_arxiv_dataset.csv'):
        print("✓ Realistic dataset ready")
    else:
        print("✗ Dataset not found")

if __name__ == "__main__":
    check_status()