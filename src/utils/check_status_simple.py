#!/usr/bin/env python3
"""
Simple training status checker
"""

import os

def check_status():
    print("TRAINING STATUS CHECK")
    print("=" * 30)

    # Check model files
    files_to_check = [
        'models/model_text_only_randomforest.pkl',
        'models/tfidf_text_only.pkl'
    ]

    print("Model files:")
    for file_path in files_to_check:
        status = "EXISTS" if os.path.exists(file_path) else "NOT FOUND"
        print(f"  {file_path}: {status}")

    if all(os.path.exists(f) for f in files_to_check):
        print("\n[COMPLETED] Text-only model is ready!")
        print("Run: python train_text_only.py")
    else:
        print("\n[IN PROGRESS] Training still running...")
        print("Please wait for completion")

if __name__ == "__main__":
    check_status()