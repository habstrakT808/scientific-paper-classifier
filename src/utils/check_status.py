#!/usr/bin/env python3
"""
Quick training status checker for text-only model
"""

import os
import time
import psutil

def check_training_status():
    print("TEXT-ONLY MODEL TRAINING STATUS")
    print("=" * 40)

    # Check for model files
    model_files = [
        'models/model_text_only_randomforest.pkl',
        'models/tfidf_text_only.pkl'
    ]

    print("Model file status:")
    for file_path in model_files:
        exists = "[OK]" if os.path.exists(file_path) else "[NOT FOUND]"
        print(f"  {file_path}: {exists}")

    # Check if training process is running
    print("\nTraining process status:")
    try:
        # Look for Python processes that might be training
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            try:
                cmdline = ' '.join(proc.info['cmdline'] or [])
                if 'train_text_only.py' in cmdline:
                    print(f"  ✓ Training process running (PID: {proc.info['pid']})")
                    print(f"    Command: {cmdline}")
                    break
            except:
                continue
        else:
            print("  ✗ No training process found")
    except Exception as e:
        print(f"  ? Error checking processes: {e}")

    # Check memory usage
    print("\nMemory usage:")
    try:
        memory = psutil.virtual_memory()
        print(f"  Total: {memory.total / (1024**3):.1f} GB")
        print(f"  Used: {memory.used / (1024**3):.1f} GB ({memory.percent:.1f}%)")
        print(f"  Available: {memory.available / (1024**3):.1f} GB")
    except Exception as e:
        print(f"  Error: {e}")

    print("\nSTATUS:")
    if all(os.path.exists(f) for f in model_files):
        print("✓ TRAINING COMPLETED - Model files ready")
        print("Run: python train_text_only.py (to test)")
    else:
        print("⏳ TRAINING IN PROGRESS...")
        print("Please wait - text-only training takes time")
        print("Expected duration: 10-30 minutes for 50,000 papers")

if __name__ == "__main__":
    check_training_status()