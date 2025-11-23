#!/usr/bin/env python3
"""
Script untuk menjalankan semua visualization scripts sekaligus
"""

import os
import subprocess
import sys

def run_all_visualizations():
    """Run all visualization scripts"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    visualization_scripts = [
        'create_literature_review_comparison.py',
        'create_recommendation_performance_comparison.py',
        'create_synthetic_data_generation_visualization.py',
        'create_preprocessing_pipeline_flowchart.py',
        'create_feature_engineering_pipeline.py',
        'create_data_balancing_visualization.py',
        'create_model_evolution_chart.py',
        'create_training_pipeline_architecture.py',
        'create_bias_elimination_comparison.py',
        'create_model_training_performance.py',
        'create_model_performance_evolution.py',
        'create_external_validation_results.py',
        'create_per_category_accuracy.py',
        'create_bias_elimination_visualization.py',
        'create_external_test_case_matrix.py',
        'create_cli_demo_visualization.py',
    ]
    
    print("=" * 70)
    print("Running All Visualization Scripts")
    print("=" * 70)
    print()
    
    success_count = 0
    failed_count = 0
    
    for script in visualization_scripts:
        script_path = os.path.join(script_dir, script)
        if os.path.exists(script_path):
            print(f"Running {script}...")
            try:
                result = subprocess.run(
                    [sys.executable, script_path],
                    cwd=os.path.dirname(script_dir),  # Run from project root
                    capture_output=True,
                    text=True,
                    timeout=60
                )
                if result.returncode == 0:
                    print(f"  ✓ Success: {script}")
                    success_count += 1
                else:
                    print(f"  ✗ Failed: {script}")
                    print(f"    Error: {result.stderr[:200]}")
                    failed_count += 1
            except Exception as e:
                print(f"  ✗ Error running {script}: {e}")
                failed_count += 1
            print()
        else:
            print(f"  ⚠ Script not found: {script}")
            failed_count += 1
    
    print("=" * 70)
    print(f"Summary: {success_count} succeeded, {failed_count} failed")
    print("=" * 70)
    
    if failed_count == 0:
        print("\n✅ All visualizations generated successfully!")
        print(f"📁 Images saved to: images/")
    else:
        print(f"\n⚠️  {failed_count} visualization(s) failed. Please check errors above.")

if __name__ == "__main__":
    run_all_visualizations()

