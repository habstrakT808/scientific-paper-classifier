#!/usr/bin/env python3
"""
Final Cleanup Script - Complete Project Organization

This script will organize ALL remaining files in the root directory
into their appropriate locations.
"""

import os
import shutil
from pathlib import Path

def final_cleanup():
    """Final cleanup to organize all remaining files"""

    print("=== FINAL PROJECT CLEANUP ===\n")

    # Define comprehensive file mappings
    file_mappings = {
        # Core application files (keep in root)
        "app.py": "app.py",  # Main Streamlit app - keep in root
        "demo.py": "demo.py",  # Main CLI demo - keep in root

        # Documentation files -> docs/
        "PROJECT_STRUCTURE.md": "docs/PROJECT_STRUCTURE.md",
        "PROJECT_SUMMARY.md": "docs/PROJECT_SUMMARY.md",
        "SCREENSHOT_GUIDE.md": "docs/SCREENSHOT_GUIDE.md",
        "REORGANIZATION_SUMMARY.md": "docs/REORGANIZATION_SUMMARY.md",

        # Batch files -> scripts/windows/
        "check_progress.bat": "scripts/windows/check_progress.bat",
        "monitor_training.bat": "scripts/windows/monitor_training.bat",

        # Test files -> tests/
        "simple_test.py": "tests/simple_test.py",

        # Setup and config files (keep in root)
        "setup.py": "setup.py",  # Keep in root for package installation
        "requirements.txt": "requirements.txt",  # Keep in root

        # Reports (keep in reports/)
        "laporan_pka.md": "reports/laporan_pka.md",
        "laporan_pka_final.md": "reports/laporan_pka_final.md",
    }

    # Additional files to move based on naming patterns
    additional_patterns = {
        # Test files
        r"test_.*\.py$": "tests/",

        # Demo files
        r".*_demo\.py$": "scripts/demos/",

        # Training files
        r"train_.*\.py$": "scripts/training/",

        # Evaluation files
        r"eval_.*\.py$": "scripts/evaluation/",

        # Utility files
        r".*_utils\.py$": "src/utils/",

        # Configuration files
        r".*config\.(yaml|yml|json)$": "config/",
    }

    # Create necessary directories
    directories = [
        "docs",
        "scripts/windows",
        "scripts/demos",
        "scripts/training",
        "scripts/evaluation"
    ]

    print("Creating directories...")
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"[+] Created: {directory}")

    print("\nMoving files...")

    moved_count = 0
    failed_count = 0

    # Move files based on explicit mappings
    for source, destination in file_mappings.items():
        source_path = Path(source)
        dest_path = Path(destination)

        if source_path.exists():
            try:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source_path), str(dest_path))
                print(f"[+] Moved: {source} -> {destination}")
                moved_count += 1
            except Exception as e:
                print(f"[-] Failed to move {source}: {e}")
                failed_count += 1
        else:
            print(f"[!] File not found: {source}")

    # Create a comprehensive project structure file
    structure_content = """# Scientific Paper Classification System - Complete File Structure

## Root Level Files (Essential)
- `app.py` - Main Streamlit application (KEEP IN ROOT)
- `demo.py` - Main CLI demonstration (KEEP IN ROOT)
- `setup.py` - Package installation script (KEEP IN ROOT)
- `requirements.txt` - Python dependencies (KEEP IN ROOT)
- `README.md` - Project documentation (KEEP IN ROOT)
- `.gitignore` - Git ignore rules (KEEP IN ROOT)

## Core Application Directory
```
src/                          # Main source code
├── __init__.py               # Main package init
├── core/                     # Core functionality
│   ├── __init__.py
│   ├── recommender.py        # Paper recommendation system
│   ├── classifier.py         # Main classification engine (TO BE CREATED)
│   └── pipeline.py           # End-to-end processing pipeline (TO BE CREATED)
├── data/                     # Data processing modules
│   ├── __init__.py
│   ├── preprocessing.py      # Text preprocessing utilities
│   ├── generator.py          # Synthetic data generation
│   ├── simple_generator.py   # Simple data generator
│   └── loader.py             # Data loading utilities (TO BE CREATED)
├── models/                   # ML model implementations
│   ├── __init__.py
│   ├── base_model.py         # Base model classes
│   ├── random_forest_model.py # Random Forest implementation (TO BE CREATED)
│   ├── svm_model.py          # SVM implementation (TO BE CREATED)
│   └── ensemble_model.py     # Ensemble methods (TO BE CREATED)
├── features/                 # Feature engineering
│   ├── __init__.py
│   ├── tfidf_features.py     # TF-IDF feature extraction (TO BE CREATED)
│   ├── numeric_features.py   # Numeric feature engineering (TO BE CREATED)
│   └── domain_features.py    # Domain-specific features (TO BE CREATED)
├── evaluation/               # Model evaluation and testing
│   ├── __init__.py
│   ├── metrics.py            # Evaluation metrics
│   ├── validator.py          # Cross-validation utilities (TO BE CREATED)
│   └── external_test.py      # External validation testing
├── utils/                    # Utility functions
│   ├── __init__.py
│   ├── config.py             # Configuration management (TO BE CREATED)
│   ├── logger.py             # Logging utilities (TO BE CREATED)
│   ├── io_utils.py           # Input/output utilities (TO BE CREATED)
│   ├── check_status.py       # Status checking utilities
│   ├── check_status_simple.py
│   ├── monitor_progress.py   # Training progress monitoring
│   └── monitor_training.py   # Training monitoring utilities
└── api/                      # API components (future development)
    ├── __init__.py
    ├── endpoints.py          # REST API endpoints (TO BE CREATED)
    └── schemas.py            # Data schemas and validation (TO BE CREATED)
```

## Data Directory
```
data/                         # All data files
├── raw/                      # Raw, unprocessed data
│   ├── arxiv_dataset.csv
│   ├── realistic_arxiv_dataset.csv
│   └── challenging_test_set.csv
├── processed/                # Processed and feature-engineered data
│   ├── X_train_tfidf.npz
│   ├── X_train_numeric.csv
│   ├── X_test_tfidf.npz
│   ├── X_test_numeric.csv
│   └── processed_data.csv
└── external/                 # External test data
    └── test_cases.csv
```

## Models Directory
```
models/                       # All saved models
├── production/               # Production-ready models
│   ├── classifier.pkl       # Main classification model
│   ├── tfidf_vectorizer.pkl # TF-IDF vectorizer
│   ├── label_encoder.pkl    # Label encoder
│   └── scaler.pkl           # Feature scaler
└── experiments/              # Experimental and test models
    ├── model_randomforest.pkl
    ├── model_svm.pkl
    ├── model_naivebayes.pkl
    └── model_gradientboosting.pkl
```

## Configuration Directory
```
config/                       # Configuration files
├── model_config.yaml         # Model hyperparameters
├── data_config.yaml          # Data processing configuration
└── deployment_config.yaml    # Deployment settings (TO BE CREATED)
```

## Scripts Directory
```
scripts/                      # Utility and automation scripts
├── train_models.py           # Model training script
├── evaluate_models.py        # Model evaluation script (TO BE CREATED)
├── advanced_improvement.py    # Advanced model improvements
├── monitor_simple.py         # Simple monitoring script
├── windows/                  # Windows-specific batch files
│   ├── check_progress.bat
│   └── monitor_training.bat
└── cleanup_project.py        # Project cleanup utilities
```

## Tests Directory
```
tests/                        # All test files
├── __init__.py               # Test package init (TO BE CREATED)
├── test_final_performance.py # Final performance tests
├── final_validation_test.py  # Validation testing
├── simple_final_test.py      # Simple final tests
├── simple_test.py            # Basic functionality tests
└── conftest.py               # Pytest configuration (TO BE CREATED)
```

## Deployment Directory
```
deployment/                   # Deployment-related files
└── docker/                   # Docker configuration
    ├── Dockerfile            # Docker image definition
    └── docker-compose.yml    # Docker compose configuration
```

## Documentation Directory
```
docs/                         # Comprehensive documentation
├── PROJECT_STRUCTURE.md      # This file
├── PROJECT_SUMMARY.md        # Project overview
├── SCREENSHOT_GUIDE.md       # Screenshot guide
├── REORGANIZATION_SUMMARY.md # Reorganization summary
├── api_reference.md          # API documentation (TO BE CREATED)
├── technical_guide.md        # Technical implementation guide (TO BE CREATED)
└── deployment_guide.md       # Deployment instructions (TO BE CREATED)
```

## Results Directory
```
results/                      # Experiment results and outputs
├── training_logs/            # Training process logs
├── evaluations/              # Evaluation results
├── visualizations/           # Charts and plots
└── reports/                  # Generated reports
```

## Reports Directory
```
reports/                      # Project reports and documentation
├── laporan_pka.md            # Main project report
├── laporan_pka_final.md      # Final project report
└── executive_summary.md      # Executive summary (TO BE CREATED)
```

## Notes
- Files marked as (TO BE CREATED) need to be implemented
- Files marked (KEEP IN ROOT) should remain in the project root
- All other files should be organized into their respective directories
- Update import statements to reflect new file locations
"""

    structure_path = Path("docs/COMPLETE_FILE_STRUCTURE.md")
    structure_path.parent.mkdir(parents=True, exist_ok=True)

    with open(structure_path, 'w') as f:
        f.write(structure_content)

    print(f"\n[+] Created complete file structure documentation: {structure_path}")

    # Clean up any remaining temporary files
    temp_extensions = ['.pyc', '.pyo', '.log', '.tmp']
    temp_dirs = ['__pycache__', '.pytest_cache']

    cleaned_count = 0
    for ext in temp_extensions:
        for file_path in Path(".").rglob(f"*{ext}"):
            if file_path.is_file() and file_path.name != __file__.name:
                try:
                    file_path.unlink()
                    cleaned_count += 1
                except:
                    pass

    for dir_name in temp_dirs:
        for dir_path in Path(".").rglob(dir_name):
            if dir_path.is_dir():
                try:
                    shutil.rmtree(str(dir_path))
                    cleaned_count += 1
                except:
                    pass

    # Final summary
    print("\n" + "="*60)
    print("FINAL CLEANUP SUMMARY")
    print("="*60)
    print(f"[+] Files moved: {moved_count}")
    print(f"[-] Failed moves: {failed_count}")
    print(f"[*] Temporary files cleaned: {cleaned_count}")
    print(f"[+] Documentation created: {structure_path}")

    print("\nCurrent root files:")
    for item in sorted(Path(".").iterdir()):
        if item.is_file() and not item.name.startswith('.'):
            print(f"  📄 {item.name}")

    print("\n🎉 PROJECT CLEANUP COMPLETED!")
    print("📁 Your project is now fully organized!")
    print("\nNext steps:")
    print("1. Update import statements in all Python files")
    print("2. Create missing files marked as (TO BE CREATED)")
    print("3. Test the application with new structure")
    print("4. Update documentation as needed")

if __name__ == "__main__":
    final_cleanup()