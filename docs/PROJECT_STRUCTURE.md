# Scientific Paper Classification System - Struktur Direktori

## Struktur Project yang Direkomendasikan

```
project_pka/
├── README.md                          # Documentation utama project
├── requirements.txt                   # Dependencies Python
├── .gitignore                         # File yang diabaikan Git
├── setup.py                          # Setup file untuk distribusi
│
├── app.py                             # Main Streamlit application
├── demo.py                            # Demo CLI untuk presentasi
│
├── src/                               # Source code utama
│   ├── __init__.py                    # Init file
│   │
│   ├── core/                          # Core functionality
│   │   ├── __init__.py
│   │   ├── classifier.py              # Sistem klasifikasi utama
│   │   ├── recommender.py             # Sistem rekomendasi
│   │   └── pipeline.py                # End-to-end pipeline
│   │
│   ├── data/                          # Data processing modules
│   │   ├── __init__.py
│   │   ├── generator.py               # Synthetic data generation
│   │   ├── preprocessing.py           # Text preprocessing
│   │   ├── loader.py                  # Data loading utilities
│   │   └── validation.py              # Data validation
│   │
│   ├── models/                        # ML model implementations
│   │   ├── __init__.py
│   │   ├── base_model.py              # Base model class
│   │   ├── random_forest_model.py     # RF implementation
│   │   ├── svm_model.py               # SVM implementation
│   │   ├── ensemble_model.py          # Ensemble methods
│   │   └── model_utils.py             # Model utilities
│   │
│   ├── features/                      # Feature engineering
│   │   ├── __init__.py
│   │   ├── tfidf_features.py          # TF-IDF feature extraction
│   │   ├── numeric_features.py        # Numeric feature engineering
│   │   └── domain_features.py         # Domain-specific features
│   │
│   ├── evaluation/                    # Model evaluation
│   │   ├── __init__.py
│   │   ├── metrics.py                 # Evaluation metrics
│   │   ├── validator.py               # Cross-validation
│   │   └── external_test.py           # External testing
│   │
│   ├── utils/                         # Utility functions
│   │   ├── __init__.py
│   │   ├── logger.py                  # Logging utilities
│   │   ├── config.py                  # Configuration management
│   │   ├── io_utils.py                # Input/output utilities
│   │   └── visualization.py           # Visualization helpers
│   │
│   └── api/                           # API modules (future)
│       ├── __init__.py
│       ├── endpoints.py               # API endpoints
│       └── schemas.py                 # Data schemas
│
├── data/                              # Data files
│   ├── raw/                           # Raw datasets
│   │   ├── arxiv_dataset.csv
│   │   ├── challenging_test_set.csv
│   │   └── realistic_arxiv_dataset.csv
│   │
│   ├── processed/                     # Processed data
│   │   ├── X_train_tfidf.npz
│   │   ├── X_train_numeric.csv
│   │   ├── X_test_tfidf.npz
│   │   ├── X_test_numeric.csv
│   │   └── processed_data.csv
│   │
│   └── external/                      # External test data
│       ├── real_papers.json
│       └── test_cases.csv
│
├── models/                            # Saved models
│   ├── production/                    # Production-ready models
│   │   ├── classifier.pkl
│   │   ├── tfidf_vectorizer.pkl
│   │   ├── label_encoder.pkl
│   │   └── scaler.pkl
│   │
│   ├── experiments/                   # Experimental models
│   │   ├── model_randomforest.pkl
│   │   ├── model_svm.pkl
│   │   ├── model_naivebayes.pkl
│   │   └── model_gradientboosting.pkl
│   │
│   └── metadata/                      # Model metadata
│       ├── performance_metrics.json
│       ├── training_history.json
│       └── model_info.json
│
├── notebooks/                         # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_model_evaluation.ipynb
│   └── 05_deployment_preparation.ipynb
│
├── tests/                             # Unit tests
│   ├── __init__.py
│   ├── test_classifier.py
│   ├── test_recommender.py
│   ├── test_preprocessing.py
│   └── test_models.py
│
├── scripts/                           # Utility scripts
│   ├── setup_environment.py           # Environment setup
│   ├── train_models.py                # Model training script
│   ├── evaluate_models.py             # Model evaluation
│   └── deploy_models.py               # Deployment script
│
├── config/                            # Configuration files
│   ├── model_config.yaml              # Model parameters
│   ├── data_config.yaml               # Data configuration
│   └── deployment_config.yaml         # Deployment settings
│
├── docs/                              # Documentation
│   ├── api_reference.md               # API documentation
│   ├── user_guide.md                  # User guide
│   ├── technical_guide.md             # Technical implementation
│   └── deployment_guide.md            # Deployment guide
│
├── results/                           # Experiment results
│   ├── training_logs/                 # Training logs
│   ├── evaluations/                   # Evaluation results
│   ├── visualizations/                # Charts and plots
│   └── reports/                       # Generated reports
│
├── deployment/                        # Deployment files
│   ├── docker/                        # Docker files
│   │   ├── Dockerfile
│   │   └── docker-compose.yml
│   │
│   ├── kubernetes/                    # K8s configs (future)
│   └── cloud/                         # Cloud deployment configs
│
└── reports/                           # Project reports
    ├── laporan_pka.md                 # Main report
    ├── presentation.md                # Presentation slides
    └── executive_summary.md           # Executive summary
```

## Alasan Struktur Ini:

1. **Separation of Concerns**: Setiap module memiliki tanggung jawab spesifik
2. **Scalability**: Mudah untuk menambah fitur baru tanpa mengganggu yang existing
3. **Maintainability**: Code lebih mudah ditemukan dan dimodifikasi
4. **Testing**: Dedicated folder untuk unit tests
5. **Deployment**: Siap untuk production deployment
6. **Documentation**: Dokumentasi terorganisir dengan baik
7. **Experiments**: Hasil eksperimen terpisah dari production code
8. **Configuration**: Konfigurasi terpusat dan version-controlled

## Migration Plan:

1. **Phase 1**: Buat struktur direktori baru
2. **Phase 2**: Pindahkan dan refactoring file Python
3. **Phase 3**: Reorganisasi data files
4. **Phase 4**: Update import statements
5. **Phase 5**: Update configuration files
6. **Phase 6**: Testing dan validation