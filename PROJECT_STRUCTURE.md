# Project Structure

Struktur project yang sudah diorganisir dan rapi.

## 📁 Struktur Direktori

```
project_pka/
├── 📄 app.py                    # Main Streamlit application (Ultimate Model)
├── 📄 demo.py                   # CLI demo script
├── 📄 setup.py                  # Package setup
├── 📄 requirements.txt          # Python dependencies
├── 📄 README.md                 # Project documentation
│
├── 📁 src/                      # Source code utama
│   ├── 📁 core/                 # Core functionality
│   │   ├── classifier.py       # Classification engine
│   │   ├── recommender.py      # Recommendation system
│   │   └── pipeline.py         # End-to-end pipeline
│   │
│   ├── 📁 data/                 # Data processing
│   │   ├── generator.py        # Main data generator
│   │   ├── preprocessing.py    # Text preprocessing
│   │   ├── simple_generator.py # Simple generator
│   │   ├── data_generator.py   # Legacy generator
│   │   ├── enhanced_data_generator.py
│   │   ├── large_dataset_generator.py
│   │   └── realistic_dataset_generator.py
│   │
│   ├── 📁 models/               # ML models
│   │   ├── base_model.py       # Base model class
│   │   ├── ultimate_model.py   # Ultimate model trainer
│   │   ├── improved_models.py  # Improved models
│   │   └── realistic_models.py # Realistic models
│   │
│   ├── 📁 evaluation/           # Model evaluation
│   │   ├── metrics.py          # Evaluation metrics
│   │   └── external_test.py   # External validation
│   │
│   ├── 📁 features/             # Feature engineering
│   │   └── __init__.py
│   │
│   ├── 📁 utils/                # Utilities
│   │   ├── check_status.py
│   │   ├── check_status_simple.py
│   │   ├── monitor_progress.py
│   │   └── monitor_training.py
│   │
│   └── 📁 api/                  # API components
│       └── __init__.py
│
├── 📁 scripts/                   # Utility scripts
│   ├── 📁 visualization/        # Visualization scripts
│   │   ├── create_*.py         # 16 visualization scripts
│   │   ├── run_all_visualizations.py
│   │   └── README.md
│   │
│   ├── 📁 demos/                 # Demo scripts
│   │   ├── demo_simple.py
│   │   ├── demo_non_interactive.py
│   │   ├── demo_output.txt
│   │   └── app_streamlit.py    # Simple classifier demo
│   │
│   ├── 📁 windows/               # Windows scripts
│   │   ├── run_streamlit.bat
│   │   ├── run_streamlit.sh
│   │   ├── check_progress.bat
│   │   └── monitor_training.bat
│   │
│   ├── train_models.py          # Model training
│   ├── train_text_only.py       # Text-only training
│   ├── advanced_improvement.py  # Advanced improvements
│   ├── monitor_simple.py         # Simple monitoring
│   ├── cleanup_project.py       # Project cleanup
│   └── final_cleanup.py         # Final cleanup
│
├── 📁 tests/                     # Test files
│   ├── simple_final_test.py    # Simple final test
│   ├── test_final_performance.py
│   ├── test_mdpi_papers.py
│   ├── test_classifier.py
│   └── ... (10 test files)
│
├── 📁 data/                      # Data files
│   ├── 📁 raw/                  # Raw datasets
│   │   ├── arxiv_dataset.csv
│   │   ├── realistic_arxiv_dataset.csv
│   │   └── ... (6 CSV files)
│   │
│   ├── 📁 processed/            # Processed data
│   │   ├── X_train_tfidf.npz
│   │   ├── X_train_numeric.csv
│   │   └── ... (9 files)
│   │
│   └── 📁 processed_realistic/  # Realistic processed data
│       └── ... (8 files)
│
├── 📁 models/                    # Trained models
│   ├── 📁 production/           # Production models
│   │   ├── classifier.pkl
│   │   ├── label_encoder.pkl
│   │   └── tfidf_vectorizer.pkl
│   │
│   ├── 📁 experiments/          # Experimental models
│   │   └── ... (5 model files)
│   │
│   ├── model_ultimate_best.pkl  # Ultimate model
│   ├── label_encoder_ultimate.pkl
│   ├── tfidf_ultimate.pkl
│   ├── scaler_ultimate.pkl
│   └── ... (other model files)
│
├── 📁 images/                    # Generated visualizations
│   ├── literature_review_comparison.png
│   ├── recommendation_performance_comparison.png
│   ├── synthetic_data_generation.png
│   └── ... (16 PNG files)
│
├── 📁 config/                    # Configuration files
│   ├── data_config.yaml
│   └── model_config.yaml
│
├── 📁 docs/                      # Documentation
│   ├── PROJECT_STRUCTURE.md
│   ├── PROJECT_SUMMARY.md
│   ├── SCREENSHOT_GUIDE.md
│   └── ...
│
├── 📁 reports/                   # Project reports
│   ├── laporan_pka.md
│   └── TUGAS 2 - KELOMPOK 8.docx.md
│
├── 📁 notebooks/                 # Jupyter notebooks
│   └── EDA.ipynb
│
├── 📁 results/                   # Results and outputs
│   ├── evaluations/
│   ├── training_logs/
│   └── visualizations/
│
└── 📁 deployment/                # Deployment configs
    ├── docker/
    └── kubernetes/
```

## 📝 Catatan Penting

### File Utama di Root
- `app.py` - Streamlit app dengan Ultimate Model
- `demo.py` - CLI demo script
- `requirements.txt` - Dependencies
- `README.md` - Dokumentasi utama

### Scripts Organization
- **`scripts/visualization/`** - Semua script untuk generate visualisasi (16 scripts)
- **`scripts/demos/`** - Demo scripts dan app_streamlit.py
- **`scripts/windows/`** - Windows batch files dan shell scripts

### Data Organization
- **`data/raw/`** - Semua dataset mentah
- **`data/processed/`** - Data yang sudah diproses
- **`data/processed_realistic/`** - Data realistic yang diproses

### Models Organization
- **`models/production/`** - Model production-ready
- **`models/experiments/`** - Model eksperimen
- **`models/`** - Model ultimate dan komponennya

## 🚀 Cara Menggunakan

### Menjalankan Streamlit App
```bash
# Windows
scripts/windows/run_streamlit.bat

# Linux/Mac
scripts/windows/run_streamlit.sh

# Atau langsung
streamlit run app.py
```

### Menjalankan CLI Demo
```bash
python demo.py
```

### Generate Semua Visualisasi
```bash
python scripts/visualization/run_all_visualizations.py
```

### Generate Visualisasi Spesifik
```bash
python scripts/visualization/create_literature_review_comparison.py
```

## 📊 File Statistics

- **Total Python Files**: ~66 files
- **Visualization Scripts**: 16 files
- **Test Files**: 10 files
- **Model Files**: 15+ files
- **Data Files**: 20+ files

## ✅ Reorganisasi Selesai

Struktur project sudah diorganisir dengan baik:
- ✅ Semua `create_*.py` dipindah ke `scripts/visualization/`
- ✅ Demo files dipindah ke `scripts/demos/`
- ✅ Test files di root dipindah ke `tests/`
- ✅ Data generator files dipindah ke `src/data/`
- ✅ Model files dipindah ke `src/models/`
- ✅ Script files dipindah ke `scripts/windows/`
- ✅ Duplikat file diorganisir

