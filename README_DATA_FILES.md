# 📦 Data Files & Model Files

## ⚠️ Important Note

File-file berikut **TIDAK** di-commit ke GitHub karena ukurannya terlalu besar (>100MB):

### Large Files Excluded:
- `models/cosine_similarity_matrix.npy` (190.73 MB)
- `data/processed_realistic/y_test.npy`
- `data/processed_realistic/y_train.npy`
- Semua file `.pkl` (model files)
- Semua file `.csv` (data files)
- Semua file `.npz` (sparse matrices)

## 🔧 Cara Mendapatkan File-File Ini:

### 1. Generate Data Files
```bash
# Generate synthetic data
python src/data/generator.py

# Generate realistic data
python src/data/realistic_dataset_generator.py
```

### 2. Train Models
```bash
# Train ultimate model
python src/models/ultimate_model.py

# Train other models
python scripts/train_models.py
```

### 3. Generate Similarity Matrix
```bash
# Similarity matrix akan otomatis dibuat saat menjalankan:
python app.py
# atau
python demo.py
```

## 📝 File yang Tersedia di Repository:

✅ **Source Code**: Semua file Python
✅ **Configuration**: config/*.yaml
✅ **Documentation**: docs/, reports/
✅ **Images**: images/*.png (untuk dokumentasi)
✅ **Scripts**: scripts/visualization, scripts/demos
✅ **Tests**: tests/
✅ **Requirements**: requirements.txt

## 🚀 Quick Start Tanpa File Besar:

1. Clone repository
2. Install dependencies: `pip install -r requirements.txt`
3. Generate data: `python src/data/generator.py`
4. Train model: `python src/models/ultimate_model.py`
5. Run app: `streamlit run app.py`

Semua file besar akan otomatis dibuat saat menjalankan script di atas!

