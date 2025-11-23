# 🚀 Panduan Push ke GitHub

Repository: https://github.com/habstrakT808/scientific-paper-classifier.git

## Langkah-langkah:

### 1. Inisialisasi Git Repository
```bash
git init
```

### 2. Tambahkan Remote Repository
```bash
git remote add origin https://github.com/habstrakT808/scientific-paper-classifier.git
```

### 3. Tambahkan Semua File ke Staging
```bash
git add .
```

### 4. Buat Commit Pertama
```bash
git commit -m "Initial commit: Scientific Paper Classification System

- Complete project structure with organized modules
- Ultimate model with 92.3% accuracy
- Streamlit web application
- CLI demo interface
- Comprehensive visualization scripts
- Full documentation and reports
- Bias elimination strategy implementation
- External validation framework"
```

### 5. Set Branch ke Main (jika perlu)
```bash
git branch -M main
```

### 6. Push ke GitHub
```bash
git push -u origin main
```

## Catatan Penting:

⚠️ **File yang TIDAK akan di-push** (karena .gitignore):
- File model `.pkl` dan `.joblib` (kecuali yang di `models/production/`)
- File data `.csv`, `.npz`, `.npy` (kecuali yang di `data/raw/` jika diperlukan)
- File cache Python `__pycache__/`
- Virtual environment `venv/`
- File IDE `.vscode/`, `.idea/`

✅ **File yang AKAN di-push**:
- Semua source code Python
- README.md dan dokumentasi
- Requirements.txt
- Configuration files
- Images untuk dokumentasi
- Test files
- Scripts

## Jika Ada Masalah:

### Jika file terlalu besar:
```bash
# Cek ukuran file
git ls-files | xargs ls -lh | sort -k5 -hr | head -20
```

### Jika perlu menghapus file dari staging:
```bash
git reset HEAD <file>
```

### Jika perlu update .gitignore:
Edit `.gitignore` lalu:
```bash
git add .gitignore
git commit -m "Update .gitignore"
```

## Setelah Push Berhasil:

1. ✅ Cek repository di: https://github.com/habstrakT808/scientific-paper-classifier
2. ✅ Pastikan README.md terlihat dengan baik
3. ✅ Tambahkan topics di GitHub: `machine-learning`, `nlp`, `classification`, `streamlit`, `python`
4. ✅ Tambahkan description di GitHub settings sesuai yang sudah disarankan

