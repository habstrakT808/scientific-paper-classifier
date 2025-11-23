# Complete Screenshots Guide for TUGAS 2 Laporan

## Total Screenshot yang Diperlukan: **22 Screenshot**

Berikut adalah daftar lengkap semua screenshot yang perlu disediakan untuk melengkapi laporan TUGAS 2 dengan bukti visual di setiap section:

### 1. Feature Engineering Pipeline Diagram
- **File**: `images/feature_engineering_pipeline.png`
- **Cara Mendapatkan**:
  1. Buka file `src/data/preprocessing.py` dan `src/models/ultimate_model.py`
  2. Buat flowchart menggunakan Lucidchart, draw.io, atau PowerPoint
  3. Sertakan steps: Text Cleaning → Tokenization → TF-IDF → Feature Engineering
  4. Export sebagai PNG

### 2. Data Balancing Strategy Visualization
- **File**: `images/data_balancing_strategy.png`
- **Cara Mendapatkan**:
  1. Jalankan Jupyter notebook: `jupyter notebooks/EDA.ipynb`
  2. Buat bar chart distribusi kategori sebelum/sesudah balancing
  3. Capture dengan matplotlib/seaborn
  4. Save sebagai PNG

### 3. Model Evolution Performance Chart
- **File**: `images/model_evolution_performance.png`
- **Cara Mendapatkan**:
  1. Jalankan: `python src/evaluation/metrics.py`
  2. Buat line chart accuracy Phase 1-5
  3. Plot points: 20-28% → 20% → 57.1% → 57.1% → 92.3%
  4. Save sebagai PNG

### 4. External Validation Results Table
- **File**: `images/external_validation_results.png`
- **Cara Mendapatkan**:
  1. Jalankan: `python tests/test_final_performance.py`
  2. Screenshot terminal output dengan tabel hasil
  3. Crop dan simpan sebagai PNG

### 5. Per-Category Accuracy Bar Chart
- **File**: `images/per_category_accuracy.png`
- **Cara Mendapatkan**:
  1. Jalankan: `python tests/simple_final_test.py`
  2. Buat bar chart dengan matplotlib
  3. Sertakan accuracy per kategori
  4. Save sebagai PNG

### 6. Bias Elimination Comparison
- **File**: `images/bias_elimination_comparison.png`
- **Cara Mendapatkan**:
  1. Buat side-by-side bar chart menggunakan matplotlib
  2. Left: Original model (Engineering: 100%, lainnya: 0%)
  3. Right: Ultimate model (balanced 15-30% per kategori)
  4. Add title: "Bias Elimination: Before vs After"
  5. Save sebagai PNG

### 7. Streamlit Web Application Interface
- **File**: `images/streamlit_web_interface.png`
- **Cara Mendapatkan**:
  1. Jalankan: `streamlit run app.py`
  2. Buka: http://localhost:8501
  3. Screenshot interface lengkap
  4. Save sebagai PNG

### 8. Classification Results Demo
- **File**: `images/classification_demo.png`
- **Cara Mendapatkan**:
  1. Di Streamlit app, input contoh paper
  2. Title: "Deep Learning for Natural Language Processing"
  3. Abstract: "This paper explores the application of deep learning techniques..."
  4. Screenshot hasil classification
  5. Save sebagai PNG

### 9. Recommendation System Output
- **File**: `images/recommendation_demo.png`
- **Cara Mendapatkan**:
  1. Gunakan input yang sama untuk classification
  2. Screenshot bagian recommendation
  3. Pastikan 5 recommended papers terlihat dengan similarity scores
  4. Save sebagai PNG

### 10. CLI Classification Demo
- **File**: `images/cli_demo.png`
- **Cara Mendapatkan**:
  1. Jalankan: `python demo.py`
  2. Input paper yang sama
  3. Screenshot terminal output
  4. Save sebagai PNG

### 11. Final Performance Summary Dashboard
- **File**: `images/final_performance_summary.png`
- **Cara Mendapatkan**:
  1. Jalankan: `python tests/test_final_performance.py`
  2. Screenshot semua performance metrics
  3. Include accuracy breakdown dan confidence statistics
  4. Save sebagai PNG

### 12. Model Architecture Diagram
- **File**: `images/model_architecture.png`
- **Cara Mendapatkan**:
  1. Buat architectural diagram dengan draw.io
  2. Sertakan semua layers: Data, Processing, ML, Application
  3. Add data flow arrows
  4. Save sebagai PNG

### 13. External Testing Results Summary
- **File**: `images/external_test_summary.png`
- **Cara Mendapatkan**:
  1. Jalankan: `python tests/simple_final_test.py`
  2. Screenshot "12/13 correct (92.3% accuracy)" output
  3. Include detailed results per test case
  4. Save sebagai PNG

### 14. Performance Evolution Timeline
- **File**: `images/performance_evolution_timeline.png`
- **Cara Mendapatkan**:
  1. Buat line chart dengan matplotlib
  2. Plot development phases dengan accuracy improvements
  3. Add phase labels
  4. Save sebagai PNG

### 15. Streamlit Recommendation Interface with Metrics
- **File**: `images/streamlit_recommendation_metrics.png`
- **Cara Mendapatkan**:
  1. Jalankan Streamlit app
  2. Input test paper
  3. Screenshot interface dengan precision metrics
  4. Pastikan Precision@5 terlihat
  5. Save sebagai PNG

## Tips untuk Screenshot yang Baik:

1. **High Resolution**: Pastikan screenshot jelas dan terbaca
2. **Crop dengan Baik**: Fokus pada bagian yang penting
3. **Konsistensi**: Gunakan ukuran dan style yang konsisten
4. **Label**: Tambahkan label atau caption jika perlu
5. **Format**: Simpan sebagai PNG atau JPG dengan kualitas baik

---

## Screenshot Tambahan yang Telah Ditambahkan (7 Screenshot):

### 16. Scientific Literature Growth Statistics (L1)
- **File**: `images/literature_growth_stats.png`
- **Section**: BAB I - Pendahuluan
- **Cara Mendapatkan**: Line chart growth dari tahun 2018-2024

### 17. Five Academic Categories Distribution (L2)
- **File**: `images/academic_categories_distribution.png`
- **Section**: BAB I - Pendahuluan
- **Cara Mendapatkan**: Pie chart 5 kategori ilmiah

### 18. Literature Review Performance Comparison (TP1)
- **File**: `images/literature_review_comparison.png`
- **Section**: BAB II - Tinjauan Pustaka
- **Cara Mendapatkan**: Bar chart comparison Wang et al. vs sistem kami

### 19. Recommendation Systems Performance (TP2)
- **File**: `images/recommendation_performance_comparison.png`
- **Section**: BAB II - Tinjauan Pustaka
- **Cara Mendapatkan**: Grouped bar chart precision@10 comparison

### 20. Synthetic Data Generation Process (M1)
- **File**: `images/synthetic_data_generation.png`
- **Section**: BAB III - Metodologi
- **Cara Mendapatkan**: Screenshot output dari data generator

### 21. Text Preprocessing Pipeline (M2)
- **File**: `images/preprocessing_pipeline.png`
- **Section**: BAB III - Metodologi
- **Cara Mendapatkan**: Flowchart dengan examples

### 22. Model Training Performance Comparison (H1)
- **File**: `images/model_training_performance.png`
- **Section**: BAB IV - Hasil
- **Cara Mendapatkan**: Screenshot training metrics

---

## Checklist Sebelum Pengumpulan:

- [ ] Semua **22 screenshot** sudah dibuat
- [ ] File disimpan di folder `images/`
- [ ] Nama file sesuai dengan daftar di atas
- [ ] Kualitas gambar baik dan jelas terbaca
- [ ] Screenshot mencerminkan hasil aktual dari running system
- [ ] Setiap section memiliki minimal 2-3 bukti visual
- [ ] Placeholder di laporan sudah diganti dengan gambar asli

---

## Prioritas Screenshot (Urutan Penting):

**HIGH PRIORITY (Wajib):**
1. External Testing Results Summary (92.3% accuracy)
2. Streamlit Web Application Interface
3. Performance Evolution Timeline
4. Bias Elimination Before/After
5. Model Training Performance

**MEDIUM PRIORITY (Penting):**
6. Per-Category Accuracy Chart
7. Feature Engineering Pipeline
8. Literature Growth Statistics
9. Recommendation System Demo
10. Classification Demo

**LOW PRIORITY (Supporting):**
11-22. Screenshot tambahan untuk kelengkapan

---

## Tips Tambahan:

1. **Konsistensi Visual**: Gunakan style dan warna yang konsisten
2. **High Resolution**: Pastikan teks terbaca dengan jelas
3. **Proper Labeling**: Setiap chart harus memiliki title dan axis labels
4. **Real Data**: Gunakan hasil actual dari running system
5. **Professional Layout**: Crop dengan rapi dan profesional