# 🎓 Scientific Paper Classification and Recommendation System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3.2-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29.0-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An AI/ML-powered system for classifying academic papers into 5 categories (Computer Science, Physics, Mathematics, Biology, Engineering) with **92.3% accuracy**. Features Random Forest classifier, TF-IDF vectorization, comprehensive bias elimination, and content-based recommendation engine.

## ✨ Features

- **Automated Paper Classification**: Classify scientific papers into 5 main categories (Computer Science, Mathematics, Physics, Biology, Engineering)
- **Intelligent Recommendation System**: Content-based paper recommendations using similarity analysis
- **High Accuracy**: Achieves 92.3% external accuracy on diverse test cases
- **Interactive Web Interface**: Streamlit-based application for easy interaction
- **Scalable Architecture**: Modular design ready for production deployment

##  Project Structure

```
project_pka/
├── src/                    # Source code modules
│   ├── core/              # Core functionality
│   ├── data/              # Data processing
│   ├── models/            # ML implementations
│   ├── features/          # Feature engineering
│   ├── evaluation/        # Model evaluation
│   ├── utils/             # Utilities
│   └── api/               # API components
├── data/                  # Data files
│   ├── raw/               # Raw datasets
│   ├── processed/         # Processed data
│   └── external/          # External test data
├── models/                # Saved models
│   ├── production/        # Production models
│   └── experiments/       # Experimental models
├── config/                # Configuration files
├── scripts/               # Utility scripts
├── tests/                 # Unit tests
├── notebooks/             # Jupyter notebooks
└── reports/               # Project documentation
```

##  Installation

### Prerequisites

- Python 3.8 or higher
- Git

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/habstrakT808/scientific-paper-classifier.git
   cd scientific-paper-classifier
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download required NLTK data**
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   nltk.download('wordnet')
   ```

##  Quick Start

### 1. Run the Web Application

```bash
streamlit run app.py
```

This will start the Streamlit application on `http://localhost:8501`

### 2. Run the CLI Demo

```bash
python demo.py
```

### 3. Train Models

```bash
python scripts/train_models.py
```

### 4. Evaluate Performance

```bash
python tests/test_final_performance.py
```

## 📊 Performance Metrics

- **Classification Accuracy**: **92.3%** (external validation on 13 diverse test cases)
- **Average Confidence**: **72.6%** (well-calibrated predictions)
- **Per-Category Accuracy**: 
  - Physics: 100%
  - Biology: 100%
  - Mathematics: 100%
  - Engineering: 100%
  - Computer Science: 66.7%
- **Recommendation Precision@10**: **82%** (query-based)
- **Response Time**: <0.3s for 5,000 papers
- **Memory Usage**: 45MB for TF-IDF matrix (99% reduction using sparse matrices)

## ⚙️ Configuration

The system uses YAML configuration files located in the `config/` directory:

- `model_config.yaml`: Model parameters and training settings
- `data_config.yaml`: Data processing and generation settings

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src

# Run specific test
pytest tests/test_models.py
```

## 💻 Usage Examples

### Python API

```python
from src.core import PaperClassifier, PaperRecommender

# Initialize classifier
classifier = PaperClassifier()
classifier.load_model('models/production/classifier.pkl')

# Classify a paper
paper = {
    'title': 'Deep Learning for Natural Language Processing',
    'abstract': 'This paper explores the application of deep learning techniques...'
}
category, confidence = classifier.classify(paper)
print(f"Category: {category}, Confidence: {confidence}")

# Get recommendations
recommender = PaperRecommender()
recommendations = recommender.get_recommendations(paper, top_k=5)
```

## 🏗️ Architecture

### Core Components

1. **PaperClassifier**: Main classification engine using Random Forest with balanced class weights
2. **PaperRecommender**: Content-based recommendation system using TF-IDF and cosine similarity
3. **FeatureEngineering**: Domain-specific feature extraction with category-focused scoring
4. **DataPipeline**: Comprehensive data preprocessing and validation

### Technical Stack

- **Machine Learning**: Scikit-learn (Random Forest, SVM, Logistic Regression, Naive Bayes)
- **NLP**: NLTK for text preprocessing
- **Web Framework**: Streamlit for interactive interface
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly

## 📈 Model Evolution Journey

The system went through 5 development phases:

1. **Phase 1**: Initial baseline models (20-28% accuracy)
2. **Phase 2**: Text-only approach (20.0% accuracy)
3. **Phase 3**: Realistic data generation (57.1% accuracy)
4. **Phase 4**: Advanced ensemble methods (57.1% accuracy)
5. **Phase 5**: Ultimate solution with bias elimination (92.3% accuracy)

## 🔍 Key Innovations & Solutions

1. **Synthetic Data Bias Elimination**: Comprehensive strategy to overcome synthetic data biases
2. **Category-Focused Feature Engineering**: Domain-specific keyword scoring with proportional weighting
3. **Balanced Class Weighting**: Automatic weight adjustment for fair category representation
4. **External Validation Framework**: Real-world testing with diverse academic sources

## 📚 Documentation & Resources

- [Technical Documentation](docs/technical_guide.md)
- [API Reference](docs/api_reference.md)
- [Deployment Guide](docs/deployment_guide.md)
- [Project Report](reports/laporan_pka.md)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **arXiv.org** for inspiration and dataset structure
- **Scikit-learn** team for excellent ML library
- **Streamlit** team for the amazing web framework
- **NLTK** community for NLP tools
- **Indonesian AI National Strategy (Stranas AI 2022-2045)** for guidance

## 👥 Authors

- **Hafiyan Al Muqaffi Umary** (225150207111117)
- **Frederikus Bintang Felix** (225150207111112)
- **Theodorus Andang Jatmiko** (225150201111050)
- **Muhammad Dustin Hazeldo Tolle** (235150207111024)

**Course**: Penerapan Kecerdasan Artifisial (PKA)  
**Institution**: Universitas Brawijaya - Teknik Informatika  
**Instructor**: Putra Pandu Adikara, S.Kom., M.Kom.

---

⭐ **If this project helps you, please give it a star!**