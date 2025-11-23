import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import os

# Download NLTK resources
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.label_encoder = LabelEncoder()
        self.tfidf_vectorizer = None

    def clean_text(self, text):
        """Clean and normalize text data"""
        if not isinstance(text, str):
            text = str(text)

        # Convert to lowercase
        text = text.lower()

        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def tokenize_and_remove_stopwords(self, text):
        """Tokenize text and remove stopwords"""
        tokens = word_tokenize(text)
        tokens = [token for token in tokens if token not in self.stop_words]
        return tokens

    def lemmatize_tokens(self, tokens):
        """Lemmatize tokens"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]

    def preprocess_text(self, text):
        """Complete preprocessing pipeline"""
        # Clean text
        text = self.clean_text(text)

        # Tokenize and remove stopwords
        tokens = self.tokenize_and_remove_stopwords(text)

        # Lemmatize
        tokens = self.lemmatize_tokens(tokens)

        # Join back to text
        processed_text = ' '.join(tokens)

        return processed_text

    def preprocess_dataframe(self, df, text_columns=['title', 'abstract']):
        """Preprocess text columns in dataframe"""
        df_processed = df.copy()

        print("Preprocessing text data...")

        # Preprocess text columns
        for col in text_columns:
            print(f"Processing {col}...")
            df_processed[f'{col}_processed'] = df_processed[col].apply(self.preprocess_text)

        # Create combined text features
        df_processed['combined_text'] = df_processed['title_processed'] + ' ' + df_processed['abstract_processed']

        return df_processed

    def encode_labels(self, df, target_column='category'):
        """Encode categorical labels"""
        labels = df[target_column].values
        encoded_labels = self.label_encoder.fit_transform(labels)

        # Save label encoder
        with open('models/label_encoder.pkl', 'wb') as f:
            pickle.dump(self.label_encoder, f)

        return encoded_labels

    def create_tfidf_features(self, texts, max_features=5000):
        """Create TF-IDF features"""
        if self.tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                stop_words='english'
            )
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)

            # Save vectorizer
            with open('models/tfidf_vectorizer.pkl', 'wb') as f:
                pickle.dump(self.tfidf_vectorizer, f)
        else:
            tfidf_matrix = self.tfidf_vectorizer.transform(texts)

        return tfidf_matrix

    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

class FeatureEngineering:
    def __init__(self):
        pass

    def add_text_features(self, df):
        """Add additional text-based features"""
        df_features = df.copy()

        # Text length features
        df_features['title_length'] = df_features['title'].str.len()
        df_features['abstract_length'] = df_features['abstract'].str.len()
        df_features['combined_length'] = df_features['combined_text'].str.len()

        # Word count features
        df_features['title_word_count'] = df_features['title'].str.split().str.len()
        df_features['abstract_word_count'] = df_features['abstract'].str.split().str.len()
        df_features['combined_word_count'] = df_features['combined_text'].str.split().str.len()

        # Author count feature
        df_features['author_count'] = df_features['authors'].apply(lambda x: len(str(x).split(',')))

        # Date features
        df_features['submit_date'] = pd.to_datetime(df_features['submit_date'])
        df_features['year'] = df_features['submit_date'].dt.year
        df_features['month'] = df_features['submit_date'].dt.month

        # Engagement ratios
        df_features['citations_per_page'] = df_features['citations'] / df_features['pages']
        df_features['downloads_per_citation'] = np.where(
            df_features['citations'] > 0,
            df_features['downloads'] / df_features['citations'],
            df_features['downloads']
        )

        return df_features

    def select_features_for_modeling(self, df):
        """Select features for modeling"""
        feature_columns = [
            'title_length', 'abstract_length', 'combined_length',
            'title_word_count', 'abstract_word_count', 'combined_word_count',
            'author_count', 'pages', 'citations', 'downloads',
            'citations_per_page', 'downloads_per_citation', 'year', 'month'
        ]

        return df[feature_columns]

def main():
    """Main preprocessing pipeline"""
    print("Starting data preprocessing...")

    # Create models directory
    os.makedirs('models', exist_ok=True)

    # Load data
    print("Loading dataset...")
    df = pd.read_csv('data/raw/large_arxiv_dataset.csv')
    print(f"Loaded {len(df)} papers")

    # Initialize preprocessor
    preprocessor = TextPreprocessor()

    # Preprocess text
    df_processed = preprocessor.preprocess_dataframe(df)

    # Add engineered features
    print("Adding engineered features...")
    feature_engineer = FeatureEngineering()
    df_processed = feature_engineer.add_text_features(df_processed)

    # Encode labels
    print("Encoding labels...")
    labels = preprocessor.encode_labels(df_processed, 'category')

    # Create TF-IDF features
    print("Creating TF-IDF features...")
    tfidf_features = preprocessor.create_tfidf_features(df_processed['combined_text'])

    # Get numeric features
    numeric_features = feature_engineer.select_features_for_modeling(df_processed)

    # Split data
    print("Splitting data...")
    X_train_tfidf, X_test_tfidf, y_train, y_test = preprocessor.split_data(
        tfidf_features, labels
    )

    X_train_numeric, X_test_numeric, _, _ = preprocessor.split_data(
        numeric_features, labels
    )

    # Save processed data
    print("Saving processed data...")
    processed_dir = 'data/processed'
    os.makedirs(processed_dir, exist_ok=True)

    # Save TF-IDF features (as sparse matrix)
    from scipy.sparse import save_npz
    save_npz(f'{processed_dir}/X_train_tfidf.npz', X_train_tfidf)
    save_npz(f'{processed_dir}/X_test_tfidf.npz', X_test_tfidf)

    # Save numeric features
    X_train_numeric.to_csv(f'{processed_dir}/X_train_numeric.csv', index=False)
    X_test_numeric.to_csv(f'{processed_dir}/X_test_numeric.csv', index=False)

    # Save labels
    np.save(f'{processed_dir}/y_train.npy', y_train)
    np.save(f'{processed_dir}/y_test.npy', y_test)

    # Save processed dataframe for later use
    df_processed.to_csv(f'{processed_dir}/processed_data.csv', index=False)

    # Save label names
    label_names = preprocessor.label_encoder.classes_
    np.save(f'{processed_dir}/label_names.npy', label_names)

    print("\nPreprocessing completed!")
    print(f"Training set size: {X_train_tfidf.shape[0]}")
    print(f"Test set size: {X_test_tfidf.shape[0]}")
    print(f"Number of features (TF-IDF): {X_train_tfidf.shape[1]}")
    print(f"Number of categories: {len(label_names)}")

    print("\nData saved to 'data/processed/' directory")

    return df_processed, preprocessor

if __name__ == "__main__":
    df_processed, preprocessor = main()