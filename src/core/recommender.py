import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix, load_npz
import pickle
import warnings
warnings.filterwarnings('ignore')

class PaperRecommender:
    def __init__(self):
        self.tfidf_matrix = None
        self.tfidf_vectorizer = None
        self.papers_df = None
        self.cosine_sim_matrix = None
        self.label_encoder = None

    def load_data(self):
        """Load processed data for recommendation system"""
        print("Loading data for recommendation system...")

        # Load processed papers data
        self.papers_df = pd.read_csv('data/processed/processed_data.csv')

        # Load TF-IDF features
        with open('models/tfidf_vectorizer.pkl', 'rb') as f:
            self.tfidf_vectorizer = pickle.load(f)

        # Create TF-IDF matrix for all papers
        self.tfidf_matrix = self.tfidf_vectorizer.transform(self.papers_df['combined_text'])

        # Load label encoder
        with open('models/label_encoder.pkl', 'rb') as f:
            self.label_encoder = pickle.load(f)

        print(f"Loaded {len(self.papers_df)} papers for recommendations")

    def compute_similarity_matrix(self):
        """Compute cosine similarity matrix"""
        print("Computing similarity matrix...")

        # Compute cosine similarity
        self.cosine_sim_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

        print("Similarity matrix computed successfully")

    def get_recommendations_by_paper(self, paper_index, num_recommendations=5):
        """Get recommendations based on a given paper"""
        if paper_index >= len(self.papers_df):
            raise ValueError("Paper index out of range")

        # Get similarity scores for the paper
        sim_scores = list(enumerate(self.cosine_sim_matrix[paper_index]))

        # Sort papers based on similarity scores
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        # Get top similar papers (excluding the paper itself)
        sim_scores = sim_scores[1:num_recommendations+1]

        # Get paper indices
        paper_indices = [i[0] for i in sim_scores]

        # Get similarity scores
        similarity_scores = [i[1] for i in sim_scores]

        # Create recommendations dataframe
        recommendations = self.papers_df.iloc[paper_indices].copy()
        recommendations['similarity_score'] = similarity_scores

        return recommendations[['id', 'title', 'category', 'subcategory', 'authors', 'similarity_score']]

    def get_recommendations_by_text(self, text, num_recommendations=5):
        """Get recommendations based on input text (title, abstract, or query)"""
        # Transform input text using the same TF-IDF vectorizer
        text_vector = self.tfidf_vectorizer.transform([text])

        # Compute cosine similarity with all papers
        similarity_scores = cosine_similarity(text_vector, self.tfidf_matrix).flatten()

        # Get top papers based on similarity
        top_indices = similarity_scores.argsort()[-num_recommendations:][::-1]

        # Create recommendations dataframe
        recommendations = self.papers_df.iloc[top_indices].copy()
        recommendations['similarity_score'] = similarity_scores[top_indices]

        return recommendations[['id', 'title', 'category', 'subcategory', 'authors', 'similarity_score']]

    def get_recommendations_by_category(self, category, num_recommendations=5, metric='citations'):
        """Get top papers within a specific category"""
        # Load full dataset for metrics
        full_papers = pd.read_csv('data/raw/arxiv_dataset.csv')

        # Filter papers by category
        category_papers = full_papers[full_papers['category'] == category]

        if len(category_papers) == 0:
            return pd.DataFrame()

        # Sort by specified metric
        if metric == 'citations':
            recommendations = category_papers.nlargest(num_recommendations, 'citations')
        elif metric == 'downloads':
            recommendations = category_papers.nlargest(num_recommendations, 'downloads')
        elif metric == 'recent':
            recommendations = category_papers.sort_values('submit_date', ascending=False).head(num_recommendations)
        else:
            # Default to most cited
            recommendations = category_papers.nlargest(num_recommendations, 'citations')

        recommendations['similarity_score'] = 1.0  # Perfect match for category
        recommendations = recommendations.reset_index(drop=True)

        return recommendations[['id', 'title', 'category', 'subcategory', 'authors', 'similarity_score']]

    def get_recommendations_by_keywords(self, keywords, num_recommendations=5):
        """Get recommendations based on keywords"""
        # Create search text from keywords
        if isinstance(keywords, list):
            search_text = ' '.join(keywords)
        else:
            search_text = keywords

        return self.get_recommendations_by_text(search_text, num_recommendations)

    def hybrid_recommendations(self, paper_index, keywords=None, category_weight=0.7, content_weight=0.3, num_recommendations=5):
        """Hybrid recommendation combining paper similarity and category preference"""
        # Get content-based recommendations
        content_recs = self.get_recommendations_by_paper(paper_index, num_recommendations * 2)

        if keywords:
            # Get keyword-based recommendations
            keyword_recs = self.get_recommendations_by_keywords(keywords, num_recommendations)

            # Combine recommendations
            combined_recs = pd.concat([content_recs, keyword_recs], ignore_index=True)
        else:
            combined_recs = content_recs

        # Remove duplicates and keep highest similarity score
        combined_recs = combined_recs.groupby('id').agg({
            'title': 'first',
            'category': 'first',
            'subcategory': 'first',
            'authors': 'first',
            'similarity_score': 'max'
        }).reset_index()

        # If category is specified, boost papers from same category
        target_category = self.papers_df.iloc[paper_index]['category']
        category_mask = combined_recs['category'] == target_category
        combined_recs.loc[category_mask, 'similarity_score'] *= (1 + category_weight/content_weight)

        # Sort by final similarity score and return top recommendations
        final_recs = combined_recs.nlargest(num_recommendations, 'similarity_score')

        return final_recs[['id', 'title', 'category', 'subcategory', 'authors', 'similarity_score']]

    def get_trending_papers(self, num_papers=5):
        """Get trending papers based on downloads and recent submissions"""
        # Load full dataset for downloads data
        full_papers = pd.read_csv('data/raw/arxiv_dataset.csv')

        # Convert submit_date to datetime
        full_papers['submit_date'] = pd.to_datetime(full_papers['submit_date'])

        # Calculate trending score (combination of downloads and recency)
        max_date = full_papers['submit_date'].max()
        full_papers['days_since_submission'] = (max_date - full_papers['submit_date']).dt.days

        # Avoid division by zero
        full_papers['days_since_submission'] = full_papers['days_since_submission'].replace(0, 1)

        # Trending score: downloads per day
        full_papers['trending_score'] = full_papers['downloads'] / full_papers['days_since_submission']

        # Get top trending papers
        trending = full_papers.nlargest(num_papers, 'trending_score')

        return trending[['id', 'title', 'category', 'subcategory', 'authors', 'trending_score', 'downloads']]

    def evaluate_recommendations(self, test_papers_indices, num_recommendations=5):
        """Evaluate recommendation quality using precision@k"""
        total_precision = 0

        for paper_idx in test_papers_indices:
            # Get recommendations
            recommendations = self.get_recommendations_by_paper(paper_idx, num_recommendations)

            # Get true category of the source paper
            true_category = self.papers_df.iloc[paper_idx]['category']

            # Calculate precision@k (how many recommendations are from the same category)
            category_matches = (recommendations['category'] == true_category).sum()
            precision = category_matches / num_recommendations

            total_precision += precision

        avg_precision = total_precision / len(test_papers_indices)

        print(f"Average Precision@{num_recommendations}: {avg_precision:.4f}")

        return avg_precision

    def save_recommendation_system(self):
        """Save the recommendation system components"""
        import joblib

        # Save similarity matrix
        np.save('models/cosine_similarity_matrix.npy', self.cosine_sim_matrix)

        # Save papers data
        self.papers_df.to_csv('data/processed/papers_for_recommendation.csv', index=False)

        print("Recommendation system components saved")

    def load_recommendation_system(self):
        """Load the recommendation system components"""
        # Load similarity matrix
        self.cosine_sim_matrix = np.load('models/cosine_similarity_matrix.npy')

        # Load papers data
        self.papers_df = pd.read_csv('data/processed/papers_for_recommendation.csv')

        print("Recommendation system components loaded")

def demo_recommendation_system():
    """Demonstrate the recommendation system"""
    print("=== Paper Recommendation System Demo ===")

    # Initialize recommender
    recommender = PaperRecommender()

    # Load data
    recommender.load_data()

    # Compute similarity matrix
    recommender.compute_similarity_matrix()

    print("\n1. Recommendation by Paper:")
    # Get recommendations for a sample paper
    paper_idx = 0  # First paper in dataset
    sample_paper = recommender.papers_df.iloc[paper_idx]
    print(f"Source Paper: {sample_paper['title']}")
    print(f"Category: {sample_paper['category']}")
    print(f"Abstract: {sample_paper['abstract'][:200]}...")

    recommendations = recommender.get_recommendations_by_paper(paper_idx)
    print("\nRecommended Papers:")
    for i, (_, rec) in enumerate(recommendations.iterrows(), 1):
        print(f"{i}. {rec['title']}")
        print(f"   Category: {rec['category']}, Similarity: {rec['similarity_score']:.4f}")
        print()

    print("\n2. Recommendation by Text Query:")
    query_text = "machine learning neural networks deep learning artificial intelligence"
    text_recs = recommender.get_recommendations_by_text(query_text)
    print(f"Query: {query_text}")
    print("\nRecommended Papers:")
    for i, (_, rec) in enumerate(text_recs.iterrows(), 1):
        print(f"{i}. {rec['title']}")
        print(f"   Category: {rec['category']}, Similarity: {rec['similarity_score']:.4f}")
        print()

    print("\n3. Top Papers in Computer Science:")
    cs_recs = recommender.get_recommendations_by_category("Computer Science", metric='citations')
    # Load full paper data for citations
    full_papers = pd.read_csv('data/raw/arxiv_dataset.csv')
    cs_papers = full_papers[full_papers['category'] == 'Computer Science'].nlargest(3, 'citations')
    for i, (_, paper) in enumerate(cs_papers.iterrows(), 1):
        print(f"{i}. {paper['title']}")
        print(f"   Citations: {paper['citations']}, Downloads: {paper['downloads']}")
        print()

    print("\n4. Trending Papers:")
    trending = recommender.get_trending_papers(3)
    for i, (_, paper) in enumerate(trending.iterrows(), 1):
        print(f"{i}. {paper['title']}")
        print(f"   Trending Score: {paper['trending_score']:.2f}")
        print(f"   Downloads: {paper['downloads']}")
        print()

    # Save recommendation system
    recommender.save_recommendation_system()

    return recommender

if __name__ == "__main__":
    recommender = demo_recommendation_system()