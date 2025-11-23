import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Scientific Paper Classification",
    page_icon="📄",
    layout="wide"
)

class SimplePaperClassifier:
    """Improved classifier for demo purposes"""

    def __init__(self):
        self.categories = ['Computer Science', 'Mathematics', 'Physics', 'Biology', 'Engineering']

        # Enhanced keyword dictionaries with specific terminology
        self.keywords = {
            'Computer Science': {
                'primary': ['artificial intelligence', 'machine learning', 'deep learning', 'neural network', 'algorithm', 'computational', 'programming', 'software', 'database', 'computer vision', 'natural language processing', 'data mining', 'big data', 'cloud computing', 'cybersecurity', 'network', 'optimization algorithm'],
                'secondary': ['python', 'java', 'code', 'programming language', 'data structure', 'artificial neural', 'convolutional neural', 'recurrent neural', 'support vector machine', 'random forest', 'decision tree', 'clustering', 'classification', 'regression'],
                'weight': 3.0
            },
            'Mathematics': {
                'primary': ['mathematics', 'mathematical', 'calculus', 'algebra', 'geometry', 'statistics', 'probability', 'theorem', 'proof', 'equation', 'inequality', 'matrix', 'vector', 'optimization', 'numerical analysis', 'differential equation', 'integral', 'derivative'],
                'secondary': ['linear algebra', 'abstract algebra', 'real analysis', 'complex analysis', 'topology', 'number theory', 'combinatorics', 'graph theory', 'probability theory', 'statistical analysis', 'mathematical model', 'mathematical proof'],
                'weight': 3.0
            },
            'Physics': {
                'primary': ['physics', 'quantum', 'particle', 'wave', 'energy', 'electron', 'proton', 'neutron', 'atom', 'molecule', 'thermodynamics', 'mechanics', 'electromagnetic', 'optical', 'nuclear', 'astronomy', 'astrophysics', 'cosmology', 'relativity'],
                'secondary': ['quantum mechanics', 'quantum computing', 'quantum physics', 'particle physics', 'wave function', 'schrodinger equation', 'maxwell equation', 'newton law', 'einstein', 'black hole', 'galaxy', 'planet', 'star', 'solar', 'gravitational'],
                'weight': 3.0
            },
            'Biology': {
                'primary': ['biology', 'biological', 'gene', 'genetic', 'dna', 'rna', 'protein', 'cell', 'organism', 'evolution', 'ecology', 'physiology', 'anatomy', 'microbiology', 'biochemistry', 'molecular biology', 'biotechnology', 'genomics', 'proteomics'],
                'secondary': ['enzyme', 'metabolism', 'photosynthesis', 'respiration', 'reproduction', 'mutation', 'chromosome', 'species', 'ecosystem', 'biodiversity', 'immunology', 'vaccine', 'antibody', 'pathogen', 'bacteria', 'virus', 'fungi'],
                'weight': 3.0
            },
            'Engineering': {
                'primary': ['engineering', 'design', 'manufacturing', 'process', 'system', 'structure', 'mechanical', 'electrical', 'civil', 'chemical', 'industrial', 'materials', 'robotics', 'automation', 'control', 'signal processing', 'communication', 'transportation'],
                'secondary': ['mechanical engineering', 'electrical engineering', 'civil engineering', 'chemical engineering', 'material science', 'structural analysis', 'fluid dynamics', 'heat transfer', 'mass transfer', 'renewable energy', 'sustainable', 'composite', 'nanotechnology', 'fabrication'],
                'weight': 3.0
            }
        }

    def calculate_score(self, text, category):
        """Calculate classification score for a category"""
        keywords = self.keywords[category]
        score = 0

        # Count primary keywords (highest weight)
        for keyword in keywords['primary']:
            if keyword in text:
                score += 2.0

        # Count secondary keywords (medium weight)
        for keyword in keywords['secondary']:
            if keyword in text:
                score += 1.0

        # Apply category weight
        return score * keywords['weight']

    def classify(self, paper_data):
        """Improved rule-based classification with scoring"""
        title = paper_data.get('title', '').lower()
        abstract = paper_data.get('abstract', '').lower()
        text = f"{title} {abstract}"

        # Calculate scores for each category
        scores = {}
        for category in self.categories:
            scores[category] = self.calculate_score(text, category)

        # Find the category with highest score
        if max(scores.values()) == 0:
            # No keywords found, use length-based heuristics
            if any(word in text for word in ['study', 'analysis', 'research', 'investigation']):
                return 'Computer Science', 0.30
            else:
                return 'Computer Science', 0.20

        # Get best category
        best_category = max(scores, key=scores.get)
        best_score = scores[best_category]

        # Calculate confidence based on score difference
        second_best_score = sorted(scores.values())[-2] if len(scores) > 1 else 0
        confidence = min(0.95, 0.60 + (best_score - second_best_score) * 0.05)

        return best_category, confidence

class SimplePaperRecommender:
    """Simple recommender for demo purposes"""

    def __init__(self):
        # Sample papers for recommendation
        self.sample_papers = [
            {
                'title': 'Introduction to Machine Learning',
                'abstract': 'This paper provides an overview of machine learning algorithms and their applications.',
                'category': 'Computer Science',
                'similarity': 0.95
            },
            {
                'title': 'Quantum Computing Principles',
                'abstract': 'We explore the fundamental principles of quantum computing and quantum algorithms.',
                'category': 'Physics',
                'similarity': 0.88
            },
            {
                'title': 'Statistical Learning Theory',
                'abstract': 'This paper covers theoretical foundations of statistical learning.',
                'category': 'Mathematics',
                'similarity': 0.82
            },
            {
                'title': 'Molecular Biology Techniques',
                'abstract': 'Advanced techniques in molecular biology and genetic analysis.',
                'category': 'Biology',
                'similarity': 0.79
            },
            {
                'title': 'Engineering Systems Design',
                'abstract': 'Modern approaches to engineering system design and optimization.',
                'category': 'Engineering',
                'similarity': 0.76
            }
        ]

    def get_recommendations(self, paper_data, top_k=5):
        """Get simple recommendations"""
        input_text = f"{paper_data.get('title', '')} {paper_data.get('abstract', '')}".lower()

        # Simple similarity scoring
        recommendations = []
        for paper in self.sample_papers:
            paper_text = f"{paper['title']} {paper['abstract']}".lower()
            # Simple word overlap scoring
            input_words = set(input_text.split())
            paper_words = set(paper_text.split())
            overlap = len(input_words & paper_words)
            similarity = overlap / len(input_words) if input_words else 0

            recommendations.append({
                'title': paper['title'],
                'abstract': paper['abstract'][:200] + '...' if len(paper['abstract']) > 200 else paper['abstract'],
                'category': paper['category'],
                'similarity_score': min(similarity * 2, 1.0),  # Normalize to 0-1
                'relevance': 'High' if similarity > 0.1 else 'Medium'
            })

        # Sort by similarity and return top-k
        recommendations.sort(key=lambda x: x['similarity_score'], reverse=True)
        return recommendations[:top_k]

# Initialize components
@st.cache_resource
def load_classifier():
    return SimplePaperClassifier()

@st.cache_resource
def load_recommender():
    return SimplePaperRecommender()

# Main app
def main():
    st.title("📄 Scientific Paper Classification & Recommendation System")
    st.markdown("---")

    # Load components
    classifier = load_classifier()
    recommender = load_recommender()

    # Create tabs
    tab1, tab2 = st.tabs(["🔍 Paper Classification", "📚 Paper Recommendations"])

    with tab1:
        st.header("Classify Your Paper")

        # Input form
        with st.form("classification_form"):
            col1, col2 = st.columns([1, 1])

            with col1:
                title = st.text_area(
                    "Paper Title*",
                    placeholder="Enter the paper title...",
                    height=100,
                    key="title_input"
                )

            with col2:
                abstract = st.text_area(
                    "Abstract*",
                    placeholder="Enter the paper abstract...",
                    height=100,
                    key="abstract_input"
                )

            submitted = st.form_submit_button("Classify Paper")

        # Process classification
        if submitted and title and abstract:
            paper_data = {'title': title, 'abstract': abstract}

            with st.spinner("Classifying paper..."):
                category, confidence = classifier.classify(paper_data)

            # Display results
            st.success(f"✅ Classification Complete!")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Predicted Category", category)
                st.metric("Confidence", f"{confidence:.2%}")

            with col2:
                # Confidence visualization
                confidence_percent = confidence * 100
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = confidence_percent,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Confidence Score"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 50], 'color': "lightgray"},
                            {'range': [50, 80], 'color': "yellow"},
                            {'range': [80, 100], 'color': "green"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4}
                        }
                    }
                ))

                st.plotly_chart(fig, width='stretch')

            # Classification probabilities
            st.subheader("📊 Category Probabilities")

            # Simple probability distribution
            probs = [0.20, 0.20, 0.20, 0.20, 0.20]  # Dummy probabilities
            if category == 'Computer Science':
                probs = [0.85, 0.05, 0.03, 0.02, 0.05]
            elif category == 'Physics':
                probs = [0.03, 0.80, 0.05, 0.02, 0.10]
            elif category == 'Mathematics':
                probs = [0.05, 0.03, 0.82, 0.05, 0.05]
            elif category == 'Biology':
                probs = [0.02, 0.05, 0.03, 0.78, 0.12]
            elif category == 'Engineering':
                probs = [0.10, 0.08, 0.05, 0.12, 0.65]

            # Create probability bar chart
            prob_df = pd.DataFrame({
                'Category': classifier.categories,
                'Probability': probs
            })

            fig = px.bar(
                prob_df,
                x='Category',
                y='Probability',
                title="Classification Probabilities",
                color='Probability',
                color_continuous_scale='viridis'
            )
            st.plotly_chart(fig, width='stretch')

        elif not title or not abstract:
            st.warning("⚠️ Please enter both title and abstract to classify the paper.")

    with tab2:
        st.header("Get Paper Recommendations")

        # Search form
        col1, col2 = st.columns([1, 1])

        with col1:
            search_title = st.text_area(
                "Search Title/Topic:",
                placeholder="Enter research topic or paper title...",
                height=100,
                key="search_title"
            )

        with col2:
            search_abstract = st.text_area(
                "Search Abstract (Optional):",
                placeholder="Enter abstract for better recommendations...",
                height=100,
                key="search_abstract"
            )

        get_recs = st.button("🔍 Get Recommendations")

        # Process recommendations
        if get_recs and (search_title or search_abstract):
            paper_data = {'title': search_title, 'abstract': search_abstract}

            with st.spinner("Finding recommendations..."):
                recommendations = recommender.get_recommendations(paper_data, top_k=5)

            st.success(f"✅ Found {len(recommendations)} recommendations!")

            # Display recommendations
            for i, rec in enumerate(recommendations, 1):
                with st.expander(f"📄 {rec['title']} (Relevance: {rec['relevance']})"):
                    col1, col2 = st.columns([3, 1])

                    with col1:
                        st.write(f"**Category:** {rec['category']}")
                        st.write(f"**Similarity:** {rec['similarity_score']:.2%}")
                        st.write(f"**Abstract:** {rec['abstract']}")

                    with col2:
                        # Relevance indicator
                        relevance_color = 'green' if rec['similarity_score'] > 0.2 else 'orange'
                        st.markdown(f"🎯 **{rec['relevance']}**", unsafe_allow_html=True)

        elif not search_title and not search_abstract:
            st.warning("⚠️ Please enter a title or search query to get recommendations.")

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray; padding: 20px;'>
        <p>🤖 Scientific Paper Classification & Recommendation System</p>
        <p>Built with Python, Streamlit, and AI/ML Technologies</p>
        <p><small>🚀 Demo Mode - For full functionality, trained models are required</small></p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()