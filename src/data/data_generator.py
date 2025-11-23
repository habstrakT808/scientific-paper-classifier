import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import json

class ArxivDataGenerator:
    def __init__(self):
        self.categories = {
            'Computer Science': ['Machine Learning', 'Computer Vision', 'Natural Language Processing',
                               'Algorithms', 'Databases', 'Software Engineering', 'Computer Networks'],
            'Physics': ['Quantum Physics', 'Astrophysics', 'Condensed Matter', 'Particle Physics',
                       'Optical Physics', 'Plasma Physics', 'Biological Physics'],
            'Mathematics': ['Algebra', 'Analysis', 'Geometry', 'Topology', 'Number Theory',
                          'Probability Theory', 'Statistics', 'Applied Mathematics'],
            'Biology': ['Molecular Biology', 'Genetics', 'Ecology', 'Evolution', 'Bioinformatics',
                       'Neuroscience', 'Cell Biology', 'Immunology'],
            'Engineering': ['Mechanical Engineering', 'Electrical Engineering', 'Civil Engineering',
                           'Chemical Engineering', 'Biomedical Engineering', 'Aerospace Engineering']
        }

        self.keywords = {
            'Machine Learning': ['neural networks', 'deep learning', 'supervised learning', 'unsupervised learning',
                               'reinforcement learning', 'classification', 'regression', 'clustering', 'CNN', 'RNN'],
            'Computer Vision': ['image processing', 'object detection', 'image segmentation', 'feature extraction',
                              'convolutional neural networks', 'computer graphics', 'image recognition'],
            'Natural Language Processing': ['text processing', 'sentiment analysis', 'machine translation',
                                          'named entity recognition', 'language models', 'BERT', 'transformer'],
            'Quantum Physics': ['quantum mechanics', 'quantum computing', 'quantum entanglement', 'wave function',
                              'quantum field theory', 'quantum information', 'superposition'],
            'Astrophysics': ['black holes', 'dark matter', 'dark energy', 'galaxies', 'cosmology',
                           'stellar evolution', 'planetary science', 'gravitational waves']
        }

    def generate_abstract(self, subcategory):
        """Generate realistic abstract based on subcategory"""
        keyword_list = self.keywords.get(subcategory, ['research', 'analysis', 'method', 'results', 'conclusion'])

        abstract_templates = [
            f"This paper presents a novel approach to {random.choice(keyword_list)} using advanced {random.choice(keyword_list)} techniques. "
            f"We demonstrate significant improvements over existing methods through comprehensive {random.choice(keyword_list)}. "
            f"Our results show {random.randint(10, 95)}% improvement in {random.choice(keyword_list)} performance metrics. "
            f"The proposed method achieves state-of-the-art results on {random.choice(keyword_list)} benchmark datasets.",

            f"We investigate the {random.choice(keyword_list)} problem using {random.choice(keyword_list)} methodology. "
            f"Through extensive experimentation, we validate our approach across {random.randint(3, 10)} different scenarios. "
            f"Statistical analysis reveals {random.choice(['significant', 'moderate', 'substantial'])} improvements "
            f"in {random.choice(keyword_list)} compared to baseline methods.",

            f"This research addresses the challenging problem of {random.choice(keyword_list)} in {random.choice(keyword_list)}. "
            f"We propose a {random.choice(['new', 'improved', 'innovative'])} framework that combines {random.choice(keyword_list)} "
            f"with {random.choice(keyword_list)}. Experimental results demonstrate the effectiveness of our approach "
            f"with {random.randint(5, 50)}% reduction in {random.choice(keyword_list)}."
        ]

        return random.choice(abstract_templates)

    def generate_title(self, subcategory):
        """Generate realistic title based on subcategory"""
        keyword_list = self.keywords.get(subcategory, ['analysis', 'method', 'approach', 'system'])

        title_templates = [
            f"A Novel Approach to {random.choice(keyword_list).title()} Using {random.choice(keyword_list).title()}",
            f"Deep Learning-based {random.choice(keyword_list).title()} for {random.choice(keyword_list).title()}",
            f"Efficient {random.choice(keyword_list).title()} through {random.choice(keyword_list).title()}",
            f"Advances in {random.choice(keyword_list).title()}: A {random.choice(['Systematic', 'Comprehensive', 'Novel'])} Study",
            f"{random.choice(keyword_list).title()} Optimization: Methods and Applications"
        ]

        return random.choice(title_templates)

    def generate_authors(self):
        """Generate realistic author names"""
        first_names = ['John', 'Jane', 'Michael', 'Sarah', 'David', 'Emma', 'Robert', 'Maria', 'William', 'Jennifer']
        last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 'Davis', 'Rodriguez', 'Martinez']

        num_authors = random.randint(1, 4)
        authors = []
        for _ in range(num_authors):
            author = f"{random.choice(first_names)} {random.choice(last_names)}"
            authors.append(author)

        return authors

    def generate_dataset(self, num_papers=10000):
        """Generate complete arXiv-style dataset"""
        papers = []

        print(f"Generating {num_papers} papers...")

        for i in range(num_papers):
            if i % 1000 == 0:
                print(f"Generated {i}/{num_papers} papers")

            # Random category and subcategory
            category = random.choice(list(self.categories.keys()))
            subcategory = random.choice(self.categories[category])

            # Generate paper details
            paper = {
                'id': f"arXiv:{random.randint(2000, 2024)}.{random.randint(10000, 99999)}v1",
                'title': self.generate_title(subcategory),
                'abstract': self.generate_abstract(subcategory),
                'authors': self.generate_authors(),
                'category': category,
                'subcategory': subcategory,
                'submit_date': (datetime.now() - timedelta(days=random.randint(1, 365))).strftime('%Y-%m-%d'),
                'pages': random.randint(5, 25),
                'citations': random.randint(0, 500),
                'downloads': random.randint(100, 10000)
            }

            papers.append(paper)

        print(f"Successfully generated {len(papers)} papers!")
        return pd.DataFrame(papers)

    def save_dataset(self, df, filename='data/raw/arxiv_dataset.csv'):
        """Save dataset to CSV"""
        df.to_csv(filename, index=False)
        print(f"Dataset saved to {filename}")

        # Also save a smaller version for quick testing
        df_small = df.head(1000)
        small_filename = filename.replace('.csv', '_small.csv')
        df_small.to_csv(small_filename, index=False)
        print(f"Small dataset saved to {small_filename}")

def main():
    generator = ArxivDataGenerator()

    # Generate dataset
    df = generator.generate_dataset(num_papers=5000)

    # Save dataset
    generator.save_dataset(df)

    # Display dataset info
    print("\nDataset Statistics:")
    print(f"Total papers: {len(df)}")
    print(f"Categories: {df['category'].nunique()}")
    print(f"Subcategories: {df['subcategory'].nunique()}")
    print("\nCategory distribution:")
    print(df['category'].value_counts())

    return df

if __name__ == "__main__":
    df = main()