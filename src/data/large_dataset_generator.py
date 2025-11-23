#!/usr/bin/env python3
"""
Large Dataset Generator untuk Scientific Paper Classification
Dataset 50,000+ papers dengan kualitas tinggi
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

class LargeDatasetGenerator:
    def __init__(self):
        self.categories = {
            'Computer Science': {
                'keywords': ['algorithm', 'neural network', 'deep learning', 'machine learning',
                           'artificial intelligence', 'computer vision', 'natural language',
                           'software engineering', 'distributed computing', 'cybersecurity',
                           'data structures', 'programming languages', 'operating systems'],
                'subcategories': ['Machine Learning', 'Computer Vision', 'Natural Language Processing',
                                 'Algorithms', 'Distributed Systems', 'Cybersecurity', 'Software Engineering']
            },
            'Mathematics': {
                'keywords': ['theorem', 'proof', 'equation', 'mathematical analysis',
                           'algebraic structure', 'geometric topology', 'number theory',
                           'probability distribution', 'statistical inference', 'differential equation',
                           'linear algebra', 'abstract algebra', 'real analysis', 'complex analysis'],
                'subcategories': ['Algebra', 'Analysis', 'Geometry', 'Topology', 'Number Theory',
                                 'Differential Equations', 'Probability Theory', 'Combinatorics']
            },
            'Physics': {
                'keywords': ['quantum mechanics', 'statistical physics', 'particle physics',
                           'condensed matter', 'astrophysics', 'optical physics',
                           'plasma physics', 'biophysics', 'theoretical physics',
                           'quantum field theory', 'statistical mechanics', 'thermodynamics',
                           'electromagnetism', 'wave mechanics', 'nuclear physics'],
                'subcategories': ['Quantum Mechanics', 'Statistical Physics', 'Particle Physics',
                                 'Condensed Matter', 'Astrophysics', 'Optics', 'Acoustics']
            },
            'Biology': {
                'keywords': ['molecular biology', 'genetic engineering', 'cell biology',
                           'neuroscience', 'evolutionary biology', 'ecological systems',
                           'biochemical processes', 'protein structure', 'DNA replication',
                           'gene expression', 'cellular metabolism', 'neural networks',
                           'population dynamics', 'ecosystem modeling'],
                'subcategories': ['Molecular Biology', 'Genetics', 'Cell Biology', 'Neuroscience',
                                 'Evolutionary Biology', 'Ecology', 'Biochemistry', 'Biophysics']
            },
            'Engineering': {
                'keywords': ['mechanical design', 'electrical circuits', 'civil infrastructure',
                           'chemical processes', 'material science', 'biomedical devices',
                           'aerospace engineering', 'environmental systems', 'industrial optimization',
                           'structural analysis', 'fluid dynamics', 'heat transfer', 'mass transport',
                           'control systems', 'signal processing', 'power systems'],
                'subcategories': ['Mechanical Engineering', 'Electrical Engineering', 'Civil Engineering',
                                 'Chemical Engineering', 'Materials Science', 'Biomedical Engineering']
            }
        }

    def generate_title(self, category, subcategory):
        """Generate realistic paper title"""
        keywords = self.categories[category]['keywords']

        # Multiple title patterns
        patterns = [
            f"Deep Learning for {subcategory}",
            f"Analysis of {subcategory} Using {random.choice(keywords)}",
            f"Novel Approach to {subcategory}",
            f"Efficient {subcategory} with {random.choice(keywords)}",
            f"Theory and Applications of {subcategory}",
            f"Advanced Methods in {subcategory}",
            f"Optimization of {subcategory}",
            f"Robust {subcategory} for Real-World Applications"
        ]

        title = random.choice(patterns)

        # Add variations
        if random.random() < 0.3:
            prefixes = ["Advanced ", "Efficient ", "Robust ", "Scalable ", "Novel "]
            title = random.choice(prefixes) + title

        if random.random() < 0.2:
            suffixes = [": A Comprehensive Study", " in Practice",
                       ": Methods and Applications", ": Theory and Experiments"]
            title += random.choice(suffixes)

        return title

    def generate_abstract(self, category, subcategory):
        """Generate realistic abstract"""
        keywords = self.categories[category]['keywords']

        # Base abstract templates
        if category == 'Computer Science':
            abstracts = [
                f"This paper presents a novel approach to {subcategory} using deep neural networks. "
                f"We demonstrate that our method achieves state-of-the-art performance on benchmark datasets. "
                f"Experimental results show significant improvements in accuracy and efficiency. "
                f"The proposed solution is computationally efficient and scalable for large datasets. "
                f"Key concepts include: {random.sample(keywords, 3)[0]}, {random.sample(keywords, 3)[1]}, {random.sample(keywords, 3)[2]}.",

                f"We address the challenge of {subcategory} through algorithmic innovation. "
                f"Our approach combines machine learning with optimization strategies. "
                f"Comprehensive evaluation demonstrates superior performance in terms of accuracy, efficiency, and robustness. "
                f"The method shows promise for real-world applications with computational constraints. "
                f"The work advances the field of {random.choice(keywords)}."
            ]
        elif category == 'Mathematics':
            abstracts = [
                f"In this paper, we investigate {subcategory} from a theoretical standpoint. "
                f"We establish new results concerning existence, uniqueness, and regularity properties. "
                f"Our main theorem extends previous work by providing sharp bounds on solution behavior. "
                f"The proof techniques combine classical analysis with modern mathematical approaches. "
                f"Applications include problems in {random.choice(keywords)} and {random.choice(keywords)}.",

                f"We study the asymptotic behavior of {subcategory} in high-dimensional spaces. "
                f"Through careful analysis, we prove convergence results that generalize earlier work. "
                f"Our methodology introduces novel techniques for precise characterization of limiting behavior. "
                f"The theoretical framework provides foundation for future research in related domains."
            ]
        elif category == 'Physics':
            abstracts = [
                f"This work presents experimental and theoretical investigations of {subcategory}. "
                f"Using advanced measurement techniques, we observe unexpected phenomena that challenge current understanding. "
                f"Our data reveals new insights with unprecedented precision. "
                f"We develop a theoretical model that successfully explains these findings. "
                f"The results have important implications for both fundamental physics and applications in {random.choice(keywords)}.",

                f"We report on the discovery of novel phenomena in {subcategory} systems. "
                f"Through systematic experimental studies and computational modeling, we demonstrate key mechanisms. "
                f"The findings open new avenues for controlling material properties through external parameters. "
                f"Our results establish a new paradigm for understanding and utilizing these systems in technological applications."
            ]
        elif category == 'Biology':
            abstracts = [
                f"This study investigates the molecular basis of {subcategory} in biological systems. "
                f"Through experimental techniques and computational analysis, we identify key molecular players. "
                f"Our results reveal crucial factors that regulate biological processes. "
                f"These findings advance our understanding of fundamental biology and suggest therapeutic applications. "
                f"The study provides insights for developing new strategies for {random.choice(keywords)}.",

                f"We examine the role of {subcategory} in cellular processes. "
                f"Using state-of-the-art experimental approaches, we map molecular pathways. "
                f"Our data demonstrates that specific factors are essential for proper function. "
                f"The study provides insights that could inform the development of therapeutic strategies."
            ]
        else:  # Engineering
            abstracts = [
                f"This paper presents a new design methodology for {subcategory} systems. "
                f"Our approach integrates computational modeling with experimental validation. "
                f"The proposed system demonstrates significant improvements in performance metrics. "
                f"We conduct comprehensive testing to validate robustness and reliability. "
                f"The results show practical viability for industrial implementation.",

                f"We develop an innovative solution for addressing {subcategory} challenges. "
                f"Our methodology combines advanced technologies to achieve superior performance. "
                f"Through systematic optimization and testing, we demonstrate that the system exceeds current standards. "
                f"The technology shows promise for widespread adoption in engineering applications."
            ]

        return random.choice(abstracts)

    def generate_authors(self):
        """Generate realistic author list"""
        first_names = ['John', 'Mary', 'David', 'Sarah', 'Michael', 'Emma', 'Robert', 'Lisa',
                      'James', 'Jennifer', 'William', 'Linda', 'Richard', 'Patricia', 'Charles', 'Barbara']
        last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 'Davis',
                     'Rodriguez', 'Martinez', 'Hernandez', 'Lopez', 'Gonzalez', 'Wilson', 'Anderson', 'Thomas']

        num_authors = random.choices([1, 2, 3, 4], weights=[0.2, 0.4, 0.3, 0.1])[0]
        authors = []

        for _ in range(num_authors):
            author = f"{random.choice(first_names)} {random.choice(last_names)}."
            authors.append(author)

        return ', '.join(authors)

    def generate_dataset(self, num_papers=50000):
        """Generate large realistic dataset"""
        print(f"Generating {num_papers:,} papers...")

        papers = []
        categories = list(self.categories.keys())
        papers_per_category = num_papers // len(categories)

        for category in categories:
            print(f"Generating papers for {category}...")
            subcategories = self.categories[category]['subcategories']

            for i in range(papers_per_category):
                subcategory = random.choice(subcategories)

                paper = {
                    'id': f"arxiv.{random.randint(1000000, 9999999)}",
                    'title': self.generate_title(category, subcategory),
                    'abstract': self.generate_abstract(category, subcategory),
                    'authors': self.generate_authors(),
                    'category': category,
                    'subcategory': subcategory,
                    'submit_date': (datetime.now() - timedelta(days=random.randint(0, 365*5))).strftime('%Y-%m-%d'),
                    'pages': random.randint(8, 25),
                    'citations': max(0, int(np.random.lognormal(3, 1.5))),
                    'downloads': max(100, int(np.random.lognormal(6, 1.0))),
                    'word_count': random.randint(3000, 8000),
                    'references': random.randint(20, 80)
                }

                papers.append(paper)

                # Progress indicator
                if (i + 1) % 2000 == 0:
                    print(f"  Generated {i + 1:,} papers for {category}")

        # Create DataFrame
        df = pd.DataFrame(papers)

        # Shuffle dataset
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"Successfully generated {len(df):,} papers!")
        print(f"Category distribution:")
        print(df['category'].value_counts())

        return df

def main():
    """Generate large dataset"""
    generator = LargeDatasetGenerator()

    # Generate large dataset
    df = generator.generate_dataset(num_papers=50000)

    # Save dataset
    import os
    os.makedirs('data/raw', exist_ok=True)

    # Save to CSV
    csv_path = 'data/raw/large_arxiv_dataset.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nDataset saved to: {csv_path}")
    print(f"Dataset shape: {df.shape}")

    # Display statistics
    print(f"\nDataset Statistics:")
    print(f"Total papers: {len(df):,}")
    print(f"Categories: {df['category'].nunique()}")
    print(f"Subcategories: {df['subcategory'].nunique()}")
    print(f"Average citations: {df['citations'].mean():.1f}")
    print(f"Average downloads: {df['downloads'].mean():,.0f}")

    # Create smaller version for quick testing
    df_small = df.sample(n=5000, random_state=42)
    small_path = 'data/raw/small_arxiv_dataset.csv'
    df_small.to_csv(small_path, index=False)
    print(f"\nSmall dataset (5k papers) saved to: {small_path}")

if __name__ == "__main__":
    main()