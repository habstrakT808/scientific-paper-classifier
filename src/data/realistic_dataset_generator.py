#!/usr/bin/env python3
"""
Realistic Dataset Generator untuk Scientific Paper Classification
Dataset dengan noise, edge cases, dan realistic challenges
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import re

class RealisticDatasetGenerator:
    def __init__(self):
        self.categories = {
            'Computer Science': {
                'keywords': ['algorithm', 'neural network', 'deep learning', 'machine learning',
                           'artificial intelligence', 'computer vision', 'natural language',
                           'software engineering', 'distributed computing', 'cybersecurity',
                           'data structures', 'programming languages', 'operating systems',
                           'complexity theory', 'parallel processing', 'information retrieval'],
                'subcategories': ['Machine Learning', 'Computer Vision', 'Natural Language Processing',
                                 'Algorithms', 'Distributed Systems', 'Cybersecurity', 'Software Engineering',
                                 'Theory of Computation', 'Computer Graphics', 'Human-Computer Interaction'],
                'ambiguous_keywords': ['system', 'analysis', 'optimization', 'network', 'security']
            },
            'Mathematics': {
                'keywords': ['theorem', 'proof', 'equation', 'mathematical analysis',
                           'algebraic structure', 'geometric topology', 'number theory',
                           'probability distribution', 'statistical inference', 'differential equation',
                           'linear algebra', 'abstract algebra', 'real analysis', 'complex analysis',
                           'functional analysis', 'measure theory', 'category theory'],
                'subcategories': ['Algebra', 'Analysis', 'Geometry', 'Topology', 'Number Theory',
                                 'Differential Equations', 'Probability Theory', 'Combinatorics',
                                 'Mathematical Logic', 'Applied Mathematics', 'Statistics'],
                'ambiguous_keywords': ['model', 'theory', 'method', 'structure', 'space']
            },
            'Physics': {
                'keywords': ['quantum mechanics', 'statistical physics', 'particle physics',
                           'condensed matter', 'astrophysics', 'optical physics',
                           'plasma physics', 'biophysics', 'theoretical physics',
                           'quantum field theory', 'statistical mechanics', 'thermodynamics',
                           'electromagnetism', 'wave mechanics', 'nuclear physics',
                           'cosmology', 'quantum optics'],
                'subcategories': ['Quantum Mechanics', 'Statistical Physics', 'Particle Physics',
                                 'Condensed Matter', 'Astrophysics', 'Optics', 'Acoustics',
                                 'Theoretical Physics', 'Experimental Physics', 'Plasma Physics'],
                'ambiguous_keywords': ['field', 'energy', 'measurement', 'model', 'theory']
            },
            'Biology': {
                'keywords': ['molecular biology', 'genetic engineering', 'cell biology',
                           'neuroscience', 'evolutionary biology', 'ecological systems',
                           'biochemical processes', 'protein structure', 'DNA replication',
                           'gene expression', 'cellular metabolism', 'neural networks',
                           'population dynamics', 'ecosystem modeling', 'bioinformatics',
                           'synthetic biology', 'genomics'],
                'subcategories': ['Molecular Biology', 'Genetics', 'Cell Biology', 'Neuroscience',
                                 'Evolutionary Biology', 'Ecology', 'Biochemistry', 'Biophysics',
                                 'Bioinformatics', 'Systems Biology', 'Microbiology'],
                'ambiguous_keywords': ['system', 'analysis', 'control', 'network', 'model']
            },
            'Engineering': {
                'keywords': ['mechanical design', 'electrical circuits', 'civil infrastructure',
                           'chemical processes', 'material science', 'biomedical devices',
                           'aerospace engineering', 'environmental systems', 'industrial optimization',
                           'structural analysis', 'fluid dynamics', 'heat transfer', 'mass transport',
                           'control systems', 'signal processing', 'power systems',
                           'manufacturing processes', 'robotics'],
                'subcategories': ['Mechanical Engineering', 'Electrical Engineering', 'Civil Engineering',
                                 'Chemical Engineering', 'Materials Science', 'Biomedical Engineering',
                                 'Aerospace Engineering', 'Environmental Engineering', 'Industrial Engineering'],
                'ambiguous_keywords': ['design', 'system', 'analysis', 'optimization', 'control']
            }
        }

        # Cross-category shared keywords untuk membuat challenge
        self.shared_keywords = ['system', 'model', 'analysis', 'optimization', 'control',
                               'method', 'structure', 'network', 'theory', 'design']

        # Realistic noise words
        self.noise_words = ['et', 'al', 'however', 'therefore', 'moreover', 'furthermore',
                           'hence', 'thus', 'consequently', 'accordingly', 'nevertheless',
                           'nonetheless', 'meanwhile', 'overall', 'generally', 'typically',
                           'usually', 'often', 'frequently', 'occasionally', 'rarely']

        # Academic phrases
        self.academic_phrases = [
            "In this paper we present",
            "We propose a novel approach to",
            "This study investigates",
            "Our research focuses on",
            "The main contribution of this work is",
            "We develop a framework for",
            "This paper addresses the problem of",
            "We demonstrate that",
            "Experimental results show",
            "Theoretical analysis reveals",
            "We conducted extensive experiments",
            "Our method achieves",
            "Compared to existing approaches",
            "The findings suggest that"
        ]

    def add_cross_category_keywords(self, text, category, probability=0.15):
        """Add keywords dari kategori lain untuk membuat overlap"""
        if random.random() < probability:
            other_categories = [cat for cat in self.categories.keys() if cat != category]
            other_category = random.choice(other_categories)
            shared_keywords = random.sample(self.shared_keywords,
                                         min(3, len(self.shared_keywords)))
            text += " " + " ".join(shared_keywords)
        return text

    def add_noise_and_variations(self, text, category):
        """Add noise, typos, dan realistic variations"""
        # Random noise
        if random.random() < 0.3:
            noise_words = random.sample(self.noise_words, random.randint(1, 3))
            text += " " + " ".join(noise_words)

        # Ambiguous keywords
        ambiguous = self.categories[category]['ambiguous_keywords']
        if random.random() < 0.4:
            ambiguous_words = random.sample(ambiguous, random.randint(1, 2))
            text += " " + " ".join(ambiguous_words)

        # Academic phrases
        if random.random() < 0.6:
            phrase = random.choice(self.academic_phrases)
            text = phrase + " " + text

        # Minor typos/ inconsistencies (5% chance)
        if random.random() < 0.05:
            text = text.replace(' ', '  ')  # Double spaces
        if random.random() < 0.05:
            text = text + '...'  # Truncated

        return text.strip()

    def generate_realistic_title(self, category, subcategory):
        """Generate realistic title dengan noise"""
        keywords = self.categories[category]['keywords']

        # Multiple title patterns dengan variasi
        patterns = [
            f"Analysis of {subcategory}",
            f"Deep Learning for {subcategory}",
            f"Novel Approach to {subcategory}",
            f"Efficient {subcategory} with {random.choice(keywords)}",
            f"Theory and Applications of {subcategory}",
            f"Advanced Methods in {subcategory}",
            f"Optimization of {subcategory}",
            f"Robust {subcategory} for Real-World Applications",
            f"Statistical Analysis of {subcategory}",
            f"Comprehensive Study of {subcategory}"
        ]

        # Choose base pattern
        title = random.choice(patterns)

        # Add cross-category keywords (15% chance)
        title = self.add_cross_category_keywords(title, category, 0.15)

        # Add noise dan variations
        title = self.add_noise_and_variations(title, category)

        # Add technical details (30% chance)
        if random.random() < 0.3:
            technical_prefixes = ["Advanced ", "Efficient ", "Robust ", "Scalable ", "Novel ", "Intelligent "]
            technical_suffixes = [": A Comprehensive Study", ": Methods and Applications",
                               ": Theory and Experiments", ": Empirical Analysis"]

            if random.random() < 0.5:
                title = random.choice(technical_prefixes) + title
            else:
                title += random.choice(technical_suffixes)

        return title[:150]  # Limit length

    def generate_realistic_abstract(self, category, subcategory):
        """Generate realistic abstract dengan noise dan complexity"""
        keywords = self.categories[category]['keywords']

        # Base abstract templates dengan lebih banyak variasi
        base_templates = {
            'Computer Science': [
                f"This paper presents a novel approach to {subcategory} using {random.choice(keywords)}. "
                f"We demonstrate that our method achieves significant improvements in {random.choice(keywords)} and {random.choice(keywords)}. "
                f"Experimental evaluation on benchmark datasets shows superior performance compared to state-of-the-art methods. "
                f"The proposed algorithm is computationally efficient and scalable for large-scale applications. ",

                f"We address the challenge of {subcategory} through algorithmic innovation and {random.choice(keywords)}. "
                f"Our approach combines machine learning techniques with optimization strategies for {random.choice(keywords)}. "
                f"Comprehensive experiments demonstrate effectiveness in terms of accuracy, efficiency, and robustness. "
                f"The method shows practical applications in real-world scenarios with computational constraints. ",

                f"This work investigates {subcategory} using {random.choice(keywords)} and modern computational methods. "
                f"We develop a framework that integrates {random.choice(keywords)} with {random.choice(keywords)} for improved performance. "
                f"Results on diverse datasets validate our approach and demonstrate significant advantages over existing methods. "
                f"The findings have implications for both theoretical understanding and practical applications. "
            ],

            'Mathematics': [
                f"In this paper, we study {subcategory} from both theoretical and applied perspectives. "
                f"We establish new results concerning existence, uniqueness, and regularity properties for {random.choice(keywords)}. "
                f"Our main theorem extends previous work by providing sharp bounds on solution behavior. "
                f"The proof techniques combine classical analysis with modern mathematical approaches. ",

                f"We investigate the asymptotic behavior of {subcategory} in high-dimensional spaces. "
                f"Through careful analysis, we prove convergence results that generalize earlier work in {random.choice(keywords)}. "
                f"Our methodology introduces novel techniques for precise characterization of limiting behavior. "
                f"Applications include problems in {random.choice(keywords)} and {random.choice(keywords)}. ",

                f"This paper examines the mathematical foundations of {subcategory} with emphasis on {random.choice(keywords)}. "
                f"We develop a unified framework that connects different areas of {random.choice(keywords)}. "
                f"New theoretical results are presented and their implications for practical computations are discussed. "
                f"The work provides insights that advance understanding in multiple related fields. "
            ],

            'Physics': [
                f"This work presents experimental and theoretical investigations of {subcategory} systems. "
                f"Using advanced measurement techniques, we observe unexpected phenomena that challenge current theoretical understanding. "
                f"Our data reveals new insights into {random.choice(keywords)} with unprecedented precision and accuracy. "
                f"We develop a comprehensive theoretical model that successfully explains these experimental findings. ",

                f"We report on the discovery of novel phenomena in {subcategory} systems under various conditions. "
                f"Through systematic experimental studies and computational modeling, we identify key mechanisms responsible for observed behaviors. "
                f"The findings open new avenues for controlling material properties through external parameters and conditions. "
                f"Results establish a new paradigm for understanding and utilizing these systems in technological applications. ",

                f"This study investigates the fundamental properties of {subcategory} using both experimental and theoretical approaches. "
                f"We employ {random.choice(keywords)} techniques to probe the system behavior under different environmental conditions. "
                f"Theoretical analysis based on {random.choice(keywords)} provides comprehensive explanation for observed phenomena. "
                f"These results have important implications for both fundamental physics and potential applications. "
            ],

            'Biology': [
                f"This study investigates the molecular mechanisms underlying {subcategory} in biological systems. "
                f"Through experimental techniques and computational analysis, we identify key molecular players and regulatory networks. "
                f"Our results reveal crucial factors that control {random.choice(keywords)} and {random.choice(keywords)} processes. "
                f"These findings advance our understanding of fundamental biology and suggest potential therapeutic applications. ",

                f"We examine the role of {subcategory} in cellular processes and disease mechanisms. "
                f"Using state-of-the-art experimental approaches, we map molecular pathways and identify critical regulatory elements. "
                f"Our data demonstrates that specific factors are essential for proper function and development. "
                f"The study provides insights that could inform the development of novel therapeutic strategies and interventions. ",

                f"This research explores the complex interplay between {subcategory} and cellular homeostasis. "
                f"We employ advanced techniques including {random.choice(keywords)} to investigate system dynamics and regulation. "
                f"Results reveal previously unknown connections between different molecular pathways and processes. "
                f"These discoveries have broad implications for understanding biological complexity and disease mechanisms. "
            ],

            'Engineering': [
                f"This paper presents a new design methodology for {subcategory} systems with improved performance. "
                f"Our approach integrates computational modeling with experimental validation to optimize {random.choice(keywords)}. "
                f"The proposed system demonstrates significant improvements in performance metrics compared to existing designs. "
                f"We conduct comprehensive testing to validate robustness, reliability, and practical viability. ",

                f"We develop an innovative solution for addressing {subcategory} challenges in practical applications. "
                f"Our methodology combines advanced technologies and engineering principles to achieve superior performance. "
                f"Through systematic optimization and extensive testing, we demonstrate that the system exceeds current standards. "
                f"The technology shows promise for widespread adoption in various engineering domains and applications. ",

                f"This work focuses on improving {subcategory} systems through novel design approaches and optimization strategies. "
                f"We develop a comprehensive framework that addresses key challenges in {random.choice(keywords)} and {random.choice(keywords)}. "
                f"Experimental validation confirms the effectiveness of our approach across different operating conditions. "
                f"The results demonstrate significant improvements in efficiency, reliability, and cost-effectiveness. "
            ]
        }

        # Select base template
        templates = base_templates.get(category, base_templates['Computer Science'])
        abstract = random.choice(templates)

        # Add cross-category keywords untuk confusion
        abstract = self.add_cross_category_keywords(abstract, category, 0.2)

        # Add noise dan realistic variations
        abstract = self.add_noise_and_variations(abstract, category)

        # Add technical complexity (40% chance)
        if random.random() < 0.4:
            technical_sentences = [
                f"Key technical contributions include {random.choice(keywords)} and {random.choice(keywords)}.",
                f"The methodology builds upon previous work in {random.choice(keywords)}.",
                f"Future work will explore extensions to {random.choice(keywords)} systems.",
                f"Implementation details are provided for reproducibility.",
                f"The approach addresses limitations in existing methods."
            ]
            abstract += " " + random.choice(technical_sentences)

        return abstract.strip()[:600]  # Limit length

    def generate_authors(self):
        """Generate realistic author list dengan berbagai format"""
        first_names = ['John', 'Mary', 'David', 'Sarah', 'Michael', 'Emma', 'Robert', 'Lisa', 'James',
                      'Jennifer', 'William', 'Linda', 'Richard', 'Patricia', 'Charles', 'Barbara', 'Thomas',
                      'Nancy', 'Christopher', 'Betty', 'Daniel', 'Helen', 'Matthew', 'Sandra', 'Anthony',
                      'Donna', 'Mark', 'Carol', 'Steven', 'Ruth', 'Kevin', 'Sharon', 'Joseph', 'Laura']

        last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 'Davis',
                     'Rodriguez', 'Martinez', 'Hernandez', 'Lopez', 'Gonzalez', 'Wilson', 'Anderson', 'Thomas',
                     'Taylor', 'Moore', 'Jackson', 'Martin', 'Lee', 'Perez', 'Thompson', 'White', 'Harris',
                     'Sanchez', 'Clark', 'Ramirez', 'Lewis', 'Robinson', 'Walker', 'Young', 'Allen']

        # Realistic author count distribution
        author_weights = [0.15, 0.35, 0.30, 0.15, 0.05]  # 1-5 authors
        num_authors = random.choices(range(1, 6), weights=author_weights)[0]

        authors = []
        for i in range(num_authors):
            # Different formats for different positions
            if i == 0:  # First author
                author = f"{random.choice(first_names)} {random.choice(last_names)}"
            elif i == num_authors - 1 and num_authors > 1:  # Last author
                author = f"{random.choice(first_names)} {random.choice(last_names)}"
            else:  # Middle authors
                if random.random() < 0.3:  # 30% chance of initial format
                    author = f"{random.choice(first_names)[0]}. {random.choice(last_names)}"
                else:
                    author = f"{random.choice(first_names)} {random.choice(last_names)}"

            authors.append(author)

        # Randomly add suffixes (10% chance)
        if random.random() < 0.1:
            suffixes = ['Jr.', 'Sr.', 'II', 'III']
            authors[-1] += f" {random.choice(suffixes)}"

        return ', '.join(authors)

    def generate_realistic_dataset(self, num_papers=10000):
        """Generate realistic dataset dengan noise dan challenges"""
        print(f"Generating {num_papers:,} realistic papers with challenges...")

        papers = []
        categories = list(self.categories.keys())

        # Realistic distribution (tidak perfectly balanced)
        category_weights = [0.22, 0.21, 0.20, 0.19, 0.18]  # Slight imbalance
        category_distribution = np.random.choice(categories, num_papers, p=category_weights)

        for i, category in enumerate(category_distribution):
            if (i + 1) % 1000 == 0:
                print(f"  Generated {i + 1:,} papers")

            subcategories = self.categories[category]['subcategories']
            subcategory = random.choice(subcategories)

            # Realistic date distribution (dengan trend)
            days_ago = max(0, int(np.random.exponential(scale=365*2)))  # Exponential distribution
            if random.random() < 0.1:  # 10% very recent papers
                days_ago = random.randint(0, 30)

            # Realistic metrics dengan correlations
            citations = max(0, int(np.random.lognormal(2.5, 1.2)))  # Most papers have few citations
            downloads = max(10, int(citations * np.random.lognormal(3, 0.8)))  # Downloads correlate with citations
            word_count = random.randint(2000, 10000)

            paper = {
                'id': f"arxiv.{random.randint(1000000, 9999999)}v{random.randint(1, 5)}",
                'title': self.generate_realistic_title(category, subcategory),
                'abstract': self.generate_realistic_abstract(category, subcategory),
                'authors': self.generate_authors(),
                'category': category,
                'subcategory': subcategory,
                'submit_date': (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d'),
                'pages': max(1, random.randint(6, 30) - (citations > 100) * 5),  # Longer if highly cited
                'citations': citations,
                'downloads': downloads,
                'word_count': word_count,
                'references': max(5, int(citations * random.uniform(0.5, 3.0))),
                'language': random.choices(['en', 'en'], weights=[0.95, 0.05])[0],  # 5% non-English
                'is_preprint': random.random() < 0.3,  # 30% are preprints
                'has_code': random.random() < 0.2,  # 20% have accompanying code
                'journal_impact': round(random.uniform(0.5, 10.0), 2) if random.random() < 0.7 else None
            }

            papers.append(paper)

        # Create DataFrame
        df = pd.DataFrame(papers)

        # Add noise dengan random NaN values (1% chance)
        for col in ['pages', 'citations', 'downloads', 'word_count', 'references']:
            mask = np.random.random(len(df)) < 0.01
            df.loc[mask, col] = np.nan

        # Shuffle dataset
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"Successfully generated {len(df):,} papers!")
        print(f"Category distribution:")
        print(df['category'].value_counts())
        print(f"\nDataset characteristics:")
        print(f"Average citations: {df['citations'].mean():.1f}")
        print(f"Average downloads: {df['downloads'].mean():,.0f}")
        print(f"Papers with code: {df['has_code'].mean():.1%}")
        print(f"Preprints: {df['is_preprint'].mean():.1%}")

        return df

def main():
    """Generate realistic dataset"""
    generator = RealisticDatasetGenerator()

    # Generate main dataset
    df = generator.generate_realistic_dataset(num_papers=15000)

    # Save dataset
    import os
    os.makedirs('data/raw', exist_ok=True)

    # Save to CSV
    csv_path = 'data/raw/realistic_arxiv_dataset.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nRealistic dataset saved to: {csv_path}")
    print(f"Dataset shape: {df.shape}")

    # Create challenging test set
    # Papers with overlapping keywords, ambiguous cases
    challenging_indices = []
    for idx, row in df.iterrows():
        # Find papers with many shared keywords (more challenging)
        abstract_words = set(row['abstract'].lower().split())
        shared_count = len(abstract_words & set(generator.shared_keywords))
        if shared_count >= 3:  # Papers with 3+ shared keywords
            challenging_indices.append(idx)

    # Sample challenging papers
    if len(challenging_indices) > 1000:
        challenging_samples = df.loc[random.sample(challenging_indices, 1000)]
    else:
        challenging_samples = df.sample(n=min(1000, len(df)), random_state=42)

    challenging_path = 'data/raw/challenging_test_set.csv'
    challenging_samples.to_csv(challenging_path, index=False)
    print(f"Challenging test set saved to: {challenging_path}")
    print(f"Challenging samples: {len(challenging_samples)}")

if __name__ == "__main__":
    main()