#!/usr/bin/env python3
"""
Realistic academic paper data generator without external dependencies
"""

import pandas as pd
import numpy as np
import random

class RealisticPaperGenerator:
    def __init__(self, seed=42):
        np.random.seed(seed)
        random.seed(seed)

        # Sample academic names for authors
        self.author_names = [
            "Smith J.", "Johnson A.", "Williams B.", "Brown C.", "Jones D.", "Garcia M.", "Miller R.",
            "Davis L.", "Rodriguez K.", "Martinez S.", "Hernandez T.", "Lopez P.", "Gonzalez J.",
            "Wilson E.", "Anderson M.", "Thomas N.", "Taylor S.", "Moore D.", "Jackson R.",
            "Martin K.", "Lee J.", "Thompson C.", "White P.", "Harris M.", "Sanchez A.",
            "Clark L.", "Ramirez J.", "Lewis R.", "Robinson W.", "Walker H.", "Young M.",
            "Allen K.", "King L.", "Wright B.", "Scott G.", "Torres R.", "Nguyen D.",
            "Hill J.", "Flores M.", "Green C.", "Adams R.", "Baker C.", "Nelson J.",
            "Carter D.", "Mitchell J.", "Perez R.", "Roberts D.", "Turner M.", "Phillips A.",
            "Campbell J.", "Parker S.", "Evans D.", "Edwards M.", "Collins R.", "Stewart J.",
            "Sanchez T.", "Morris M.", "Rogers J.", "Reed D.", "Cook M.", "Morgan D.",
            "Bell A.", "Murphy J.", "Bailey R.", "Rivera M.", "Cooper D.", "Richardson J.",
            "Cox R.", "Howard D.", "Ward A.", "Torres M.", "Peterson K.", "Gray G.",
            "Ramirez J.", "James N.", "Watson M.", "Brooks D.", "Kelly M.", "Sanders J."
        ]

        # Realistic academic vocabulary based on actual papers
        self.vocab = {
            'Computer Science': {
                'methods': ['algorithm', 'optimization', 'machine learning', 'neural network', 'deep learning',
                           'artificial intelligence', 'data mining', 'computer vision', 'natural language processing',
                           'distributed computing', 'parallel processing', 'big data', 'cloud computing', 'cybersecurity',
                           'software engineering', 'database systems', 'information retrieval', 'graph theory'],
                'terms': ['framework', 'architecture', 'system', 'platform', 'application', 'implementation',
                         'performance', 'scalability', 'efficiency', 'robustness', 'flexibility', 'accuracy'],
                'venues': ['IEEE Transactions on Computers', 'ACM Computing Surveys', 'Neural Information Processing Systems',
                          'International Conference on Machine Learning', 'Computer Vision and Pattern Recognition',
                          'Association for Computational Linguistics', 'Knowledge Discovery and Data Mining'],
                'metrics': ['accuracy', 'precision', 'recall', 'F1-score', 'RMSE', 'MAE', 'computational complexity']
            },
            'Physics': {
                'methods': ['quantum mechanics', 'statistical mechanics', 'thermodynamics', 'electromagnetism',
                           'particle physics', 'nuclear physics', 'optical physics', 'condensed matter',
                           'astrophysics', 'cosmology', 'plasma physics', 'biophysics'],
                'terms': ['particle', 'wave', 'energy', 'momentum', 'field', 'force', 'potential', 'quantum state',
                         'entanglement', 'superposition', 'relativity', 'space-time', 'dark matter', 'dark energy'],
                'venues': ['Physical Review Letters', 'Nature Physics', 'Science', 'Journal of High Energy Physics',
                          'Astrophysical Journal', 'Reviews of Modern Physics', 'Physical Review A/B/D/E'],
                'metrics': ['electron volts', 'femtoseconds', 'nanometers', 'tesla', 'kelvin', 'cross-section']
            },
            'Mathematics': {
                'methods': ['proof', 'theorem', 'lemma', 'corollary', 'conjecture', 'axiom', 'postulate',
                           'mathematical induction', 'contradiction', 'construction', 'analysis', 'topology',
                           'algebra', 'geometry', 'calculus', 'differential equations'],
                'terms': ['function', 'set', 'group', 'ring', 'field', 'vector space', 'manifold', 'topological space',
                         'metric space', 'measure', 'probability', 'statistics', 'optimization', 'convergence'],
                'venues': ['Annals of Mathematics', 'Journal of the American Mathematical Society', 'Inventiones Mathematicae',
                          'Acta Mathematica', 'Duke Mathematical Journal', 'Advances in Mathematics'],
                'metrics': ['convergence rate', 'error bound', 'complexity class', 'big-O notation']
            },
            'Biology': {
                'methods': ['experimental', 'observational', 'longitudinal study', 'case-control', 'randomized trial',
                           'microscopy', 'sequencing', 'PCR', 'gel electrophoresis', 'chromatography', 'spectroscopy'],
                'terms': ['gene', 'protein', 'DNA', 'RNA', 'cell', 'tissue', 'organism', 'metabolism', 'synthesis',
                         'expression', 'regulation', 'mutation', 'evolution', 'ecosystem', 'biodiversity'],
                'venues': ['Nature', 'Science', 'Cell', 'Proceedings of the National Academy of Sciences',
                          'Nature Genetics', 'Molecular Cell', 'Journal of Biological Chemistry', 'Ecology Letters'],
                'metrics': ['fold change', 'p-value', 'confidence interval', 'effect size', 'correlation coefficient']
            },
            'Engineering': {
                'methods': ['design', 'simulation', 'optimization', 'finite element analysis', 'computational fluid dynamics',
                           'control theory', 'signal processing', 'manufacturing', 'testing', 'validation', 'prototyping'],
                'terms': ['system', 'component', 'device', 'structure', 'material', 'process', 'efficiency', 'performance',
                         'reliability', 'robustness', 'scalability', 'sustainability', 'cost-effectiveness'],
                'venues': ['IEEE Transactions on Engineering', 'ASME Journal of Engineering', 'Engineering Applications',
                          'Journal of Mechanical Design', 'Renewable Energy', 'Applied Energy'],
                'metrics': ['yield rate', 'failure rate', 'mean time between failures', 'energy efficiency', 'cost-benefit ratio']
            }
        }

        # Common academic terms across all fields
        self.common_terms = [
            'analysis', 'method', 'approach', 'technique', 'algorithm', 'model', 'framework', 'system',
            'performance', 'evaluation', 'validation', 'experiment', 'results', 'conclusion', 'future work',
            'application', 'implementation', 'optimization', 'improvement', 'novel', 'efficient', 'effective',
            'robust', 'scalable', 'flexible', 'accurate', 'precise', 'reliable', 'comprehensive'
        ]

    def generate_realistic_title(self, category):
        """Generate realistic academic paper titles"""
        category_data = self.vocab[category]

        title_patterns = [
            f"A {random.choice(['novel', 'new', 'improved', 'advanced', 'efficient'])} {random.choice(category_data['methods'])} for {random.choice(category_data['terms'])}",
            f"{random.choice(category_data['methods'])} in {random.choice(category_data['terms'])}: {random.choice(['A', 'An'])} {random.choice(['approach', 'method', 'framework', 'system'])}",
            f"Analysis and {random.choice(['improvement', 'optimization', 'enhancement'])} of {random.choice(category_data['terms'])} using {random.choice(category_data['methods'])}",
            f"{random.choice(category_data['terms'])}: {random.choice(['Theory', 'Applications', 'Methods', 'Analysis', 'Design'])} and {random.choice(['Implementation', 'Practice'])}",
            f"Towards {random.choice(['better', 'improved', 'efficient', 'scalable'])} {random.choice(category_data['methods'])} for {random.choice(category_data['terms'])}"
        ]

        return random.choice(title_patterns)

    def generate_realistic_abstract(self, category, title):
        """Generate realistic abstracts based on category and title"""
        category_data = self.vocab[category]

        # Start with problem statement
        problem_starters = [
            f"This paper addresses the challenge of",
            f"We propose a solution to the problem of",
            f"The increasing complexity of modern {random.choice(category_data['terms'])} requires",
            f"Traditional approaches to {random.choice(category_data['methods'])} face limitations in",
            f"In this work, we tackle the issue of"
        ]

        # Method description
        method_patterns = [
            f"We develop a {random.choice(['novel', 'innovative', 'advanced'])} {random.choice(category_data['methods'])} that",
            f"Our approach combines {random.choice(category_data['methods'])} with {random.choice(category_data['terms'])} to",
            f"We introduce a {random.choice(['framework', 'methodology', 'paradigm'])} based on",
            f"The proposed system utilizes {random.choice(category_data['methods'])} to achieve",
            f"We present a {random.choice(['comprehensive', 'systematic', 'rigorous'])} analysis of"
        ]

        # Results and evaluation
        result_patterns = [
            f"Experimental results demonstrate {random.choice(['significant', 'substantial', 'considerable'])} improvements in",
            f"Our evaluation shows {random.choice(['superior', 'competitive', 'promising'])} performance compared to",
            f"The proposed method achieves {random.choice(['state-of-the-art', 'competitive', 'favorable'])} results in",
            f"We validate our approach through extensive experiments on",
            f"Performance analysis indicates {random.choice(['robustness', 'efficiency', 'scalability', 'accuracy'])} improvements of"
        ]

        # Build abstract
        abstract_parts = []

        # Problem statement (1-2 sentences)
        problem = random.choice(problem_starters)
        if category == 'Computer Science':
            problem += f" {random.choice(['scalability', 'efficiency', 'accuracy'])} in {random.choice(category_data['terms'])}."
        elif category == 'Physics':
            problem += f" understanding {random.choice(category_data['terms'])} at the {random.choice(['quantum', 'macroscopic', 'microscopic'])} level."
        elif category == 'Mathematics':
            problem += f" {random.choice(['proving', 'establishing', 'characterizing'])} properties of {random.choice(category_data['terms'])}."
        elif category == 'Biology':
            problem += f" {random.choice(['understanding', 'manipulating', 'analyzing'])} {random.choice(category_data['terms'])} in {random.choice(['cells', 'organisms', 'ecosystems'])}."
        else:  # Engineering
            problem += f" {random.choice(['designing', 'optimizing', 'implementing'])} {random.choice(category_data['terms'])} for {random.choice(['industrial', 'commercial', 'research'])} applications."

        abstract_parts.append(problem)

        # Method description (1-2 sentences)
        method = random.choice(method_patterns)
        if category in ['Computer Science', 'Engineering']:
            method += f" {random.choice(['optimize', 'improve', 'enhance'])} {random.choice(category_data['metrics'])}."
        elif category in ['Physics', 'Mathematics']:
            method += f" {random.choice(['prove', 'demonstrate', 'establish'])} {random.choice(['theoretical', 'mathematical', 'fundamental'])} properties."
        else:  # Biology
            method += f" {random.choice(['measure', 'analyze', 'characterize'])} {random.choice(category_data['metrics'])}."

        abstract_parts.append(method)

        # Results (1 sentence)
        result = random.choice(result_patterns)
        if category == 'Computer Science':
            result += f" {random.choice(['accuracy', 'efficiency', 'scalability'])} metrics, achieving {random.uniform(85, 99):.1f}% {random.choice(['accuracy', 'improvement', 'efficiency'])}."
        elif category == 'Physics':
            result += f" {random.choice(['precision', 'accuracy', 'sensitivity'])} in {random.choice(['measurements', 'predictions', 'observations'])}."
        elif category == 'Mathematics':
            result += f" {random.choice(['convergence', 'bounds', 'estimates'])} and {random.choice(['theoretical', 'practical'])} implications."
        elif category == 'Biology':
            result += f" {random.choice(['statistical significance', 'biological relevance', 'reproducibility'])} with p-values {random.choice(['< 0.001', '< 0.01', '< 0.05'])}."
        else:  # Engineering
            result += f" {random.choice(['cost reduction', 'efficiency gains', 'performance improvements'])} of {random.uniform(15, 45):.1f}%."

        abstract_parts.append(result)

        # Conclusion/future work (1 sentence)
        conclusion = random.choice([
            f"These findings open new avenues for {random.choice(category_data['methods'])}.",
            f"Future work will focus on {random.choice(['extending', 'improving', 'optimizing'])} this approach.",
            f"The results demonstrate the potential of {random.choice(category_data['methods'])} in practical applications.",
            f"This research contributes to the advancement of {random.choice(category_data['terms'])}."
        ])

        abstract_parts.append(conclusion)

        return ' '.join(abstract_parts)

    def generate_paper(self, category):
        """Generate a complete realistic paper entry"""
        title = self.generate_realistic_title(category)
        abstract = self.generate_realistic_abstract(category, title)

        # Generate realistic authors
        num_authors = np.random.choice([1, 2, 3, 4, 5], p=[0.3, 0.4, 0.2, 0.08, 0.02])
        authors = random.sample(self.author_names, min(num_authors, len(self.author_names)))

        # Realistic venue selection
        venue = random.choice(self.vocab[category]['venues'])
        if random.random() < 0.3:  # 30% chance of conference
            venue += f" {random.randint(2015, 2024)}"

        # Realistic publication metrics
        if category == 'Computer Science':
            pages = np.random.randint(8, 25)
            citations = max(0, int(np.random.lognormal(2.5, 1.2)))  # CS papers get cited fast
            downloads = max(50, int(np.random.lognormal(6, 1)))
        elif category == 'Physics':
            pages = np.random.randint(10, 30)
            citations = max(0, int(np.random.lognormal(3, 1.5)))  # Physics gets many citations
            downloads = max(30, int(np.random.lognormal(5.5, 1)))
        elif category == 'Mathematics':
            pages = np.random.randint(15, 40)
            citations = max(0, int(np.random.lognormal(2, 1)))
            downloads = max(20, int(np.random.lognormal(4.5, 0.8)))
        elif category == 'Biology':
            pages = np.random.randint(8, 20)
            citations = max(0, int(np.random.lognormal(2.8, 1.3)))
            downloads = max(40, int(np.random.lognormal(5, 0.9)))
        else:  # Engineering
            pages = np.random.randint(10, 25)
            citations = max(0, int(np.random.lognormal(2.3, 1.1)))
            downloads = max(35, int(np.random.lognormal(5, 1)))

        references = np.random.randint(15, 60)

        return {
            'title': title,
            'authors': ', '.join(authors),
            'abstract': abstract,
            'category': category,
            'venue': venue,
            'pages': pages,
            'citations': citations,
            'downloads': downloads,
            'references': references,
            'is_preprint': np.random.choice([0, 1], p=[0.8, 0.2])  # 20% preprints
        }

    def generate_dataset(self, num_papers=10000):
        """Generate balanced realistic dataset"""
        print(f"Generating {num_papers} realistic academic papers...")

        categories = ['Computer Science', 'Physics', 'Mathematics', 'Biology', 'Engineering']
        papers_per_category = num_papers // len(categories)

        all_papers = []

        for category in categories:
            print(f"Generating {papers_per_category} {category} papers...")
            for i in range(papers_per_category):
                if (i + 1) % 1000 == 0:
                    print(f"  {i + 1}/{papers_per_category} {category} papers...")

                paper = self.generate_paper(category)
                all_papers.append(paper)

        df = pd.DataFrame(all_papers)

        # Shuffle the dataset
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"Generated dataset with {len(df)} papers")
        print(f"Category distribution:")
        print(df['category'].value_counts())

        return df

if __name__ == "__main__":
    generator = RealisticPaperGenerator()

    # Generate medium-sized dataset first for testing
    df = generator.generate_dataset(num_papers=10000)

    # Save to CSV
    output_path = 'data/realistic_arxiv_dataset.csv'
    df.to_csv(output_path, index=False)
    print(f"Realistic dataset saved to {output_path}")

    # Show sample papers
    print("\nSample papers:")
    for i in range(3):
        print(f"\n--- Paper {i+1} ---")
        print(f"Category: {df.iloc[i]['category']}")
        print(f"Title: {df.iloc[i]['title']}")
        print(f"Authors: {df.iloc[i]['authors']}")
        print(f"Abstract: {df.iloc[i]['abstract'][:200]}...")
        print(f"Venue: {df.iloc[i]['venue']}")