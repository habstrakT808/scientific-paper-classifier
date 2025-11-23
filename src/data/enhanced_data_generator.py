#!/usr/bin/env python3
"""
Enhanced Data Generator untuk Scientific Paper Classification
Dataset jauh lebih besar dengan realistic patterns dan high quality
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import string

class EnhancedArxivDataGenerator:
    def __init__(self):
        self.categories = {
            'Computer Science': {
                'subcategories': [
                    'Machine Learning', 'Computer Vision', 'Natural Language Processing',
                    'Algorithms', 'Distributed Systems', 'Cybersecurity',
                    'Software Engineering', 'Computer Graphics', 'Theory of Computation'
                ],
                'keywords': [
                    'algorithm', 'neural network', 'deep learning', 'machine learning',
                    'artificial intelligence', 'computer vision', 'natural language',
                    'algorithmic complexity', 'computational theory', 'software engineering',
                    'distributed computing', 'cybersecurity', 'data structures',
                    'programming languages', 'operating systems', 'database systems',
                    'computer graphics', 'human-computer interaction', 'robotics'
                ],
                'venues': ['IEEE', 'ACM', 'NeurIPS', 'ICML', 'CVPR', 'ACL', 'OSDI', 'SOSP'],
                'authors': ['Smith J.', 'Johnson A.', 'Williams B.', 'Brown K.', 'Davis M.',
                           'Miller S.', 'Wilson R.', 'Moore L.', 'Taylor C.', 'Anderson P.']
            },
            'Mathematics': {
                'subcategories': [
                    'Algebra', 'Analysis', 'Geometry', 'Topology', 'Number Theory',
                    'Differential Equations', 'Probability Theory', 'Combinatorics',
                    'Mathematical Physics', 'Statistics'
                ],
                'keywords': [
                    'theorem', 'proof', 'equation', 'mathematical analysis',
                    'algebraic structure', 'geometric topology', 'number theory',
                    'probability distribution', 'statistical inference', 'differential equation',
                    'linear algebra', 'abstract algebra', 'real analysis',
                    'complex analysis', 'functional analysis', 'topological space',
                    'combinatorial optimization', 'graph theory', 'measure theory'
                ],
                'venues': ['Annals of Mathematics', 'Invent. Math.', 'JAMS', 'Acta Math.',
                          'Duke Math J.', 'Adv. Math.', 'Trans. AMS', 'Proc. Symp. Pure Math.'],
                'authors': ['Zhang H.', 'Chen L.', 'Liu W.', 'Wang X.', 'Li Y.',
                           'Yang J.', 'Huang S.', 'Lin Z.', 'Cai M.', 'Xu Q.']
            },
            'Physics': {
                'subcategories': [
                    'Quantum Mechanics', 'Statistical Physics', 'Particle Physics',
                    'Condensed Matter', 'Astrophysics', 'Optics', 'Acoustics',
                    'Plasma Physics', 'Biophysics', 'Theoretical Physics'
                ],
                'keywords': [
                    'quantum mechanics', 'statistical physics', 'particle physics',
                    'condensed matter', 'astrophysics', 'optical physics',
                    'plasma physics', 'biophysics', 'theoretical physics',
                    'quantum field theory', 'statistical mechanics', 'thermodynamics',
                    'electromagnetism', 'wave mechanics', 'nuclear physics',
                    'cosmology', 'general relativity', 'special relativity',
                    'quantum computing', 'string theory', 'high energy physics'
                ],
                'venues': ['Phys. Rev. Lett.', 'Phys. Rev.', 'Nature Physics', 'Science',
                          'JHEP', 'Nucl. Phys.', 'Astrophys. J.', 'Rev. Mod. Phys.'],
                'authors': ['Anderson J.', 'Thompson K.', 'Garcia M.', 'Martinez R.',
                           'Robinson D.', 'Clark E.', 'Rodriguez A.', 'Lewis H.',
                           'Lee S.', 'Walker B.']
            },
            'Biology': {
                'subcategories': [
                    'Molecular Biology', 'Genetics', 'Cell Biology', 'Neuroscience',
                    'Evolutionary Biology', 'Ecology', 'Biochemistry', 'Biophysics',
                    'Computational Biology', 'Systems Biology'
                ],
                'keywords': [
                    'molecular biology', 'genetic engineering', 'cell biology',
                    'neuroscience', 'evolutionary biology', 'ecological systems',
                    'biochemical processes', 'protein structure', 'DNA replication',
                    'gene expression', 'cellular metabolism', 'neural networks',
                    'population dynamics', 'ecosystem modeling', 'genomic analysis',
                    'protein folding', 'enzyme kinetics', 'metabolic pathways',
                    'systems biology', 'synthetic biology', 'computational biology'
                ],
                'venues': ['Nature', 'Science', 'Cell', 'PNAS', 'Molecular Cell',
                          'Current Biology', 'Bioinformatics', 'PLoS Biology'],
                'authors': ['Miller D.', 'Wilson J.', 'Moore R.', 'Taylor K.',
                           'Anderson S.', 'Thomas P.', 'Jackson L.', 'White M.',
                           'Harris B.', 'Martin C.']
            },
            'Engineering': {
                'subcategories': [
                    'Mechanical Engineering', 'Electrical Engineering', 'Civil Engineering',
                    'Chemical Engineering', 'Materials Science', 'Biomedical Engineering',
                    'Aerospace Engineering', 'Environmental Engineering', 'Industrial Engineering',
                    'Computer Engineering'
                ],
                'keywords': [
                    'mechanical design', 'electrical circuits', 'civil infrastructure',
                    'chemical processes', 'material science', 'biomedical devices',
                    'aerospace engineering', 'environmental systems', 'industrial optimization',
                    'computer engineering', 'structural analysis', 'fluid dynamics',
                    'heat transfer', 'mass transport', 'control systems',
                    'signal processing', 'power systems', 'manufacturing processes',
                    'quality control', 'reliability engineering', 'safety analysis'
                ],
                'venues': ['IEEE Trans.', 'ASME', 'AIAA', 'AIChE J.', 'Chem. Eng. Sci.',
                          'Mater. Today', 'Biomaterials', 'Environ. Sci. Technol.'],
                'authors': ['Patel V.', 'Kumar A.', 'Singh R.', 'Sharma N.',
                           'Gupta P.', 'Reddy K.', 'Joshi S.', 'Desai M.',
                           'Nair G.', 'Iyer L.']
            }
        }

        # Template judul yang lebih realistic dan bervariasi
        self.title_templates = {
            'Computer Science': [
                "Deep Learning Approaches for {topic}",
                "Efficient {topic} Using Neural Networks",
                "A Novel Algorithm for {topic} Optimization",
                "Scalable {topic} in Distributed Systems",
                "Robust {topic} with Adversarial Training",
                "{topic}: A Comprehensive Survey",
                "Towards Better {topic} Through Transfer Learning",
                "Real-time {topic} for Practical Applications"
            ],
            'Mathematics': [
                "On the {topic} of Abstract Spaces",
                "A New Proof of the {topic} Theorem",
                "{topic} in Metric Spaces: Existence and Uniqueness",
                "Generalized {topic} for Complex Systems",
                "Asymptotic Behavior of {topic}",
                "{topic}: Theory and Applications",
                "Optimal {topic} in Function Spaces",
                "Stochastic {topic} and Convergence Properties"
            ],
            'Physics': [
                "Quantum {topic} in Low-Dimensional Systems",
                "Experimental Study of {topic} Phenomena",
                "Theoretical Investigation of {topic}",
                "Statistical Mechanics of {topic}",
                "High-Precision Measurements of {topic}",
                "{topic} in Condensed Matter Systems",
                "Novel {topic} Techniques for Particle Detection",
                "Computational Modeling of {topic} Dynamics"
            ],
            'Biology': [
                "Molecular Mechanisms of {topic}",
                "Role of {topic} in Cellular Processes",
                "Computational Analysis of {topic}",
                "Experimental Study of {topic} in Model Organisms",
                "{topic}: Implications for Human Health",
                "Systems Biology Approach to {topic}",
                "Evolutionary Perspectives on {topic}",
                "Therapeutic Targeting of {topic} Pathways"
            ],
            'Engineering': [
                "Advanced Design of {topic} Systems",
                "Optimization of {topic} Performance",
                "Novel Materials for {topic} Applications",
                "Computational Modeling of {topic}",
                "Experimental Validation of {topic} Techniques",
                "Sustainable Approaches to {topic}",
                "Reliability Analysis of {topic} Systems",
                "Industrial Implementation of {topic}"
            ]
        }

        # Template abstrak yang lebih realistic
        self.abstract_templates = {
            'Computer Science': [
                "This paper presents a novel approach to {topic} using deep neural networks. "
                "We demonstrate that our method achieves state-of-the-art performance on "
                "benchmark datasets, with significant improvements over existing techniques. "
                "Our architecture combines convolutional and recurrent layers to capture both "
                "spatial and temporal patterns in the data. Experimental results show {metric}% "
                "improvement in {performance_metric} compared to baseline methods. The proposed "
                "solution is computationally efficient and scalable to large datasets.",

                "We address the challenge of {topic} through the development of a new "
                "algorithmic framework that leverages recent advances in machine learning. "
                "Our approach systematically combines multiple techniques including {technique1}, "
                "{technique2}, and optimization strategies. Comprehensive evaluation on "
                "standard benchmarks demonstrates superior performance in terms of "
                "accuracy, efficiency, and robustness. The method shows particular promise "
                "for real-world applications where computational resources are limited."
            ],
            'Mathematics': [
                "In this paper, we investigate the {topic} problem from a theoretical "
                "standpoint. We establish new results concerning existence, uniqueness, and "
                "regularity properties under minimal assumptions. Our main theorem extends "
                "previous work by relaxing {condition} and providing sharp bounds on the "
                "solution behavior. The proof techniques combine classical {method1} with "
                "modern {method2} approaches. Several applications demonstrate the broad "
                "applicability of our results to problems in {application_area}.",

                "We study the asymptotic behavior of {topic} in high-dimensional spaces. "
                "Through a careful analysis of the underlying mathematical structure, we "
                "prove convergence results that generalize earlier work in this area. "
                "Our methodology introduces novel {technique} that enables precise "
                "characterization of the limiting behavior. The theoretical framework "
                "developed here provides foundation for future research in related domains."
            ],
            'Physics': [
                "This work presents experimental and theoretical investigations of {topic} "
                "in {system}. Using advanced measurement techniques, we observe "
                "unexpected phenomena that challenge current theoretical understanding. "
                "Our data reveals {observation} with unprecedented precision, leading to "
                "new insights into the fundamental mechanisms. We develop a theoretical "
                "model that successfully explains these findings and predicts "
                "additional testable consequences. The results have important implications "
                "for both fundamental physics and practical applications.",

                "We report on the discovery of {phenomenon} in {material_system}. "
                "Through systematic experimental studies and computational modeling, we "
                "demonstrate that this behavior arises from underlying {mechanism}. "
                "The findings open new avenues for controlling material properties through "
                "external parameters. Our results establish a new paradigm for "
                "understanding and utilizing {topic} in technological applications."
            ],
            'Biology': [
                "This study investigates the molecular basis of {topic} in {organism}. "
                "Through a combination of experimental techniques including {technique1} "
                "and {technique2}, we identify key molecular players and their interactions. "
                "Our results reveal that {finding} plays a crucial role in regulating "
                "the biological process. These findings advance our understanding of "
                "fundamental biology and suggest potential therapeutic applications for "
                "diseases associated with dysregulated {topic}.",

                "We examine the role of {topic} in {biological_process}. Using "
                "state-of-the-art experimental approaches and computational analysis, we "
                "map the molecular pathways involved. Our data demonstrates that {key_factor} "
                "is essential for proper function, and its dysregulation leads to "
                "pathological consequences. The study provides insights that could inform "
                "the development of new therapeutic strategies for {disease_type}."
            ],
            'Engineering': [
                "This paper presents a new design methodology for {topic} systems. "
                "Our approach integrates advanced computational modeling with experimental "
                "validation to achieve optimal performance. The proposed system demonstrates "
                "significant improvements in {performance_metric} and {efficiency_metric} "
                "compared to existing designs. We conduct comprehensive testing under "
                "various operating conditions to validate the robustness and reliability "
                "of our approach. The results show practical viability for industrial "
                "implementation.",

                "We develop an innovative solution for addressing {engineering_challenge}. "
                "Our methodology combines {technology1} with {technology2} to achieve "
                "superior performance characteristics. Through systematic optimization "
                and rigorous testing, we demonstrate that the proposed system exceeds "
                "current standards in efficiency, reliability, and cost-effectiveness. "
                "The technology shows promise for widespread adoption in {industry_sector}."
            ]
        }

    def generate_paper_title(self, category, subcategory):
        """Generate realistic paper title"""
        category_info = self.categories[category]
        keywords = category_info['keywords']
        templates = self.title_templates[category]

        # Choose topic from keywords or subcategory
        topic_candidates = [subcategory] + [kw for kw in keywords if random.random() < 0.3]
        topic = random.choice(topic_candidates)

        # Choose template
        template = random.choice(templates)

        # Generate title
        title = template.format(topic=topic.replace('_', ' ').title())

        # Add technical variations
        if random.random() < 0.3:
            prefixes = ["Advanced ", "Efficient ", "Robust ", "Scalable ", "Novel "]
            title = random.choice(prefixes) + title

        if random.random() < 0.2:
            suffixes = [": A Comprehensive Study", " in Practice",
                       ": Methods and Applications", ": Theory and Experiments"]
            title += random.choice(suffixes)

        return title

    def generate_paper_abstract(self, category, subcategory):
        """Generate realistic abstract"""
        category_info = self.categories[category]
        keywords = category_info['keywords']
        templates = self.abstract_templates[category]

        # Choose template and customize
        base_template = random.choice(templates)

        # Replace placeholders with realistic values
        replacements = {
            'topic': random.choice(keywords + [subcategory]),
            'metric': str(random.randint(10, 50)),
            'performance_metric': random.choice(['accuracy', 'efficiency', 'speed', 'precision']),
            'technique1': random.choice(keywords[:len(keywords)//2]),
            'technique2': random.choice(keywords[len(keywords)//2:]),
            'condition': random.choice(['regularity conditions', 'continuity assumptions',
                                      'boundedness constraints']),
            'method1': random.choice(['functional analysis', 'algebraic topology', 'harmonic analysis']),
            'method2': random.choice(['operator theory', 'measure theory', 'distribution theory']),
            'application_area': random.choice(['optimization', 'control theory', 'signal processing']),
            'system': random.choice(['quantum systems', 'condensed matter', 'biological systems']),
            'observation': random.choice(['phase transitions', 'coherence phenomena', 'quantum effects']),
            'phenomenon': random.choice(['emergent behavior', 'collective effects', 'self-organization']),
            'material_system': random.choice(['novel materials', 'quantum materials', 'smart materials']),
            'mechanism': random.choice(['molecular interactions', 'quantum interference', 'nonlinear dynamics']),
            'organism': random.choice(['mice', 'yeast', 'bacteria', 'human cells', 'model organisms']),
            'technique1': random.choice(['CRISPR', 'RNA sequencing', 'proteomics', 'microscopy']),
            'technique2': random.choice(['mass spectrometry', 'X-ray crystallography', 'cryo-EM']),
            'finding': random.choice(['specific proteins', 'regulatory networks', 'signaling pathways']),
            'biological_process': random.choice(['cell division', 'gene expression', 'metabolism', 'signal transduction']),
            'key_factor': random.choice(['transcription factors', 'enzymes', 'receptors', 'membranes']),
            'disease_type': random.choice(['cancer', 'neurodegenerative diseases', 'autoimmune disorders']),
            'engineering_challenge': random.choice(['energy efficiency', 'manufacturing precision', 'system reliability']),
            'technology1': random.choice(['nanotechnology', 'advanced materials', 'smart sensors']),
            'technology2': random.choice(['machine learning', 'optimization algorithms', 'control systems']),
            'industry_sector': random.choice(['automotive', 'aerospace', 'energy', 'manufacturing'])
        }

        # Replace placeholders
        abstract = base_template
        for placeholder, value in replacements.items():
            if placeholder in abstract:
                abstract = abstract.replace('{' + placeholder + '}', value)

        # Add category-specific keywords
        additional_keywords = random.sample(keywords, min(3, len(keywords)))
        abstract += f" Key concepts include: {', '.join(additional_keywords)}."

        return abstract

    def generate_authors(self, category):
        """Generate realistic author list"""
        category_info = self.categories[category]
        authors_pool = category_info['authors']

        num_authors = random.choices([1, 2, 3, 4], weights=[0.2, 0.4, 0.3, 0.1])[0]
        authors = random.sample(authors_pool, min(num_authors, len(authors_pool)))

        # Add more variety to author names
        if len(authors) < num_authors:
            additional_authors = [
                f"{random.choice(['Zhang', 'Wang', 'Li', 'Liu', 'Chen'])} {random.choice(['A.', 'B.', 'C.', 'D.'])}"
                for _ in range(num_authors - len(authors))
            ]
            authors.extend(additional_authors)

        return authors[:num_authors]

    def generate_dataset(self, num_papers=50000):
        """Generate large, realistic dataset"""
        print(f"Generating {num_papers:,} papers...")

        papers = []
        categories_list = list(self.categories.keys())

        # Balanced distribution
        papers_per_category = num_papers // len(categories_list)

        for category in categories_list:
            print(f"Generating papers for {category}...")
            category_info = self.categories[category]
            subcategories = category_info['subcategories']

            for i in range(papers_per_category):
                # Generate subcategory with weighted distribution
                subcategory = random.choice(subcategories)

                # Generate paper
                paper = {
                    'id': f"arxiv.{random.randint(1000000, 9999999)}",
                    'title': self.generate_paper_title(category, subcategory),
                    'abstract': self.generate_paper_abstract(category, subcategory),
                    'authors': ', '.join(self.generate_authors(category)),
                    'category': category,
                    'subcategory': subcategory,
                    'venue': random.choice(category_info['venues']),
                    'submit_date': (datetime.now() - timedelta(days=random.randint(0, 365*5))).strftime('%Y-%m-%d'),
                    'pages': random.randint(8, 25),
                    'citations': max(0, int(np.random.lognormal(3, 1.5))),  # More realistic citation distribution
                    'downloads': max(100, int(np.random.lognormal(6, 1.0))),  # Realistic download counts
                    'word_count': random.randint(3000, 8000),
                    'references': random.randint(20, 80)
                }

                papers.append(paper)

                # Progress indicator
                if (i + 1) % 1000 == 0:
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
    """Generate enhanced dataset"""
    generator = EnhancedArxivDataGenerator()

    # Generate large dataset
    df = generator.generate_dataset(num_papers=50000)  # 50x larger than before!

    # Save dataset
    import os
    os.makedirs('data/raw', exist_ok=True)

    # Save to CSV
    csv_path = 'data/raw/enhanced_arxiv_dataset.csv'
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

if __name__ == "__main__":
    main()