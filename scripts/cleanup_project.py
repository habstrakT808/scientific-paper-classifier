#!/usr/bin/env python3
"""
Project Cleanup Script

This script helps clean up the project by:
1. Moving remaining files to appropriate directories
2. Removing temporary files
3. Organizing configuration files
"""

import os
import shutil
from pathlib import Path

def cleanup_project():
    """Clean up project structure"""

    # Define file mappings (source -> destination)
    file_mappings = [
        # Move remaining model files
        ("ultimate_solution.py", "src/models/ultimate_model.py"),
        ("improved_models.py", "src/models/improved_models.py"),
        ("realistic_models.py", "src/models/realistic_models.py"),
        ("large_dataset_generator.py", "src/data/large_generator.py"),

        # Move remaining utility files
        ("check_status.py", "src/utils/check_status.py"),
        ("check_status_simple.py", "src/utils/check_status_simple.py"),
        ("check_training_progress.py", "src/utils/monitor_progress.py"),

        # Move test files
        ("final_validation_test.py", "tests/final_validation_test.py"),
        ("final_smart_test.py", "tests/final_smart_test.py"),
        ("fixed_external_test.py", "tests/fixed_external_test.py"),
        ("intelligent_test.py", "tests/intelligent_test.py"),
        ("simple_final_test.py", "tests/simple_final_test.py"),
        ("test_external_data.py", "tests/test_external_data.py"),
        ("test_text_only_results.py", "tests/test_text_only_results.py"),

        # Move remaining scripts
        ("advanced_model_improvement.py", "scripts/advanced_improvement.py"),
        ("monitor_training_simple.py", "scripts/monitor_simple.py"),
    ]

    # Create directories if they don't exist
    directories = [
        "src/models",
        "src/utils",
        "tests",
        "scripts",
        "deployment/docker"
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)

    # Move files
    moved_files = []
    failed_moves = []

    for source, destination in file_mappings:
        source_path = Path(source)
        dest_path = Path(destination)

        if source_path.exists():
            try:
                # Create destination directory if it doesn't exist
                dest_path.parent.mkdir(parents=True, exist_ok=True)

                # Move the file
                shutil.move(str(source_path), str(dest_path))
                moved_files.append((source, destination))
                print(f"[+] Moved: {source} -> {destination}")
            except Exception as e:
                failed_moves.append((source, str(e)))
                print(f"[-] Failed to move {source}: {e}")
        else:
            print(f"[!] File not found: {source}")

    # Clean up temporary files
    temp_files = [
        "nul",
        ".DS_Store",
        "Thumbs.db",
        "*.pyc",
        "__pycache__",
        "*.log"
    ]

    cleaned_files = []
    for pattern in temp_files:
        for file_path in Path(".").rglob(pattern):
            if file_path.is_file():
                try:
                    file_path.unlink()
                    cleaned_files.append(str(file_path))
                except Exception as e:
                    print(f"Could not delete {file_path}: {e}")
            elif file_path.is_dir() and file_path.name == "__pycache__":
                try:
                    shutil.rmtree(str(file_path))
                    cleaned_files.append(str(file_path))
                except Exception as e:
                    print(f"Could not delete directory {file_path}: {e}")

    # Print summary
    print("\n" + "="*50)
    print("CLEANUP SUMMARY")
    print("="*50)

    print(f"\n[+] Files moved: {len(moved_files)}")
    for src, dst in moved_files:
        print(f"  {src} -> {dst}")

    if failed_moves:
        print(f"\n[-] Failed moves: {len(failed_moves)}")
        for src, error in failed_moves:
            print(f"  {src}: {error}")

    if cleaned_files:
        print(f"\n[*] Files cleaned: {len(cleaned_files)}")
        for file_path in cleaned_files:
            print(f"  {file_path}")

    # Create Docker file
    docker_content = """FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY models/production/ ./models/production/
COPY config/ ./config/
COPY app.py .
COPY demo.py .

# Download NLTK data
RUN python -c \\
    "import nltk; \\
    nltk.download('punkt'); \\
    nltk.download('stopwords'); \\
    nltk.download('wordnet')"

# Expose port
EXPOSE 8501

# Run the app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
"""

    docker_path = Path("deployment/docker/Dockerfile")
    docker_path.parent.mkdir(parents=True, exist_ok=True)

    with open(docker_path, 'w') as f:
        f.write(docker_content)

    print(f"\n[+] Created Dockerfile: {docker_path}")

    # Create docker-compose
    docker_compose_content = """version: '3.8'

services:
  paper-classifier:
    build: ./deployment/docker
    ports:
      - "8501:8501"
    volumes:
      - ./models/production:/app/models/production
      - ./config:/app/config
      - ./data:/app/data
    environment:
      - PYTHONPATH=/app
    restart: unless-stopped
"""

    docker_compose_path = Path("deployment/docker/docker-compose.yml")
    with open(docker_compose_path, 'w') as f:
        f.write(docker_compose_content)

    print(f"[+] Created docker-compose.yml: {docker_compose_path}")

    print("\n" + "="*50)
    print("CLEANUP COMPLETED!")
    print("="*50)
    print("\nNext steps:")
    print("1. Review the moved files")
    print("2. Update import statements in Python files")
    print("3. Test the application")
    print("4. Update documentation if needed")

if __name__ == "__main__":
    cleanup_project()