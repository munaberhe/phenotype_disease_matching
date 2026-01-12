# Phenotype–Disease Matching Benchmark

## Overview

This mini-project explores simple text-based matching between **patient phenotypes** and **disease descriptions**, as a toy analogue of rare disease genomic diagnosis.

The goals are to:

- Represent diseases as short, free-text descriptions.
- Represent cases as free-text phenotype summaries.
- Use classical text-retrieval methods to match each case to the most likely disease.
- Provide clean, extensible baselines that can later be compared to more advanced methods such as machine learning classifiers or large language models (LLMs).

This project is designed as a small, self-contained example to support an MSc thesis topic on **LLMs for genomic diagnosis and phenotypic matching**, and to serve as a portfolio piece.

---

## Dataset

The project uses two small, manually curated CSV files.

### `diseases.csv`

Toy “knowledge base” of diseases with the following columns:

- `disease_id` – short ID (e.g. `D1`, `D2`, …)
- `disease_name` – human-readable name (e.g. *Cornelia de Lange syndrome*)
- `description` – short free-text description focusing on key clinical features

Example diseases:

- **Cornelia de Lange syndrome** – developmental disorder with distinctive facial features, limb abnormalities, growth delay, and intellectual disability.  
- **Ataxia-telangiectasia** – neurodegenerative disease with progressive cerebellar ataxia, oculomotor apraxia, immunodeficiency, and telangiectasias.  
- **Duchenne muscular dystrophy** – X-linked muscle disease with progressive muscle weakness, delayed motor milestones, and very high creatine kinase.  
- **Marfan syndrome** – connective tissue disorder with tall stature, long limbs, lens dislocation, and aortic root dilation.  
- **Rett syndrome** – neurodevelopmental disorder in girls with regression, stereotypic hand movements, and loss of purposeful hand use.

### `cases.csv`

Toy patient cases with the following columns:

- `case_id` – numeric identifier.  
- `phenotypes` – free-text list of phenotype terms (comma separated).  
- `true_disease_name` – the correct diagnosis (matching `disease_name` in `diseases.csv`).  

These files are **toy examples** for method development and demonstration only; they are not derived from real patient data and have no clinical utility.

---

## Methods

Two simple text-based baselines are implemented:

1. **BM25 text retrieval** using `rank-bm25`.  
2. **TF-IDF + cosine similarity** using `scikit-learn`.

Both methods treat:

- each disease as a short free-text document (its description), and  
- each case as a free-text query (its phenotype description).

The task is **top-1 matching**: choose the single most likely disease for each case.

### 1. BM25 baseline (`01_bm25_baseline.py`)

**High-level approach**

1. Preprocess disease descriptions:
   - Convert each description to lowercase.  
   - Tokenise by splitting on whitespace (simple word-level tokens).  
   - Build a corpus where each document corresponds to one disease description.

2. Build a BM25 index:
   - Use `BM25Okapi` from `rank-bm25` on the tokenised disease descriptions.

3. Score diseases for each case:
   - Convert the case’s phenotype description to lowercase and split into tokens.  
   - Compute BM25 scores between the phenotype tokens and each disease document.  
   - Select the disease with the highest BM25 score as the predicted disease.

4. Evaluate performance:
   - Compare `pred_bm25` to `true_disease_name` for each case.  
   - Compute **top-1 accuracy** across all cases.

**Implementation summary**

- Script: `01_bm25_baseline.py`  
- Loads `diseases.csv` and `cases.csv` with `pandas`.  
- Builds a BM25 index on `description`.  
- Adds a `pred_bm25` column to the cases DataFrame.  
- Prints per-case predictions and overall top-1 accuracy.

---

### 2. TF-IDF + cosine similarity baseline (`02_tfidf_baseline.py`)

**High-level approach**

1. Vectorise disease descriptions:
   - Use `TfidfVectorizer` from `scikit-learn` on the disease descriptions.  
   - Each disease becomes a TF-IDF vector in a shared feature space.

2. Vectorise case phenotype text:
   - Transform each case’s phenotype description into a TF-IDF vector using the same vectoriser.

3. Score diseases for each case:
   - Compute **cosine similarity** between the case vector and all disease vectors.  
   - Select the disease with the highest cosine similarity score as the predicted disease.

4. Evaluate performance:
   - Compare `pred_tfidf` to `true_disease_name`.  
   - Compute **top-1 accuracy** across all cases.

**Implementation summary**

- Script: `02_tfidf_baseline.py`  
- Loads `diseases.csv` and `cases.csv`.  
- Fits a `TfidfVectorizer` on disease descriptions.  
- Computes cosine similarities between case vectors and disease vectors.  
- Adds a `pred_tfidf` column to the cases DataFrame.  
- Prints per-case predictions and overall top-1 accuracy.

---

## Project Structure

A minimal project layout looks like:

    phenotype_disease_matching/
      ├─ diseases.csv            # toy disease knowledge base
      ├─ cases.csv               # toy patient cases with phenotypes and true labels
      ├─ 01_bm25_baseline.py     # BM25 baseline implementation
      ├─ 02_tfidf_baseline.py    # TF-IDF + cosine similarity baseline
      └─ README.md               # this file

---

## Setup

1. **Clone the repository and move into it**

   - `git clone <this-repo-url>`  
   - `cd phenotype_disease_matching`

2. **Create and activate a Python virtual environment**

   Example using `venv` on macOS / Linux:

   - `python -m venv .venv`  
   - `source .venv/bin/activate`

   On Windows PowerShell:

   - `python -m venv .venv`  
   - `.venv\Scripts\Activate.ps1`

3. **Install dependencies**

   - `pip install pandas scikit-learn rank-bm25`

---

## How to Run

With the virtual environment activated and all files in place:

1. **Run the BM25 baseline**

   - `python 01_bm25_baseline.py`

   This script will:

   - Load the toy dataset.  
   - Predict a disease for each case using BM25.  
   - Print a table with:
     - `case_id`  
     - `phenotypes`  
     - `true_disease_name`  
     - `pred_bm25`  
   - Print the overall BM25 top-1 accuracy, e.g.:

       `BM25 accuracy: 1.00`

2. **Run the TF-IDF baseline**

   - `python 02_tfidf_baseline.py`

   This script will:

   - Load the same toy dataset.  
   - Predict a disease for each case using TF-IDF + cosine similarity.  
   - Print a table with:
     - `case_id`  
     - `phenotypes`  
     - `true_disease_name`  
     - `pred_tfidf`  
   - Print the overall TF-IDF top-1 accuracy, e.g.:

       `TF-IDF top-1 accuracy: 1.00`

On the small curated dataset, both methods typically achieve very high (often perfect) accuracy due to strong lexical overlap between phenotype descriptions and disease descriptions.

---

## Results

On the current toy dataset of five manually constructed cases:

- **BM25 baseline (01_bm25_baseline.py)**  
  - Top-1 accuracy: typically **1.00** (5/5 cases correctly matched).

- **TF-IDF baseline (02_tfidf_baseline.py)**  
  - Top-1 accuracy: typically **1.00** (5/5 cases correctly matched).

These results confirm that:

- When phenotypes and disease descriptions are written in a clean, consistent way with clear wording overlap, even simple text-matching methods can successfully recover the correct diagnosis from a small candidate set.

However, they do **not** reflect real-world difficulty, where:

- Phenotypes can be incomplete, noisy, or phrased very differently.  
- Many diseases share overlapping features.  
- The candidate disease set is large.

---

## Discussion

This project demonstrates that:

- Simple, classical text-retrieval methods such as **BM25** and **TF-IDF + cosine similarity** can already perform well on straightforward phenotype–disease matching tasks when:
  - the descriptions are short and focused,
  - there is strong lexical overlap between case phenotypes and disease descriptions, and
  - the number of candidate diseases is small.

In this setting:

- BM25 and TF-IDF both achieve perfect or near-perfect top-1 accuracy on the toy examples.
- These baselines are easy to implement, fast to run, and interpretable (you can inspect which words drive the similarity).

However, they have important limitations:

- They are purely **lexical**:
  - they do not handle synonyms (e.g. “short stature” vs “dwarfism”),
  - they do not understand hierarchical or ontological relationships between phenotypes,
  - they are sensitive to wording differences, spelling variations, and noise.
- The current dataset is extremely small and curated, so it **underestimates** the difficulty of real rare disease diagnosis.

### Relevance to an MSc thesis

Despite the simplicity, this project is valuable for your MSc work because it shows that you can:

- Formulate a clinically-inspired task (map phenotypes to diseases).  
- Build a toy dataset in a structured way (`diseases.csv`, `cases.csv`).  
- Implement multiple baseline methods (BM25 and TF-IDF).  
- Evaluate them and interpret the results.

These baselines provide a solid reference point for more advanced work on:

- Ontology-aware methods (e.g. using HPO).  
- Supervised models trained on larger phenotype–disease datasets.  
- **LLMs** that:
  - ingest free-text phenotypes and disease descriptions,
  - reason about semantic similarity and context,
  - and produce more robust predictions even when wording differs.

### Future extensions

Potential next steps include:

- Adding more challenging and realistic cases:
  - ambiguous phenotypes,
  - partial or noisy descriptions,
  - distractor diseases with overlapping symptoms.  
- Integrating **TF-IDF + BM25 + LLM** into a single evaluation script that compares multiple methods side by side.  
- Adding an **LLM-based baseline** that:
  - receives the phenotype text and candidate disease names/descriptions,
  - is prompted to select the most likely diagnosis,
  - and is evaluated using the same `cases.csv`.  
- Incorporating structured phenotype ontologies (e.g. HPO):
  - mapping phenotype text to ontology IDs,
  - using ontology-based similarity alongside text-based scores.

Together, these steps would turn this toy example into a richer **benchmark framework** for studying how different models — from BM25 and TF-IDF to LLMs — support phenotype-driven rare disease diagnosis.

