import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 1. Load diseases and cases
diseases = pd.read_csv("diseases.csv")
cases = pd.read_csv("cases.csv")

# 2. Prepare text: we'll use the disease descriptions as documents
disease_texts = diseases["description"].astype(str).tolist()

# 3. Fit TF-IDF vectorizer on disease descriptions
vectorizer = TfidfVectorizer(lowercase=True)
X_diseases = vectorizer.fit_transform(disease_texts)

def predict_disease_name_tfidf(phenotype_text: str) -> str:
    """
    Given a phenotype description string, return the top-ranked disease_name
    using TF-IDF + cosine similarity.
    """
    # Transform phenotype text into TF-IDF space
    X_query = vectorizer.transform([str(phenotype_text)])

    # Compute cosine similarity between query and all diseases
    sims = cosine_similarity(X_query, X_diseases)[0]

    # Get index of best match
    best_idx = int(sims.argmax())
    return diseases.iloc[best_idx]["disease_name"]

# 4. Run predictions for all cases
cases["pred_tfidf"] = cases["phenotypes"].apply(predict_disease_name_tfidf)

# 5. Evaluate accuracy
accuracy = (cases["pred_tfidf"] == cases["true_disease_name"]).mean()

print("Cases with TF-IDF predictions:\n")
print(cases[["case_id", "phenotypes", "true_disease_name", "pred_tfidf"]])
print("\nTF-IDF top-1 accuracy: {:.2f}".format(accuracy))

