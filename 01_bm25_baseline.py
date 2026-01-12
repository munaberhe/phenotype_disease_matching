import pandas as pd
from rank_bm25 import BM25Okapi

# 1. Load diseases and cases
diseases = pd.read_csv("diseases.csv")
cases = pd.read_csv("cases.csv")

# 2. Prepare corpus for BM25: tokenised disease descriptions
corpus_texts = diseases["description"].astype(str).str.lower().tolist()
corpus_tokens = [text.split() for text in corpus_texts]

bm25 = BM25Okapi(corpus_tokens)

def predict_disease_name(phenotype_text: str) -> str:
    """
    Given a phenotype description string, return the top-ranked disease_name.
    """
    query_tokens = str(phenotype_text).lower().split()
    scores = bm25.get_scores(query_tokens)
    best_idx = int(scores.argmax())
    return diseases.iloc[best_idx]["disease_name"]

# 3. Run predictions for all cases
cases["pred_bm25"] = cases["phenotypes"].apply(predict_disease_name)

# 4. Evaluate accuracy
accuracy = (cases["pred_bm25"] == cases["true_disease_name"]).mean()

print("Cases with BM25 predictions:\n")
print(cases[["case_id", "phenotypes", "true_disease_name", "pred_bm25"]])
print("\nBM25 accuracy: {:.2f}".format(accuracy))

