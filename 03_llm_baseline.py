import os
import pandas as pd
import textwrap
from typing import List

# If you're using OpenAI:
# pip install openai
from openai import OpenAI

# Initialise client (expects OPENAI_API_KEY in your environment)
client = OpenAI()


def build_prompt(phenotypes: str, disease_names: List[str]) -> str:
    disease_list = "\n".join(f"- {name}" for name in disease_names)
    prompt = f"""
    You are assisting in rare disease diagnosis.

    A patient is described by the following phenotypes:
    {phenotypes}

    You are given this list of possible diseases:

    {disease_list}

    Task:
    - Choose the SINGLE most likely disease from the list.
    - Return ONLY the disease name EXACTLY as written in the list above.
    - Do not explain your reasoning.

    Answer:
    """
    return textwrap.dedent(prompt).strip()


def llm_predict_disease(phenotypes: str, disease_names: List[str]) -> str:
    prompt = build_prompt(phenotypes, disease_names)

    response = client.chat.completions.create(
        model="gpt-4o-mini",  # or another chat model you have access to
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )

    raw = response.choices[0].message.content.strip()
    # Simple normalization: sometimes the model might add extra text
    # We'll pick the disease name that best matches one of the options.
    for name in disease_names:
        if name.lower() in raw.lower():
            return name

    # Fallback: return raw, even if it doesn't exactly match
    return raw


def main():
    diseases = pd.read_csv("diseases.csv")
    cases = pd.read_csv("cases.csv")

    disease_names = diseases["disease_name"].tolist()

    preds = []
    for _, row in cases.iterrows():
        phenotypes = row["phenotypes"]
        pred = llm_predict_disease(phenotypes, disease_names)
        preds.append(pred)
        print(f"Case {row['case_id']}:")
        print(f"  Phenotypes        : {phenotypes}")
        print(f"  True disease      : {row['true_disease_name']}")
        print(f"  LLM predicted     : {pred}")
        print()

    cases["pred_llm"] = preds
    accuracy = (cases["pred_llm"] == cases["true_disease_name"]).mean()
    print(f"LLM top-1 accuracy: {accuracy:.2f}")


if __name__ == "__main__":
    main()

