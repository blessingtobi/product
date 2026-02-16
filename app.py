import streamlit as st
import joblib
import torch
import numpy as np
from transformers import DistilBertTokenizer, DistilBertModel
from pathlib import Path

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="E-commerce Product Matching",
    layout="centered"
)

st.title("🛒 E-commerce Product Matching System")
st.write(
    "This system determines whether **two product titles refer to the same product** "
    "using TF-IDF and Transformer-based embeddings."
)

# ===============================
# LOAD MODELS
# ===============================
@st.cache_resource
def load_models():
    base_path = Path(__file__).parent

    tfidf = joblib.load(base_path / "tfidf_vectorizer.pkl")
    logreg_tfidf = joblib.load(base_path / "logreg_tfidf.pkl")
    logreg_bert = joblib.load(base_path / "logreg_bert.pkl")

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    bert_model = DistilBertModel.from_pretrained("distilbert-base-uncased")
    bert_model.eval()

    return tfidf, logreg_tfidf, logreg_bert, tokenizer, bert_model

tfidf, logreg_tfidf, logreg_bert, tokenizer, bert_model = load_models()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bert_model.to(device)

# ===============================
# INPUTS
# ===============================
title1 = st.text_input("Product Title 1")
title2 = st.text_input("Product Title 2")

model_choice = st.radio(
    "Choose model:",
    ["TF-IDF (Fast & Lightweight)", "BERT (Context-Aware, Accurate)"]
)

# ===============================
# PREDICTION
# ===============================
if st.button("Compare Products"):
    if not title1 or not title2:
        st.warning("Please enter both product titles.")
    else:
        combined_text = [title1 + " " + title2]

        if "TF-IDF" in model_choice:
            X = tfidf.transform(combined_text)
            prob = logreg_tfidf.predict_proba(X)[0][1]
        else:
            with torch.no_grad():
                enc = tokenizer(
                    combined_text,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt"
                ).to(device)

                outputs = bert_model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1)
                embedding = (outputs.last_hidden_state * mask).sum(1) / mask.sum(1)
                prob = logreg_bert.predict_proba(embedding.cpu().numpy())[0][1]

        st.subheader("Result")
        if prob >= 0.5:
            st.success(f"✅ MATCH (Confidence: {prob:.2%})")
        else:
            st.error(f"❌ NOT A MATCH (Confidence: {1 - prob:.2%})")

        st.progress(float(prob))
