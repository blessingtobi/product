import pandas as pd
import numpy as np
import joblib
import torch
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from transformers import DistilBertTokenizer, DistilBertModel

# ===============================
# PATHS
# ===============================
DATA_PATH = Path(r"C:\Users\USER\Desktop\codenew\product_matching_pairs.csv")
MODEL_DIR = Path(r"C:\Users\USER\Desktop\product")
MODEL_DIR.mkdir(exist_ok=True)

# ===============================
# LOAD DATA
# ===============================
print("Loading dataset...")
pairs_df = pd.read_csv(DATA_PATH)

train_df, val_df = train_test_split(
    pairs_df,
    test_size=0.2,
    stratify=pairs_df["label"],
    random_state=42
)

train_texts = (train_df["title1"] + " " + train_df["title2"]).tolist()
val_texts = (val_df["title1"] + " " + val_df["title2"]).tolist()

y_train = train_df["label"].values
y_val = val_df["label"].values

# ===============================
# TF-IDF + LOGISTIC REGRESSION
# ===============================
print("\nTraining TF-IDF model...")

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_tfidf = tfidf.fit_transform(train_texts)
X_val_tfidf = tfidf.transform(val_texts)

logreg_tfidf = LogisticRegression(max_iter=1000, n_jobs=-1)
logreg_tfidf.fit(X_train_tfidf, y_train)

preds = logreg_tfidf.predict(X_val_tfidf)
probs = logreg_tfidf.predict_proba(X_val_tfidf)[:, 1]

print("TF-IDF Accuracy:", accuracy_score(y_val, preds))
print("TF-IDF F1:", f1_score(y_val, preds))
print("TF-IDF AUC:", roc_auc_score(y_val, probs))

# ===============================
# BERT EMBEDDINGS + LOGISTIC REGRESSION
# ===============================
print("\nComputing BERT embeddings...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
bert_model = DistilBertModel.from_pretrained("distilbert-base-uncased").to(device)
bert_model.eval()

def get_bert_embeddings(texts, batch_size=32):
    all_embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            ).to(device)

            outputs = bert_model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1)
            pooled = (outputs.last_hidden_state * mask).sum(1) / mask.sum(1)
            all_embeddings.append(pooled.cpu().numpy())

    return np.vstack(all_embeddings)

X_train_bert = get_bert_embeddings(train_texts)
X_val_bert = get_bert_embeddings(val_texts)

logreg_bert = LogisticRegression(max_iter=1000, n_jobs=-1)
logreg_bert.fit(X_train_bert, y_train)

preds = logreg_bert.predict(X_val_bert)
probs = logreg_bert.predict_proba(X_val_bert)[:, 1]

print("BERT Accuracy:", accuracy_score(y_val, preds))
print("BERT F1:", f1_score(y_val, preds))
print("BERT AUC:", roc_auc_score(y_val, probs))

# ===============================
# SAVE MODELS
# ===============================
print("\nSaving models...")

joblib.dump(tfidf, MODEL_DIR / "tfidf_vectorizer.pkl")
joblib.dump(logreg_tfidf, MODEL_DIR / "logreg_tfidf.pkl")
joblib.dump(logreg_bert, MODEL_DIR / "logreg_bert.pkl")

print("✅ Training complete. Models saved.")
