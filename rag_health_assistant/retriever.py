import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# === Load your Excel data ===
df = pd.read_excel("data\\Health_Last_3_month_Data.xlsx")

# Combine all text columns for embeddings
text_cols = [c for c in df.columns if df[c].dtype == "object"]
df["__combined_text__"] = df[text_cols].fillna("").astype(str).agg(" | ".join, axis=1)

# === Load or generate embeddings ===
model = SentenceTransformer("all-MiniLM-L6-v2")

try:
    embeddings = np.load("embeddings.npy")
    print("✅ Loaded saved embeddings from file.")
except FileNotFoundError:
    print("🧠 Generating embeddings for dataset...")
    embeddings = model.encode(
        df["__combined_text__"].tolist(),
        show_progress_bar=True,
        normalize_embeddings=True
    )
    np.save("embeddings.npy", embeddings)
    print("💾 Saved embeddings to embeddings.npy")

# === Create FAISS index ===
index = faiss.IndexFlatIP(embeddings.shape[1])  # cosine similarity
index.add(embeddings)
print(f"✅ FAISS index ready with {index.ntotal} rows")

# === Retriever function ===
def retrieve_context(query, top_k=5):
    """Return top_k most relevant rows from the dataset."""
    query_emb = model.encode([query], normalize_embeddings=True)
    scores, indices = index.search(query_emb, top_k)
    return df.iloc[indices[0]]

# Test run
if __name__ == "__main__":
    query = "Which district has the highest antenatal care performance?"
    results = retrieve_context(query)
    print(results.head())