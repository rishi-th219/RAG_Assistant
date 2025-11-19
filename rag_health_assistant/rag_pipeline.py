# rag_pipeline.py
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# === 1️⃣ Load Data and Index ===
df = pd.read_excel(r"data\Health_Last_3_month_Data.xlsx")
embeddings = np.load("embeddings.npy")

# Combine text columns
text_cols = [c for c in df.columns if df[c].dtype == "object" or np.issubdtype(df[c].dtype, np.number)]
df["__combined_text__"] = df[text_cols].fillna("").astype(str).agg(" | ".join, axis=1)

# Load FAISS index
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

# === 2️⃣ Load Embedding Model (for query encoding) ===
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# === 3️⃣ Load Local LLM (Mistral-7B or small Phi model) ===
model_id = "mistralai/Mistral-7B-Instruct-v0.2"  # Can replace with "microsoft/Phi-3-mini-4k-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    device_map="auto", 
    torch_dtype=torch.float16
)

# === 4️⃣ Retriever Function ===
def retrieve_context(query, top_k=5):
    query_emb = embedder.encode([query], normalize_embeddings=True)
    scores, indices = index.search(query_emb, top_k)
    return df.iloc[indices[0]]

# === 5️⃣ LLM Query Function ===
def ask_llm(question, context_rows):
    context_text = "\n\n".join(context_rows["__combined_text__"].tolist())
    prompt = f"""
You are a public health analyst.
Analyze the following health dataset:

{context_text}

Question: {question}

Provide a clear, data-driven answer, mentioning trends or outliers if possible.
"""
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda" if torch.cuda.is_available() else "cpu")
    output = model.generate(**inputs, max_new_tokens=400)
    return tokenizer.decode(output[0], skip_special_tokens=True)

# === 6️⃣ Full RAG Pipeline ===
def rag_query(question):
    context = retrieve_context(question, top_k=5)
    answer = ask_llm(question, context)
    return answer
