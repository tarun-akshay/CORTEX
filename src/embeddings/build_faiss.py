# -------- Auto-install dependencies if missing --------
try:
    import faiss
except ImportError:
    import os
    os.system("pip install faiss-cpu")
    import faiss

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    import os
    os.system("pip install sentence-transformers")
    from sentence_transformers import SentenceTransformer

import json
from pathlib import Path
import numpy as np
import pickle

# -------- Paths --------
CHUNKS_PATH = Path("data/processed/knowledge_chunks.json")
FAISS_DIR = Path("embeddings/faiss_index")
FAISS_DIR.mkdir(parents=True, exist_ok=True)

INDEX_PATH = FAISS_DIR / "knowledge.index"
META_PATH = FAISS_DIR / "metadata.pkl"

# -------- Load Knowledge Chunks --------
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

texts = [c["content"] for c in chunks]

print(f"Loaded {len(texts)} knowledge chunks")

# -------- Load Embedding Model --------
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# -------- Generate Embeddings --------
embeddings = model.encode(
    texts,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

dim = embeddings.shape[1]
print(f"Embedding dimension: {dim}")

# -------- Build FAISS Index --------
index = faiss.IndexFlatIP(dim)  # cosine similarity (via normalized vectors)
index.add(embeddings)

print(f"FAISS index contains {index.ntotal} vectors")

# -------- Save Index & Metadata --------
faiss.write_index(index, str(INDEX_PATH))

with open(META_PATH, "wb") as f:
    pickle.dump(chunks, f)

print("FAISS index and metadata saved successfully")

