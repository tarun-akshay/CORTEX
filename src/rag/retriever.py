import faiss
import pickle
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# -------- Paths --------
FAISS_DIR = Path("embeddings/faiss_index")
INDEX_PATH = FAISS_DIR / "knowledge.index"
META_PATH = FAISS_DIR / "metadata.pkl"

# -------- Load FAISS Index --------
index = faiss.read_index(str(INDEX_PATH))

with open(META_PATH, "rb") as f:
    metadata = pickle.load(f)

print(f"Loaded FAISS index with {index.ntotal} vectors")

# -------- Load Embedding Model --------
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# -------- Retrieval Function --------
def retrieve_context(query_text: str, top_k: int = 3):
    """
    Embed query text and retrieve top-k relevant knowledge chunks
    """
    query_embedding = model.encode(
        [query_text],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores, indices = index.search(query_embedding, top_k)

    results = []
    for idx, score in zip(indices[0], scores[0]):
        if idx == -1:
            continue
        results.append({
            "content": metadata[idx]["content"],
            "source": metadata[idx]["source"],
            "score": float(score)
        })

    return results


# -------- Test Retrieval --------
if __name__ == "__main__":
    test_query = (
        "Engine oil pressure decreasing, coolant temperature rising, "
        "knock sensor values increasing"
    )

    retrieved = retrieve_context(test_query, top_k=3)

    print("\n Retrieved Knowledge:\n")
    for i, r in enumerate(retrieved, 1):
        print(f"--- Result {i} | Score: {r['score']:.3f} ---")
        print(r["content"])
        print()
