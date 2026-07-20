import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faiss_index.bin")
METADATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metadata.pkl")

# Load model (re-use same miniLM)
_model = None
def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

# Cached variables for Index and Metadata
_index = None
_metadata = None

def load_index_and_metadata():
    global _index, _metadata
    if _index is None:
        if not os.path.exists(INDEX_PATH) or not os.path.exists(METADATA_PATH):
            raise FileNotFoundError("FAISS index or metadata not found. Please run ingest.py first.")
        _index = faiss.read_index(INDEX_PATH)
        with open(METADATA_PATH, "rb") as f:
            _metadata = pickle.load(f)
    return _index, _metadata

def retrieve_context(query: str, top_k: int = 2):
    try:
        index, metadata = load_index_and_metadata()
        model = get_model()
        
        # Embed query
        query_vector = model.encode([query])
        query_vector = np.array(query_vector).astype("float32")
        norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        query_vector = query_vector / norm
        
        # Search index using cosine similarity on normalized vectors
        scores, indices = index.search(query_vector, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(metadata):
                continue
            item = metadata[idx]
            results.append({
                "text": item["text"],
                "source": item["source"],
                "score": float(score)
            })
        return results
    except Exception as e:
        print(f"Error during retrieval: {e}")
        return []

if __name__ == "__main__":
    # Quick debug
    res = retrieve_context("What is your refund window?")
    for r in res:
        print(f"[{r['source']}] (score: {r['score']:.4f}):\n{r['text']}\n")
