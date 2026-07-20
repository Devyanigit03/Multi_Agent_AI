import os
import glob
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Paths
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faiss_index.bin")
METADATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metadata.pkl")

# Load model (use lightweight miniLM)
print("Loading sentence-transformer model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

def ingest_kb():
    files = glob.glob(os.path.join(DATA_DIR, "*.txt"))
    if not files:
        print(f"No knowledge base files found in {DATA_DIR}!")
        return

    documents = []
    
    for file_path in files:
        filename = os.path.basename(file_path)
        print(f"Ingesting {filename}...")
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        # Split by line
        lines = [line.strip() for line in content.split("\n") if line.strip()]
        if not lines:
            continue
            
        current_chunk = []
        for line in lines:
            # If line looks like a question/numbered section, start a new chunk
            if line[0].isdigit() and (line[1] == '.' or (len(line) > 2 and line[2] == '.')):
                if current_chunk:
                    documents.append({
                        "text": " ".join(current_chunk),
                        "source": filename,
                        "chunk_id": f"{filename}_{len(documents)}"
                    })
                current_chunk = [line]
            else:
                current_chunk.append(line)
                
        if current_chunk:
            documents.append({
                "text": " ".join(current_chunk),
                "source": filename,
                "chunk_id": f"{filename}_{len(documents)}"
            })
            
    if not documents:
        print("No documents chunked.")
        return
        
    texts = [doc["text"] for doc in documents]
    
    print(f"Computing embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = embeddings / norms
    
    # Create FAISS Index using inner-product on normalized vectors for cosine similarity
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    
    # Save index and metadata
    faiss.write_index(index, INDEX_PATH)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(documents, f)
        
    print(f"Successfully created FAISS index with {len(documents)} vectors.")

if __name__ == "__main__":
    ingest_kb()
