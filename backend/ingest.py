import argparse
import os
import pickle
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from backend.core.config import settings
from backend.core.utils import chunk_text

def ingest(path: str, index_dir: str = settings.index_dir, model_name: str = settings.embed_model):
    os.makedirs(index_dir, exist_ok=True)

    # read file
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    # split into chunks
    texts = chunk_text(raw)
    if not texts:
        raise ValueError("No chunks found from input file.")

    # embed
    model = SentenceTransformer(model_name)
    X = model.encode(texts, normalize_embeddings=True)
    X = np.array(X, dtype="float32")

    # build FAISS index
    dim = X.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(X)

    # save index + texts
    faiss.write_index(index, os.path.join(index_dir, "index.faiss"))
    with open(os.path.join(index_dir, "texts.pkl"), "wb") as f:
        pickle.dump(texts, f)

    print(f"Indexed {len(texts)} chunks → {index_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="Path to markdown/txt file with FAQs")
    args = parser.parse_args()
    ingest(args.path)
