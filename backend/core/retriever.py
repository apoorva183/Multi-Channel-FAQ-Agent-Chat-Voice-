import os
import pickle
from typing import List, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from .config import settings

class Retriever:
    def __init__(self, index_dir: str = settings.index_dir, model_name: str = settings.embed_model):
        self.index_dir = index_dir
        self.model = SentenceTransformer(model_name)
        self.index_path = os.path.join(index_dir, "index.faiss")
        self.meta_path = os.path.join(index_dir, "texts.pkl")
        self.index = None
        self.texts: List[str] = []
        self._load()

    def _load(self):
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, "rb") as f:
                self.texts = pickle.load(f)
        else:
            self.index = None
            self.texts = []

    def search(self, query: str, k: int = 3) -> List[Tuple[float, str]]:
        if not self.texts or self.index is None:
            return []
        q_emb = self._embed([query])
        D, I = self.index.search(q_emb, min(k, len(self.texts)))
        results = []
        for dist, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx == -1:
                continue
            results.append((float(dist), self.texts[idx]))
        return results

    def _embed(self, texts: List[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True)
        return np.array(vecs, dtype="float32")

retriever = Retriever()
