import numpy as np
import faiss
import os
import pickle

class FAISSVectorStore:
    def __init__(self, persist_dir: str = "faiss_store", vector_dimension: int = None):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.metadata = []
        self.index = None
        self._init_index(vector_dimension)

    def _init_index(self, dimension: int):
        if self.index is None:
            # Create a flat index (brute force)
            self.index = faiss.IndexFlatL2(dimension) # L2 for Euclidean distance

    def add_embeddings(self, embeddings: np.ndarray, metadata: list[dict] = None):
        """Add embeddings to the FAISS index."""
        self.index.add(embeddings)
        if metadata:
            self.metadata.extend(metadata)
        print(f"Added {len(embeddings)} embeddings to the FAISS index.")
        print(f"Total embeddings in the FAISS index: {self.index.ntotal}")

    def save(self):
        faiss_path = os.path.join(self.persist_dir, "index.faiss")
        meta_path = os.path.join(self.persist_dir, "metdata.pkl")
        faiss.write_index(self.index, faiss_path)
        with open(meta_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        print(f"Saved FAISS index and metadata to {self.persist_dir}")

    def load(self):
        faiss_path = os.path.join(self.persist_dir, "index.faiss")
        meta_path = os.path.join(self.persist_dir, "metdata.pkl")
        if os.path.exists(faiss_path):
            self.index = faiss.read_index(faiss_path)
            with open(meta_path, 'rb') as f:
                self.metadata = pickle.load(f)
            print(f"Loaded FAISS index and metadata from {self.persist_dir}")
        else:
            print(f"No FAISS index found at {self.persist_dir}")
        
    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[dict]:
        """Search for the top k nearest neighbors."""
        distances, indices = self.index.search(query_embedding, k)
        results = []
        for i in range(len(indices)):
            results.append({
                "index": int(indices[i]),
                "distance": float(distances[i]),
                "metadata": self.metadata[int(indices[i])] if i < len(self.metadata) else None
            })
        return results
            
