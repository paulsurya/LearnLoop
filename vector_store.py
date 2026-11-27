import os
import math
import hashlib

os.environ["ANONYMIZED_TELEMETRY"] = "False"


import chromadb
from typing import List, Dict
from config import CHROMADB_DIR, COLLECTION_NAME

EMBED_DIM = 384


def embed_text(text: str) -> List[float]:
    vec = [0.0] * EMBED_DIM
    for i in range(EMBED_DIM):
        h = hashlib.sha256(f"{text}|{i}".encode("utf-8")).digest()
        vec[i] = (h[i % len(h)] / 255.0) * 2 - 1
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class VectorStoreManager:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMADB_DIR)
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

    def add_chunks(self, chunks: List[Dict]):
        documents = [c["text"] for c in chunks]
        metadatas = [{"page": c["page"]} for c in chunks]
        ids = [f"chunk_p{c['page']}_{idx}" for idx, c in enumerate(chunks)]
        embeddings = [embed_text(text) for text in documents]
        self.collection.add(documents=documents, embeddings=embeddings, metadatas=metadatas, ids=ids)

    def search_similar(self, query: str, top_k: int = 3) -> List[str]:
        query_emb = embed_text(query)
        results = self.collection.query(query_embeddings=[query_emb], n_results=top_k)
        docs = results.get("documents", [[]])[0]
        return docs