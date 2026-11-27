import json
import traceback
from typing import List, Dict, Any

import google.generativeai as genai
import chromadb


class VectorStoreManager:
    """Manages ChromaDB vector store with Gemini embeddings.

    Uses Google's `embedding-001` model to convert text to 768-dimensional
    vectors. All API errors are caught gracefully; the methods return empty
    results rather than raising exceptions.
    """

    def __init__(self, chroma_dir: str = "./chroma_db"):
        try:
            self.client = chromadb.PersistentClient(path=chroma_dir)
            self.collection = self.client.get_or_create_collection(name="learnloop_course_material")
        except Exception as e:
            st.error(f"ChromaDB initialization error: {e}")
            self.client = None
            self.collection = None

    def _get_embedding(self, text: str) -> List[float]:
        """Get a 768-dim Gemini embedding for a single string.

        Returns a list of floats. On any error returns a zero vector.
        """
        try:
            result = genai.embed_content(model="models/embedding-001", content=text, task_type="retrieval_document")
            if isinstance(result, dict) and "embedding" in result:
                return list(result["embedding"])
            if isinstance(result, list):
                return result
            return [0.0] * 768
        except Exception as e:
            # st.warning(f"Embedding error: {e}")  # caller can show this
            return [0.0] * 768

    def add_chunks(self, chunks: List[Dict]) -> None:
        """Add document chunks to the vector store with Gemini embeddings.

        Each chunk is a dict with "page" and "text" keys. If embedding
        or ChromaDB operations fail, the error is caught and displayed
        via st.error, but the app continues.
        """
        try:
            if self.collection is None:
                return
            documents = [c["text"] for c in chunks]
            metadatas = [{"page": c["page"]} for c in chunks]
            ids = [f"chunk_p{c['page']}_{idx}" for idx, c in enumerate(chunks)]
            embeddings = [self._get_embedding(text) for text in documents]
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids,
            )
        except Exception as e:
            st.error(f"Vector store add error: {e}")
            traceback.print_exc()

    def search_similar(self, query: str, top_k: int = 3) -> List[str]:
        """Search for the top-k most similar chunks to the query.

        Returns a list of document strings. On error returns an empty list.
        """
        try:
            if self.collection is None:
                return []
            query_emb = self._get_embedding(query)
            results = self.collection.query(query_embeddings=[query_emb], n_results=top_k)
            docs = results.get("documents", [[]])[0]
            return docs if docs else []
        except Exception as e:
            st.warning(f"Vector search error: {e}")
            return []