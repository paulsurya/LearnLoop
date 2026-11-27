from typing import List
from vector_store import VectorStoreManager
from graph_manager import KnowledgeGraphManager
from config import LLM_MODEL
from openrouter import chat


class HybridRAGGraphRAG:
    def __init__(
        self, vector_store: VectorStoreManager, graph_manager: KnowledgeGraphManager
    ):
        self.vector_store = vector_store
        self.graph_manager = graph_manager

    def generate_remedial_explanation(
        self, query: str, student_weak_concepts: List[str]
    ) -> str:
        semantic_chunks = self.vector_store.search_similar(query, top_k=3)
        semantic_context = "\n---\n".join(semantic_chunks)

        root_cause_concepts = self.graph_manager.get_root_causes(student_weak_concepts)
        prereq_info = []
        for cid in root_cause_concepts:
            node = self.graph_manager.graph.nodes.get(cid, {})
            name = node.get("name", cid)
            desc = node.get("description", "")
            prereqs = self.graph_manager.get_prerequisites(cid)
            prereq_info.append(
                f"Concept: {name} ({cid})\nDescription: {desc}\nPrerequisites: {', '.join(prereqs)}"
            )

        graph_context = "\n\n".join(prereq_info)

        prompt = f"""You are LearnLoop, an adaptive learning assistant.
Synthesize the provided course textbook excerpts and concept prerequisite context to help the student.
Explicitly highlight any prerequisite foundational concepts they might be missing to address the root cause of their difficulty.

--- SEMANTIC TEXTBOOK EXCERPTS ---
{semantic_context}

--- KNOWLEDGE GRAPH & PREREQUISITE CONTEXT ---
{graph_context}

--- STUDENT QUESTION ---
{query}

--- ADAPTIVE RESPONSE ---
"""

        try:
            return chat(
                model=LLM_MODEL, messages=[{"role": "user", "content": prompt}]
            )
        except Exception as e:
            return f"Error connecting to Ollama: {e}"
