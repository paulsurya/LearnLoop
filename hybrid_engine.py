import json
import traceback
from typing import List, Dict, Any

import google.generativeai as genai


class HybridRAGGraphRAG:
    """Hybrid RAG + GraphRAG adaptive tutor using Gemini.

    Combines semantic search (ChromaDB + Gemini embeddings) with
    prerequisite knowledge graph (networkx) to produce adaptive
    explanations that surface missing foundational concepts.
    """

    def __init__(self, vector_store, graph_manager):
        self.vector_store = vector_store
        self.graph_manager = graph_manager

    def generate_remedial_explanation(self, query: str, student_weak_concepts: List[str]) -> str:
        """Generate an adaptive explanation using Gemini.

        Combines:
        - Semantic textbook excerpts from ChromaDB
        - Prerequisite context from the knowledge graph
        - Explicit highlighting of missing foundational concepts
        """
        try:
            # 1. Semantic search via ChromaDB + Gemini embeddings
            semantic_chunks = self.vector_store.search_similar(query, top_k=3)
            semantic_context = "\n---\n".join(semantic_chunks) if semantic_chunks else ""

            # 2. Get root cause concepts from the knowledge graph
            root_cause_concepts = (
                self.graph_manager.get_root_causes(student_weak_concepts)
                if student_weak_concepts
                else []
            )

            prereq_info = []
            for cid in root_cause_concepts:
                try:
                    node = self.graph_manager.graph.nodes.get(cid, {})
                    name = node.get("name", cid)
                    desc = node.get("description", "")
                    prereqs = self.graph_manager.get_prerequisites(cid)
                    prereq_info.append(
                        f"Concept: {name} ({cid})\nDescription: {desc}\nPrerequisites: {', '.join(prereqs)}"
                    )
                except Exception:
                    continue

            graph_context = "\n\n".join(prereq_info) if prereq_info else ""

            # 3. Build the Gemini prompt
            prompt = f"""You are LearnLoop, an adaptive learning assistant.
Synthesize the textbook excerpts and prerequisite context to help the student.
Explicitly highlight any prerequisite foundational concepts they might be missing to address the root cause of their difficulty.

--- SEMANTIC TEXTBOOK EXCERPTS ---
{semantic_context}

--- KNOWLEDGE GRAPH & PREREQUISITE CONTEXT ---
{graph_context}

--- STUDENT QUESTION ---
{query}

--- ADAPTIVE RESPONSE ---
Provide a concise, helpful answer. If missing foundational concepts are identified, mention them clearly and explain why they matter. If the question cannot be answered from the provided context, say so honestly.
"""

            model = genai.GenerativeModel("gemini-1.5-flash")
            response = model.generate_content(prompt)

            # Robustly get the text response
            if response and hasattr(response, "text") and response.text:
                text = response.text.strip()
                # Avoid returning just a refusal string if possible
                if text and text.lower() not in ["refusal", "safety"]:
                    return text
            # Fallback if model didn't return useful text
            return "I'm having trouble generating a response right now. Please try again with a different question or check your API key."

        except Exception as e:
            st.error(f"Error in generative explanation: {e}")
            # Return a readable error rather than traceback to the user
            return f"Unable to generate explanation at this time. Error: {e}"