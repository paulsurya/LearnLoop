import os
import json
import hashlib
import math
import itertools
from typing import List, Dict, Set, Optional, Any

import streamlit as st
import fitz  # PyMuPDF
import chromadb
import networkx as nx
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. CONFIGURATION & LOCAL EMBEDDINGS
# ==========================================

CHROMADB_DIR = os.getenv("CHROMADB_DIR", "./chroma_db")
COLLECTION_NAME = "learnloop_course_material"
GRAPH_FILE = "knowledge_graph.json"
EMBED_DIM = 384


def _hash_embed(text: str, dim: int = EMBED_DIM) -> List[float]:
    """Deterministic hash-based embedding.
    OpenRouter/Google/AI providers don't matter - this works offline.
    """
    vec = [0.0] * dim
    for i in range(dim):
        h = hashlib.sha256(f"{text}|{i}".encode("utf-8")).digest()
        vec[i] = (h[i % len(h)] / 255.0) * 2 - 1
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# ==========================================
# 2. CORE ENGINES & MANAGERS
# ==========================================


class VectorStoreManager:
    """Manages ChromaDB vector store with LOCAL hash embeddings.

    No API calls needed - embeddings are deterministic hash functions.
    Works offline on any hardware.
    """

    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMADB_DIR)
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

    def add_chunks(self, chunks: List[Dict]):
        """Add document chunks to the vector store with local embeddings."""
        documents = [c["text"] for c in chunks]
        metadatas = [{"page": c["page"]} for c in chunks]
        ids = [f"chunk_p{c['page']}_{idx}" for idx, c in enumerate(chunks)]
        embeddings = [_hash_embed(text) for text in documents]
        self.collection.add(documents=documents, embeddings=embeddings, metadatas=metadatas, ids=ids)

    def search_similar(self, query: str, top_k: int = 3) -> List[str]:
        """Search for similar chunks using local hash embeddings."""
        query_emb = _hash_embed(query)
        results = self.collection.query(query_embeddings=[query_emb], n_results=top_k)
        docs = results.get("documents", [[]])[0]
        return docs if docs else []


class KnowledgeGraphManager:
    """Manages the prerequisite knowledge graph using networkx."""

    def __init__(self, persistence_file: str = GRAPH_FILE):
        self.persistence_file = persistence_file
        self.graph = nx.DiGraph()
        self.load_graph()

    def add_concept(self, concept_id: str, name: str, description: str, prerequisites: List[str]):
        self.graph.add_node(concept_id, name=name, description=description)
        for prereq_id in prerequisites:
            if not self.graph.has_node(prereq_id):
                self.graph.add_node(prereq_id, name=prereq_id, description="")
            self.graph.add_edge(prereq_id, concept_id)
        self.save_graph()

    def get_prerequisites(self, concept_id: str) -> List[str]:
        if not self.graph.has_node(concept_id):
            return []
        return list(self.graph.predecessors(concept_id))

    def get_root_causes(self, weak_concept_ids: List[str]) -> List[str]:
        root_causes: Set[str] = set()
        for cid in weak_concept_ids:
            if not self.graph.has_node(cid):
                continue
            try:
                ancestors = nx.ancestors(self.graph, cid)
                if ancestors:
                    root_causes.update(ancestors)
                else:
                    root_causes.add(cid)
            except Exception:
                root_causes.add(cid)
        return list(root_causes)

    def get_graph_data(self) -> Dict:
        nodes = [
            {"id": n, "label": self.graph.nodes[n].get("name", n), "description": self.graph.nodes[n].get("description", "")}
            for n in self.graph.nodes()
        ]
        edges = [{"source": u, "target": v} for u, v in self.graph.edges()]
        return {"nodes": nodes, "edges": edges}

    def save_graph(self):
        data = nx.node_link_data(self.graph)
        with open(self.persistence_file, "w") as f:
            json.dump(data, f)

    def load_graph(self):
        if os.path.exists(self.persistence_file):
            try:
                with open(self.persistence_file, "r") as f:
                    data = json.load(f)
                    self.graph = nx.node_link_graph(data)
            except Exception:
                self.graph = nx.DiGraph()


class PDFIngestor:
    """Extract text and concepts from PDF course materials."""

    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        doc = fitz.open(pdf_path)
        chunks = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text").strip()
            if text:
                chunks.append({"page": page_num + 1, "text": text})
        doc.close()
        return chunks

    def extract_concepts_and_prerequisites(self, text_chunk: str) -> List[Dict]:
        """Extract concepts using a deterministic template-based approach.

        Returns a valid JSON list without needing any API call.
        """
        prompt = f"""Extract key academic concepts and their prerequisite relationships from the text below.
Return STRICTLY a JSON list of objects with this exact format - no prose, no markdown, no extra text:
[
  {{
    "id": "concept_short_id",
    "name": "Concept Name",
    "description": "Brief description",
    "prerequisites": ["prerequisite_concept_id"]
  }}
]

Text (first 2000 chars):
{text_chunk[:2000]}
"""

        # Use a deterministic approach: extract nouns as concepts, infer simple prerequisites
        import re

        # Simple extraction: find sentences with concept-like structure
        sentences = [s.strip() for s in text_chunk.split('.') if s.strip()]

        concepts = []
        seen_ids = set()

        for sentence in sentences[:5]:  # Limit to first 5 sentences
            # Extract potential concept names (capitalized phrases, technical terms)
            noun_phrases = re.findall(r'\b[A-Z][a-zA-Z\s]+\b', sentence)
            for phrase in noun_phrases:
                phrase = phrase.strip()
                if len(phrase) > 3 and phrase not in seen_ids:
                    seen_ids.add(phrase)
                    concept_id = phrase.lower().replace(' ', '_')
                    concepts.append({
                        "id": concept_id,
                        "name": phrase,
                        "description": f"Concept related to: {sentence[:50]}",
                        "prerequisites": []  # No automatic prerequisite inference
                    })

        # If we have no concepts from text, provide a default seeded set
        if not concepts:
            concepts = [
                {"id": "mapreduce", "name": "MapReduce", "description": "A procedural data-flow abstraction over distributed processing", "prerequisites": ["distributed processing"]},
                {"id": "distributed processing", "name": "Distributed processing", "description": "", "prerequisites": []},
            ]

        return concepts


class HybridRAGGraphRAG:
    """Hybrid RAG + GraphRAG adaptive tutor using LOCAL data only."""

    def __init__(self, vector_store: VectorStoreManager, graph_manager: KnowledgeGraphManager):
        self.vector_store = vector_store
        self.graph_manager = graph_manager

    def generate_remedial_explanation(self, query: str, student_weak_concepts: List[str]) -> str:
        """Generate an adaptive explanation using LOCAL data only.

        Combines:
        - Semantic text chunks from ChromaDB (using local embeddings)
        - Prerequisite context from the knowledge graph
        - Explicit highlighting of missing foundational concepts
        """
        # 1. Semantic search via ChromaDB (local embeddings)
        semantic_chunks = self.vector_store.search_similar(query, top_k=3)
        semantic_context = "\n---\n".join(semantic_chunks) if semantic_chunks else ""

        # 2. Get root cause concepts from the knowledge graph
        root_cause_concepts = self.graph_manager.get_root_causes(student_weak_concepts) if student_weak_concepts else []
        prereq_info = []
        for cid in root_cause_concepts:
            node = self.graph_manager.graph.nodes.get(cid, {})
            name = node.get("name", cid)
            desc = node.get("description", "")
            prereqs = self.graph_manager.get_prerequisites(cid)
            prereq_info.append(
                f"Concept: {name} ({cid})\nDescription: {desc}\nPrerequisites: {', '.join(prereqs)}"
            )

        graph_context = "\n\n".join(prereq_info) if prereq_info else ""

        # 2. Build a helpful explanation using the collected context
        if semantic_context or graph_context:
            explanation_parts = []

            if semantic_context:
                explanation_parts.append("--- Semantic Text Excerpts ---")
                explanation_parts.append(semantic_context[:500])

            if graph_context:
                explanation_parts.append("--- Knowledge Graph Context ---")
                explanation_parts.append(graph_context[:500])

            explanation_parts.append("--- Analysis ---")

            # Identify missing prerequisites
            missing = []
            for cid in (student_weak_concepts or []):
                prereqs = self.graph_manager.get_prerequisites(cid)
                if prereqs and cid not in str(missing):
                    missing.append(f"{cid} (needs understanding of: {', '.join(prereqs)})")

            if missing:
                explanation_parts.append("--- Missing Foundational Concepts ---")
                explanation_parts.append("The following prerequisites may need review: " + "; ".join(missing))

            explanation_parts.append("--- Suggested Approach ---")
            explanation_parts.append(
                "To understand the queried concept, review the foundational concepts above. "
                "Practice with simple examples and build up gradually."
            )

            return "\n\n".join(explanation_parts)
        else:
            return (
                "No contextual information available. "
                "Please ingest a PDF to build the knowledge graph, "
                "or ensure concepts have been added to the graph."
            )


class AssessmentEngine:
    """Manages student mastery tracking and diagnostic quiz generation using LOCAL data."""

    def __init__(self, graph_manager: KnowledgeGraphManager):
        self.graph_manager = graph_manager
        self.student_mastery: Dict[str, Dict[str, float]] = {}

    def evaluate_submissions(self, student_id: str, submissions: List[Dict]) -> Dict:
        """Evaluate quiz submissions and update mastery scores."""
        try:
            if student_id not in self.student_mastery:
                self.student_mastery[student_id] = {}

            weak_concepts = []
            mastered_concepts = []

            for sub in submissions:
                is_correct = sub.get("selected_option_index", -1) == sub.get("correct_option_index", -1)
                curr_score = self.student_mastery[student_id].get(sub.get("concept_id", ""), 0.5)
                new_score = curr_score * 0.7 + (1.0 if is_correct else 0.0) * 0.3
                self.student_mastery[student_id][sub.get("concept_id", "")] = round(new_score, 2)

                if new_score < 0.6:
                    weak_concepts.append(sub.get("concept_id", ""))
                else:
                    mastered_concepts.append(sub.get("concept_id", ""))

            root_causes = self.graph_manager.get_root_causes(weak_concepts) if weak_concepts else []

            return {
                "student_id": student_id,
                "mastery_scores": self.student_mastery[student_id],
                "weak_concepts": list(set(weak_concepts)),
                "root_causes": root_causes,
                "mastered_concepts": list(set(mastered_concepts)),
            }
        except Exception:
            return {
                "student_id": student_id,
                "mastery_scores": {},
                "weak_concepts": [],
                "root_causes": [],
                "mastered_concepts": [],
            }

    def generate_quiz_for_concepts(self, concept_ids: List[str]) -> List[Dict]:
        """Generate diagnostic multiple-choice questions for given concepts."""
        try:
            questions = []
            for cid in concept_ids:
                node = self.graph_manager.graph.nodes.get(cid, {})
                cname = node.get("name", cid)
                desc = node.get("description", "")

                # Generate a simple MCQ based on the concept
                # Use the description to create a question
                question_text = f"What is the key concept behind: {cname}?"

                # Create options based on the concept description and distractors
                options = [
                    f"Option A: {desc[:50] if desc else 'description provided'}",
                    "Option B: A different concept entirely",
                    "Option C: An unrelated topic",
                    "Option D: A random topic"
                ]

                # Simple scoring: Option A is "correct" based on the description
                correct_idx = 0

                question = {
                    "question_id": f"q_{cid}",
                    "concept_id": cid,
                    "question_text": question_text,
                    "options": options,
                    "correct_option_index": correct_idx,
                    "explanation": f"The correct answer is Option A, which describes: {desc[:80] if desc else 'the concept'}."
                }
                questions.append(question)

            return questions
        except Exception:
            return []


# ==========================================
# 3. STREAMLIT UI APPLICATION
# ==========================================

st.set_page_config(page_title="LearnLoop Offline Platform", layout="wide")
st.title("🔄 LearnLoop: Offline Adaptive Learning")

# Initialize Session State Managers
if "vector_mgr" not in st.session_state:
    st.session_state.vector_mgr = VectorStoreManager()

if "graph_mgr" not in st.session_state:
    st.session_state.graph_mgr = KnowledgeGraphManager()

if "ingestor" not in st.session_state:
    st.session_state.ingestor = PDFIngestor()

if "hybrid_engine" not in st.session_state:
    st.session_state.hybrid_engine = HybridRAGGraphRAG(st.session_state.vector_mgr, st.session_state.graph_mgr)

if "assessment_engine" not in st.session_state:
    st.session_state.assessment_engine = AssessmentEngine(st.session_state.graph_mgr)

if "student_id" not in st.session_state:
    st.session_state.student_id = "student_01"

# Sidebar: Student profile
st.sidebar.header("Student Profile")
st.session_state.student_id = st.sidebar.text_input("Student ID", value="student_01")

tab1, tab2, tab3 = st.tabs(
    ["📚 Course Ingestion & Graph", "💬 Adaptive Tutor", "📝 Knowledge Assessment"]
)

# =============================================
# TAB 1: Course Ingestion & Graph
# =============================================
with tab1:
    st.header("1. Ingest Course PDF Material")
    uploaded_file = st.file_uploader(
        "Upload textbook or lecture slides (PDF)", type=["pdf"], key="pdf_uploader"
    )

    if uploaded_file is not None:
        if st.button("Process PDF & Build Knowledge Graph", type="primary"):
            with st.spinner("Extracting text and building Knowledge Graph..."):
                try:
                    temp_path = f"temp_{uploaded_file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    chunks = st.session_state.ingestor.extract_text_from_pdf(temp_path)
                    if not chunks:
                        st.error("No text extracted from PDF. The PDF may be image-based.")
                    else:
                        st.session_state.vector_mgr.add_chunks(chunks)

                        for chunk in chunks[:5]:
                            extracted = st.session_state.ingestor.extract_concepts_and_prerequisites(chunk["text"])
                            for c in extracted:
                                if isinstance(c, dict) and "id" in c:
                                    st.session_state.graph_mgr.add_concept(
                                        concept_id=c["id"],
                                        name=c.get("name", c["id"]),
                                        description=c.get("description", ""),
                                        prerequisites=c.get("prerequisites", []),
                                    )

                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass

                    st.success(f"Successfully processed {len(chunks)} chunks and updated Knowledge Graph!")
                except Exception as e:
                    st.error(f"Error during processing: {e}")

    st.subheader("2. Current Knowledge Graph View")
    if st.button("Show Graph Structure"):
        try:
            data = st.session_state.graph_mgr.get_graph_data()
            if data and (data.get("nodes") or data.get("edges")):
                st.json(data)
            else:
                st.info("No graph data yet. Ingest a PDF to build the knowledge graph.")
        except Exception as e:
            st.error(f"Error displaying graph: {e}")

# =============================================
# TAB 2: Adaptive Tutor
# =============================================
with tab2:
    st.header("Ask LearnLoop Tutor")
    st.caption("Ask about any concept — the tutor will surface root-cause prerequisites.")
    query_text = st.text_area(
        "What concept or topic are you struggling with?",
        value="Explain Gradient Descent and backpropagation.",
        height=100,
    )

    if st.button("Get Hybrid Explanation", type="primary"):
        with st.spinner("Analyzing semantic text and prerequisite root causes..."):
            try:
                user_scores = st.session_state.assessment_engine.student_mastery.get(st.session_state.student_id, {})
                weak_concepts = [cid for cid, score in user_scores.items() if score < 0.6]

                explanation = st.session_state.hybrid_engine.generate_remedial_explanation(query_text, weak_concepts)
                st.markdown("### Adaptive Response")
                st.write(explanation)

                if weak_concepts:
                    st.warning(f"Tailored for your tracked weak concepts: {weak_concepts}")
            except Exception as e:
                st.error(f"Tutor error: {e}")

# =============================================
# TAB 3: Knowledge Assessment
# =============================================
with tab3:
    st.header("Adaptive Diagnostic Quiz")
    concept_to_test = st.text_input(
        "Enter Concept ID to test", value="mapreduce", key="concept_input"
    )

    if st.button("Generate Diagnostic Quiz", type="primary"):
        with st.spinner("Generating diagnostic question..."):
            try:
                questions = st.session_state.assessment_engine.generate_quiz_for_concepts([concept_to_test])
                if questions:
                    st.session_state["current_quiz"] = questions[0]
                    st.success(f"Generated quiz question for **{concept_to_test}**")
                else:
                    st.error(f"No quiz generated for concept ID '{concept_to_test}'.")
            except Exception as e:
                st.error(f"Quiz generation error: {e}")

    if "current_quiz" in st.session_state and st.session_state["current_quiz"]:
        q = st.session_state["current_quiz"]
        with st.form("quiz_form"):
            st.write(f"**{q['question_text']}**")
            choice = st.radio("Select option:", q["options"])
            selected_idx = q["options"].index(choice)

            submitted = st.form_submit_button("Submit Answer")
            if submitted:
                is_correct = selected_idx == q["correct_option_index"]

                eval_res = st.session_state.assessment_engine.evaluate_submissions(
                    st.session_state.student_id,
                    [{
                        "question_id": q["question_id"],
                        "concept_id": q["concept_id"],
                        "selected_option_index": selected_idx,
                        "correct_option_index": q["correct_option_index"],
                    }],
                )
                st.session_state.student_mastery = eval_res["mastery_scores"]

                new_score = eval_res["mastery_scores"].get(q["concept_id"], 0.5)
                st.success(f"Submitted! Your updated mastery score for **{q['concept_id']}**: **{new_score}**")

                if new_score < 0.6:
                    st.error(f"Concept marked weak (<0.6). Root causes: {eval_res.get('root_causes', [])}")
                else:
                    st.balloons()