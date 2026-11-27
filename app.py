import os
import json
import hashlib
import math
import traceback
import io
import sys
from typing import List, Dict, Set, Optional, Any

import streamlit as st
import fitz  # PyMuPDF
import chromadb
import networkx as nx
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

# ==========================================
# 1. CONFIGURATION & GEMINI CLIENT SETUP
# ==========================================

# Configure Gemini API
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

# Model configuration
CHAT_MODEL = "gemini-pro"  # primary chat model
EMBEDDING_MODEL = "models/embedding-001"  # 768-dim embeddings
CHROMADB_DIR = os.getenv("CHROMADB_DIR", "./chroma_db")
COLLECTION_NAME = "learnloop_course_material"
GRAPH_FILE = "knowledge_graph.json"
EMBED_DIM = 768


def get_gemini_chat(model_name: str = CHAT_MODEL):
    """Create a GenerativeModel instance for chat."""
    try:
        return genai.GenerativeModel(model_name)
    except Exception as e:
        st.error(f"Failed to initialize Gemini chat model '{model_name}': {e}")
        return None


def get_gemini_embedding(text: str, model_name: str = EMBEDDING_MODEL) -> List[float]:
    """Get Gemini embedding for a single text string."""
    try:
        result = genai.embed_content(model=model_name, content=text, task_type="retrieval_document")
        if isinstance(result, dict) and "embedding" in result:
            return list(result["embedding"])
        # Some SDK versions return differently
        if isinstance(result, list):
            return result
        return [0.0] * EMBED_DIM
    except Exception as e:
        st.warning(f"Gemini embedding failed: {e}")
        return [0.0] * EMBED_DIM


# ==========================================
# 2. CORE ENGINES & MANAGERS
# ==========================================


class VectorStoreManager:
    """Manages ChromaDB vector store with Gemini embeddings."""

    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMADB_DIR)
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

    def add_chunks(self, chunks: List[Dict]):
        """Add document chunks to the vector store with Gemini embeddings."""
        documents = [c["text"] for c in chunks]
        metadatas = [{"page": c["page"]} for c in chunks]
        ids = [f"chunk_p{c['page']}_{idx}" for idx, c in enumerate(chunks)]
        embeddings = [get_gemini_embedding(text) for text in documents]
        try:
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids,
            )
        except Exception as e:
            st.error(f"ChromaDB add error: {e}")
            # Fallback: try without embeddings (Chroma will use its own function)
            try:
                self.collection.add(documents=documents, metadatas=metadatas, ids=ids)
            except Exception as e2:
                st.error(f"ChromaDB add fallback also failed: {e2}")

    def search_similar(self, query: str, top_k: int = 3) -> List[str]:
        """Search for similar chunks using Gemini embeddings."""
        try:
            query_emb = get_gemini_embedding(query)
            results = self.collection.query(
                query_embeddings=[query_emb], n_results=top_k
            )
            docs = results.get("documents", [[]])[0]
            return docs if docs else []
        except Exception as e:
            st.warning(f"Vector search failed: {e}")
            return []


class KnowledgeGraphManager:
    """Manages the prerequisite knowledge graph using networkx."""

    def __init__(self, persistence_file: str = GRAPH_FILE):
        self.persistence_file = persistence_file
        self.graph = nx.DiGraph()
        self.load_graph()

    def add_concept(self, concept_id: str, name: str, description: str, prerequisites: List[str]):
        """Add a concept and its prerequisite relationships to the graph."""
        try:
            self.graph.add_node(concept_id, name=name, description=description)
            for prereq_id in prerequisites:
                if not self.graph.has_node(prereq_id):
                    self.graph.add_node(prereq_id, name=prereq_id, description="")
                self.graph.add_edge(prereq_id, concept_id)
            self.save_graph()
        except Exception as e:
            st.error(f"Graph add error: {e}")
            st.error(traceback.format_exc())

    def get_prerequisites(self, concept_id: str) -> List[str]:
        """Get prerequisite concepts for a given concept."""
        try:
            if not self.graph.has_node(concept_id):
                return []
            return list(self.graph.predecessors(concept_id))
        except Exception as e:
            st.error(f"Graph prerequisites error: {e}")
            return []

    def get_root_causes(self, weak_concept_ids: List[str]) -> List[str]:
        """Find root cause concepts (ancestors) for weak concepts."""
        try:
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
        except Exception as e:
            st.error(f"Graph root causes error: {e}")
            return []

    def get_graph_data(self) -> Dict:
        """Return graph data for JSON serialization."""
        try:
            nodes = [
                {"id": n, "label": self.graph.nodes[n].get("name", n), "description": self.graph.nodes[n].get("description", "")}
                for n in self.graph.nodes()
            ]
            edges = [{"source": u, "target": v} for u, v in self.graph.edges()]
            return {"nodes": nodes, "edges": edges}
        except Exception as e:
            st.error(f"Graph data error: {e}")
            return {"nodes": [], "edges": []}

    def save_graph(self):
        """Persist the graph to disk."""
        try:
            data = nx.node_link_data(self.graph)
            with open(self.persistence_file, "w") as f:
                json.dump(data, f)
        except Exception as e:
            st.error(f"Graph save error: {e}")

    def load_graph(self):
        """Load the graph from disk if it exists."""
        try:
            if os.path.exists(self.persistence_file):
                with open(self.persistence_file, "r") as f:
                    data = json.load(f)
                    self.graph = nx.node_link_graph(data)
        except Exception as e:
            st.warning(f"Graph load warning (starting fresh): {e}")
            self.graph = nx.DiGraph()


class PDFIngestor:
    """Extract text and concepts from PDF course materials."""

    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        """Extract text chunks from a PDF, page by page."""
        try:
            doc = fitz.open(pdf_path)
            chunks = []
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text("text").strip()
                if text:
                    chunks.append({"page": page_num + 1, "text": text})
            doc.close()
            return chunks
        except Exception as e:
            st.error(f"PDF text extraction error: {e}")
            return []

    def extract_concepts_and_prerequisites(self, text_chunk: str) -> List[Dict]:
        """Use Gemini to extract concepts and prerequisite relationships from text."""
        try:
            model = get_gemini_chat("gemini-1.5-flash")  # flash is faster/cost-effective
            if model is None:
                return []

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

            response = model.generate_content(prompt)
            raw = response.text

            # Strip code fences if the model wrapped it
            if raw.startswith("```"):
                # find the first ``` and last ```
                first = raw.index("```")
                last = raw.rindex("```")
                raw = raw[first + 3:last].strip()

            # Try to parse the JSON list
            concepts = json.loads(raw)
            if isinstance(concepts, list) and len(concepts) > 0:
                # Validate structure
                valid = []
                for c in concepts:
                    if isinstance(c, dict) and "id" in c:
                        valid.append({
                            "id": c.get("id"),
                            "name": c.get("name", c.get("id", "")),
                            "description": c.get("description", ""),
                            "prerequisites": c.get("prerequisites", []),
                        })
                return valid if valid else []
            # If JSON parse failed, try to find JSON object with "concepts" key
            if isinstance(concepts, dict) and "concepts" in concepts:
                return self.extract_concepts_and_prerequisites(
                    json.dumps(concepts["concepts"])
                )
            return []
        except json.JSONDecodeError:
            st.warning("Gemini did not return valid JSON for concept extraction. Try again with a different PDF section.")
            return []
        except Exception as e:
            st.warning(f"Concept extraction error: {e}")
            return []


class HybridRAGGraphRAG:
    """Hybrid RAG + GraphRAG adaptive tutor using Gemini."""

    def __init__(self, vector_store: VectorStoreManager, graph_manager: KnowledgeGraphManager):
        self.vector_store = vector_store
        self.graph_manager = graph_manager

    def generate_remedial_explanation(self, query: str, student_weak_concepts: List[str]) -> str:
        """Generate an adaptive explanation using Gemini, combining semantic text + graph prerequisites."""
        try:
            # 1. Semantic search
            semantic_chunks = self.vector_store.search_similar(query, top_k=3)
            semantic_context = "\n---\n".join(semantic_chunks) if semantic_chunks else ""

            # 2. Get root cause concepts from the graph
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

            # 3. Build the prompt for Gemini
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

            model = get_gemini_chat("gemini-1.5-flash")
            if model is None:
                return "Error: Could not initialize Gemini model."

            response = model.generate_content(prompt)
            if response and response.text:
                return response.text.strip()
            else:
                return "No response generated from Gemini. The model may have flagged the content or hit a limit."

        except Exception as e:
            st.error(f"Error in generative explanation: {e}")
            return f"Failed to generate explanation: {e}"


class AssessmentEngine:
    """Manages student mastery tracking and diagnostic quiz generation."""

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
                is_correct = sub.get("selected_option_index") == sub.get("correct_option_index")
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
        except Exception as e:
            st.error(f"Assessment error: {e}")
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

                model = get_gemini_chat("gemini-1.5-flash")
                if model is None:
                    continue

                prompt = f"""Generate a multiple-choice diagnostic question to test a student's understanding of the following concept.

Concept: {cname}
Description: {desc}

Return STRICTLY a JSON object with this exact format - no prose, no markdown, no extra text:
{{
  "question_id": "q_{cid}",
  "concept_id": "{cid}",
  "question_text": "Question text?",
  "options": ["Option A", "Option B", "Option C", "Option D"],
  "correct_option_index": 0,
  "explanation": "Why the correct answer is correct."
}}
"""

                response = model.generate_content(prompt)
                raw = response.text

                # Strip code fences if present
                if raw.startswith("```"):
                    first = raw.index("```")
                    last = raw.rindex("```")
                    raw = raw[first + 3:last].strip()

                try:
                    q_data = json.loads(raw)
                    # Validate required fields
                    if all(k in q_data for k in ["question_id", "concept_id", "question_text", "options", "correct_option_index", "explanation"]):
                        questions.append(q_data)
                except json.JSONDecodeError:
                    st.warning(f"Gemini did not return valid quiz JSON for concept {cid}.")
                    continue

            return questions
        except Exception as e:
            st.error(f"Quiz generation error: {e}")
            return []


# ==========================================
# 3. STREAMLIT UI APPLICATION
# ==========================================

st.set_page_config(page_title="LearnLoop Adaptive Platform", layout="wide")
st.title("🔄 LearnLoop: All-in-One Hybrid RAG–GraphRAG Adaptive Learning")

# Initialize session state managers if not already present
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

# Sidebar: Student profile + API key
st.sidebar.header("Student Profile")
col1, col2 = st.sidebar.columns([2, 1])
with col1:
    student_id = st.text_input("Student ID", value="student_01")
with col2:
    st.write("")  # spacer
    api_key = st.text_input("Gemini API Key", type="password", value=os.getenv("GOOGLE_API_KEY", ""))
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
        # Reconfigure genai if key changed
        try:
            genai.configure(api_key=api_key)
        except Exception:
            pass

st.session_state.student_id = student_id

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
            with st.spinner("Extracting text, embedding chunks, and building Graph..."):
                # Save temp file
                temp_path = f"temp_{uploaded_file.name}"
                try:
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    # Extract text
                    chunks = st.session_state.ingestor.extract_text_from_pdf(temp_path)
                    if not chunks:
                        st.error("No text extracted from PDF. The PDF may be image-based or corrupted.")
                    else:
                        # Add to ChromaDB vector store
                        st.session_state.vector_mgr.add_chunks(chunks)

                        # Extract concepts from first 5 chunks using Gemini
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

                    # Clean up temp file
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass

                    st.success(f"Successfully processed {len(chunks)} chunks and updated Knowledge Graph!")
                except Exception as e:
                    st.error(f"Error during processing: {e}")
                    traceback_str = traceback.format_exc()
                    st.expander("See technical details").error(traceback_str)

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
        if not GOOGLE_API_KEY and not os.getenv("GOOGLE_API_KEY"):
            st.error("Please enter your Gemini API key in the sidebar to use the tutor.")
        else:
            with st.spinner("Analyzing semantic text and prerequisite root causes via Gemini..."):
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
                    with st.expander("Technical details"):
                        st.error(traceback.format_exc())

# =============================================
# TAB 3: Knowledge Assessment
# =============================================
with tab3:
    st.header("Adaptive Diagnostic Quiz")
    concept_to_test = st.text_input(
        "Enter Concept ID to test", value="mapreduce", key="concept_input"
    )

    if st.button("Generate Diagnostic Quiz", type="primary"):
        if not GOOGLE_API_KEY and not os.getenv("GOOGLE_API_KEY"):
            st.error("Please enter your Gemini API key in the sidebar.")
        else:
            with st.spinner("Generating diagnostic question via Gemini..."):
                try:
                    questions = st.session_state.assessment_engine.generate_quiz_for_concepts([concept_to_test])
                    if questions:
                        st.session_state["current_quiz"] = questions[0]  # store the first question
                        st.success(f"Generated quiz question for **{concept_to_test}**")
                    else:
                        st.error(f"No quiz generated for concept ID '{concept_to_test}'. It may not exist in the knowledge graph yet.")
                except Exception as e:
                    st.error(f"Quiz generation error: {e}")

    # Display quiz if available
    if "current_quiz" in st.session_state and st.session_state["current_quiz"]:
        q = st.session_state["current_quiz"]
        with st.form("quiz_form"):
            st.write(f"**{q['question_text']}**")
            choice = st.radio("Select option:", q["options"])
            selected_idx = q["options"].index(choice)

            submitted = st.form_submit_button("Submit Answer")
            if submitted:
                is_correct = selected_idx == q["correct_option_index"]

                # Update mastery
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
                    st.balloons()