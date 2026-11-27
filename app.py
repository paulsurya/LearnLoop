import os
import json
import hashlib
import math
import requests
from typing import List, Dict, Set, Optional
from pydantic import BaseModel

os.environ["ANONYMIZED_TELEMETRY"] = "False"

import streamlit as st
import fitz  # PyMuPDF
import chromadb
import networkx as nx
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. CONFIGURATION & OPENROUTER LLM CLIENT
# ==========================================

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "meta-llama/llama-3.1-8b-instruct")
CHROMADB_DIR = os.getenv("CHROMADB_DIR", "./chroma_db")
COLLECTION_NAME = "learnloop_course_material"
GRAPH_FILE = "knowledge_graph.json"
EMBED_DIM = 384


def chat(messages, model=None, response_format=None, temperature=0.7, max_tokens=None):
    api_key = os.getenv("OPENROUTER_API_KEY") or OPENROUTER_API_KEY
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Please configure your .env file.")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/paulsurya/LearnLoop",
        "X-OpenRouter-Title": "LearnLoop",
    }
    payload = {
        "model": model or LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
    }
    if response_format:
        payload["response_format"] = response_format
    if max_tokens:
        payload["max_tokens"] = max_tokens
    resp = requests.post(f"{OPENROUTER_BASE_URL}/chat/completions", headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def embed_text(text: str) -> List[float]:
    vec = [0.0] * EMBED_DIM
    for i in range(EMBED_DIM):
        h = hashlib.sha256(f"{text}|{i}".encode("utf-8")).digest()
        vec[i] = (h[i % len(h)] / 255.0) * 2 - 1
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# ==========================================
# 2. CORE ENGINES & MANAGERS
# ==========================================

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


class KnowledgeGraphManager:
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
            ancestors = nx.ancestors(self.graph, cid)
            if ancestors:
                root_causes.update(ancestors)
            else:
                root_causes.add(cid)
        return list(root_causes)

    def get_graph_data(self) -> Dict:
        nodes = [{"id": n, "label": self.graph.nodes[n].get("name", n), "description": self.graph.nodes[n].get("description", "")} for n in self.graph.nodes()]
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
            except Exception as e:
                print(f"Failed to load graph: {e}")
                self.graph = nx.DiGraph()


class PDFIngestor:
    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        doc = fitz.open(pdf_path)
        chunks = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text").strip()
            if text:
                chunks.append({"page": page_num + 1, "text": text})
        return chunks

    def extract_concepts_and_prerequisites(self, text_chunk: str) -> List[Dict]:
        prompt = f"""Extract key academic concepts and their prerequisite relationships from the text below.
Return strictly a JSON list of objects with the following format:
[
  {{
    "id": "concept_short_id",
    "name": "Concept Name",
    "description": "Brief description",
    "prerequisites": ["prerequisite_concept_id"]
  }}
]

Text:
{text_chunk[:2000]}
"""
        try:
            content = chat(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            concepts = json.loads(content)
            if isinstance(concepts, list):
                return concepts
            elif isinstance(concepts, dict) and "concepts" in concepts:
                return concepts["concepts"]
            return []
        except Exception as e:
            print(f"Error calling OpenRouter for concept extraction: {e}")
            return []


class HybridRAGGraphRAG:
    def __init__(self, vector_store: VectorStoreManager, graph_manager: KnowledgeGraphManager):
        self.vector_store = vector_store
        self.graph_manager = graph_manager

    def generate_remedial_explanation(self, query: str, student_weak_concepts: List[str]) -> str:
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

        prompt = f"""You are LearnLoop, an adaptive learning assistant powered by OpenRouter.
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
            return f"Error connecting to OpenRouter: {e}"


class AssessmentEngine:
    def __init__(self, graph_manager: KnowledgeGraphManager):
        self.graph_manager = graph_manager
        self.student_mastery: Dict[str, Dict[str, float]] = {}

    def evaluate_submissions(self, student_id: str, submissions: List[Dict]) -> Dict:
        if student_id not in self.student_mastery:
            self.student_mastery[student_id] = {}

        weak_concepts = []
        mastered_concepts = []

        for sub in submissions:
            is_correct = sub["selected_option_index"] == sub["correct_option_index"]
            curr_score = self.student_mastery[student_id].get(sub["concept_id"], 0.5)
            new_score = curr_score * 0.7 + (1.0 if is_correct else 0.0) * 0.3
            self.student_mastery[student_id][sub["concept_id"]] = round(new_score, 2)

            if new_score < 0.6:
                weak_concepts.append(sub["concept_id"])
            else:
                mastered_concepts.append(sub["concept_id"])

        root_causes = self.graph_manager.get_root_causes(weak_concepts)

        return {
            "student_id": student_id,
            "mastery_scores": self.student_mastery[student_id],
            "weak_concepts": list(set(weak_concepts)),
            "root_causes": root_causes,
            "mastered_concepts": list(set(mastered_concepts)),
        }

    def generate_quiz_for_concepts(self, concept_ids: List[str]) -> List[Dict]:
        questions = []
        for cid in concept_ids:
            node = self.graph_manager.graph.nodes.get(cid, {})
            cname = node.get("name", cid)
            desc = node.get("description", "")

            prompt = f"""Generate a multiple-choice diagnostic question to test a student's understanding of:
Concept: {cname}
Description: {desc}

Return strictly a JSON object with this format:
{{
  "question_id": "q_{cid}",
  "concept_id": "{cid}",
  "question_text": "Question text here?",
  "options": ["Option A", "Option B", "Option C", "Option D"],
  "correct_option_index": 0,
  "explanation": "Explanation of the correct answer."
}}
"""
            try:
                q_data = json.loads(
                    chat(
                        model=LLM_MODEL,
                        messages=[{"role": "user", "content": prompt}],
                        response_format={"type": "json_object"},
                    )
                )
                if "question_text" in q_data:
                    questions.append(q_data)
            except Exception as e:
                print(f"Error generating question for {cid}: {e}")

        return questions


# ==========================================
# 3. STREAMLIT UI APP
# ==========================================

st.set_page_config(page_title="LearnLoop Adaptive Platform", layout="wide")
st.title("🔄 LearnLoop: All-in-One Hybrid RAG–GraphRAG Adaptive Learning")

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

if "student_mastery" not in st.session_state:
    st.session_state.student_mastery = {}

# --- SIDEBAR STUDENT PROFILE ---
st.sidebar.header("Student Profile")
student_id = st.sidebar.text_input("Student ID", value="student_01")
api_key_input = st.sidebar.text_input("OpenRouter API Key", type="password", value=os.getenv("OPENROUTER_API_KEY", ""))
if api_key_input:
    os.environ["OPENROUTER_API_KEY"] = api_key_input

tab1, tab2, tab3 = st.tabs(
    ["📚 Course Ingestion & Graph", "💬 Adaptive Tutor", "📝 Knowledge Assessment"]
)

# --- TAB 1: INGESTION ---
with tab1:
    st.header("1. Ingest Course PDF Material")
    uploaded_file = st.file_uploader(
        "Upload textbook or lecture slides (PDF)", type=["pdf"]
    )

    if uploaded_file is not None:
        if st.button("Process PDF & Build Knowledge Graph"):
            with st.spinner("Extracting text, embedding chunks into ChromaDB, and building Graph via OpenRouter..."):
                temp_path = f"temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                chunks = st.session_state.ingestor.extract_text_from_pdf(temp_path)
                st.session_state.vector_mgr.add_chunks(chunks)

                for chunk in chunks[:5]:
                    extracted = st.session_state.ingestor.extract_concepts_and_prerequisites(chunk["text"])
                    for c in extracted:
                        if isinstance(c, dict) and "id" in c:
                            st.session_state.graph_mgr.add_concept(
                                concept_id=c["id"],
                                name=c.get("name", c["id"]),
                                description=c.get("description", ""),
                                prerequisites=c.get("prerequisites", [])
                            )

                os.remove(temp_path)
                st.success(f"Successfully processed {len(chunks)} chunks and updated Knowledge Graph!")

    st.subheader("2. Current Knowledge Graph View")
    if st.button("Show Graph Structure"):
        data = st.session_state.graph_mgr.get_graph_data()
        st.json(data)

# --- TAB 2: ADAPTIVE TUTOR ---
with tab2:
    st.header("Ask LearnLoop Tutor")
    query_text = st.text_area(
        "What concept or topic are you struggling with?",
        value="Explain Gradient Descent and backpropagation.",
    )

    if st.button("Get Hybrid Explanation"):
        with st.spinner("Analyzing semantic text and prerequisite root causes via OpenRouter..."):
            user_scores = st.session_state.student_mastery.get(student_id, {})
            weak_concepts = [cid for cid, score in user_scores.items() if score < 0.6]

            explanation = st.session_state.hybrid_engine.generate_remedial_explanation(query_text, weak_concepts)
            st.markdown("### Adaptive Response")
            st.write(explanation)
            if weak_concepts:
                st.warning(f"Tailored for your tracked weak concepts: {weak_concepts}")

# --- TAB 3: ASSESSMENT ---
with tab3:
    st.header("Adaptive Diagnostic Quiz")
    concept_to_test = st.text_input(
        "Enter Concept ID to test", value="mapreduce"
    )

    if st.button("Generate Diagnostic Quiz"):
        with st.spinner("Generating diagnostic question via OpenRouter..."):
            questions = st.session_state.assessment_engine.generate_quiz_for_concepts([concept_to_test])
            if questions:
                st.session_state["current_quiz"] = questions
            else:
                st.error("No questions generated. Check concept ID or API key.")

    if "current_quiz" in st.session_state and st.session_state["current_quiz"]:
        q = st.session_state["current_quiz"][0]
        with st.form("quiz_form"):
            st.write(f"**{q['question_text']}**")
            choice = st.radio("Select option:", q["options"])
            selected_idx = q["options"].index(choice)

            submitted = st.form_submit_button("Submit Answer")
            if submitted:
                sub = {
                    "question_id": q["question_id"],
                    "concept_id": q["concept_id"],
                    "selected_option_index": selected_idx,
                    "correct_option_index": q["correct_option_index"],
                }
                eval_res = st.session_state.assessment_engine.evaluate_submissions(student_id, [sub])
                st.session_state.student_mastery = eval_res["mastery_scores"]

                new_score = eval_res["mastery_scores"].get(q["concept_id"], 0.5)
                st.success(f"Submitted! Your updated mastery score for {q['concept_id']}: {new_score}")
                
                if new_score < 0.6:
                    st.error(f"Concept marked weak (<0.6). Root causes evaluated: {eval_res['root_causes']}")
                else:
                    st.balloons()
