import os

os.environ["ANONYMIZED_TELEMETRY"] = "False"

import streamlit as st
import fitz  # PyMuPDF
import chromadb
import networkx as nx
import json
from typing import List, Dict, Set
from openrouter import chat
from learnloop_project_files.vector_store import embed_text

# --- CONFIGURATION ---
from config import LLM_MODEL, CHROMADB_DIR, COLLECTION_NAME, GRAPH_FILE

st.set_page_config(page_title="LearnLoop Adaptive Platform", layout="wide")
st.title("🔄 LearnLoop: All-in-One Hybrid RAG–GraphRAG Adaptive Learning")

# --- BACKEND MANAGERS (Initialized in Session State) ---

if "vector_client" not in st.session_state:
    st.session_state.vector_client = chromadb.PersistentClient(path=CHROMADB_DIR)
    st.session_state.collection = (
        st.session_state.vector_client.get_or_create_collection(name=COLLECTION_NAME)
    )

if "graph" not in st.session_state:
    if os.path.exists(GRAPH_FILE):
        try:
            with open(GRAPH_FILE, "r") as f:
                st.session_state.graph = nx.node_link_graph(json.load(f))
        except:
            st.session_state.graph = nx.DiGraph()
    else:
        st.session_state.graph = nx.DiGraph()

if "student_mastery" not in st.session_state:
    st.session_state.student_mastery = {}


# --- HELPER FUNCTIONS ---


def get_embedding(text: str) -> List[float]:
    return embed_text(text)


def get_root_causes(weak_ids: List[str]) -> List[str]:
    root_causes: Set[str] = set()
    for cid in weak_ids:
        if not st.session_state.graph.has_node(cid):
            continue
        ancestors = nx.ancestors(st.session_state.graph, cid)
        if ancestors:
            root_causes.update(ancestors)
        else:
            root_causes.add(cid)
    return list(root_causes)


# --- SIDEBAR STUDENT PROFILE ---
st.sidebar.header("Student Profile")
student_id = st.sidebar.text_input("Student ID", value="student_01")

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
            with st.spinner(
                "Extracting text, embedding chunks into ChromaDB, and building Graph..."
            ):
                # Save temp file
                temp_path = f"temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # Extract text with PyMuPDF
                doc = fitz.open(temp_path)
                chunks = []
                for page_num in range(len(doc)):
                    text = doc[page_num].get_text("text").strip()
                    if text:
                        chunks.append({"page": page_num + 1, "text": text})

                os.remove(temp_path)

                # Add to ChromaDB
                documents = [c["text"] for c in chunks]
                metadatas = [{"page": c["page"]} for c in chunks]
                ids = [f"chunk_p{c['page']}_{idx}" for idx, c in enumerate(chunks)]
                embeddings = [get_embedding(text) for text in documents]

                st.session_state.collection.upsert(
                    documents=documents,
                    embeddings=embeddings,
                    metadatas=metadatas,
                    ids=ids,
                )

                # Extract concepts using LLM on sample chunks
                for chunk in chunks[:5]:
                    prompt = f"""Extract key academic concepts and their prerequisite relationships from the text below.
Return strictly a JSON list of objects:
[
  {{"id": "concept_short_id", "name": "Concept Name", "description": "Brief description", "prerequisites": ["prerequisite_concept_id"]}}
]
Text:
{chunk["text"][:2000]}"""
                    try:
                        res = chat(
                            model=LLM_MODEL,
                            messages=[{"role": "user", "content": prompt}],
                            response_format={"type": "json_object"},
                        )
                        concepts = json.loads(res)
                        if isinstance(concepts, list):
                            for c in concepts:
                                cid = c.get("id")
                                if cid:
                                    st.session_state.graph.add_node(
                                        cid,
                                        name=c.get("name", cid),
                                        description=c.get("description", ""),
                                    )
                                    for p in c.get("prerequisites", []):
                                        if not st.session_state.graph.has_node(p):
                                            st.session_state.graph.add_node(
                                                p, name=p, description=""
                                            )
                                        st.session_state.graph.add_edge(p, cid)
                    except Exception as e:
                        pass

                # Save graph state
                with open(GRAPH_FILE, "w") as f:
                    json.dump(nx.node_link_data(st.session_state.graph), f)

                st.success(
                    f"Successfully processed {len(chunks)} chunks and updated Knowledge Graph!"
                )

    st.subheader("2. Current Knowledge Graph View")
    if st.button("Show Graph Structure"):
        nodes = [
            {"id": n, "label": st.session_state.graph.nodes[n].get("name", n)}
            for n in st.session_state.graph.nodes()
        ]
        edges = [{"source": u, "target": v} for u, v in st.session_state.graph.edges()]
        st.json({"nodes": nodes, "edges": edges})

# --- TAB 2: ADAPTIVE TUTOR ---
with tab2:
    st.header("Ask LearnLoop Tutor")
    query_text = st.text_area(
        "What concept or topic are you struggling with?",
        value="Explain Gradient Descent and backpropagation.",
    )

    if st.button("Get Hybrid Explanation"):
        with st.spinner("Analyzing semantic text and prerequisite root causes..."):
            # 1. Semantic search
            query_emb = get_embedding(query_text)
            results = st.session_state.collection.query(
                query_embeddings=[query_emb], n_results=3
            )
            semantic_context = "\n---\n".join(results.get("documents", [[]])[0])

            # 2. Get student weak concepts
            user_scores = st.session_state.student_mastery.get(student_id, {})
            weak_concepts = [cid for cid, score in user_scores.items() if score < 0.6]
            root_causes = get_root_causes(weak_concepts)

            prereq_info = []
            for cid in root_causes:
                node = st.session_state.graph.nodes.get(cid, {})
                prereq_info.append(
                    f"Concept: {node.get('name', cid)}\nDescription: {node.get('description', '')}"
                )
            graph_context = "\n\n".join(prereq_info)

            # 3. LLM Synthesis
            prompt = f"""You are LearnLoop, an adaptive learning assistant.
Synthesize the textbook excerpts and prerequisite context to help the student. Highlight missing foundational concepts.

--- SEMANTIC TEXTBOOK EXCERPTS ---
{semantic_context}

--- KNOWLEDGE GRAPH & PREREQUISITE CONTEXT ---
{graph_context}

--- STUDENT QUESTION ---
{query_text}"""

            response = chat(
                model=LLM_MODEL, messages=[{"role": "user", "content": prompt}]
            )
            st.markdown("### Adaptive Response")
            st.write(response)
            if weak_concepts:
                st.warning(f"Tailored for your tracked weak concepts: {weak_concepts}")

# --- TAB 3: ASSESSMENT ---
with tab3:
    st.header("Adaptive Diagnostic Quiz")
    concept_to_test = st.text_input(
        "Enter Concept ID to test", value="gradient_descent"
    )

    if st.button("Generate Diagnostic Quiz"):
        node = st.session_state.graph.nodes.get(concept_to_test, {})
        prompt = f"""Generate a multiple-choice diagnostic question for:
Concept: {node.get("name", concept_to_test)}
Description: {node.get("description", "")}

Return strictly a JSON object:
{{
  "question_id": "q_{concept_to_test}",
  "concept_id": "{concept_to_test}",
  "question_text": "Question text?",
  "options": ["A", "B", "C", "D"],
  "correct_option_index": 0,
  "explanation": "Why."
}}"""
        try:
            response = chat(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            st.session_state["current_quiz"] = [json.loads(response)]
        except Exception as e:
            st.error(f"Failed to generate quiz: {e}")

    if "current_quiz" in st.session_state and st.session_state["current_quiz"]:
        q = st.session_state["current_quiz"][0]
        with st.form("quiz_form"):
            st.write(f"**{q['question_text']}**")
            choice = st.radio("Select option:", q["options"])
            selected_idx = q["options"].index(choice)

            submitted = st.form_submit_button("Submit Answer")
            if submitted:
                is_correct = selected_idx == q["correct_option_index"]

                if student_id not in st.session_state.student_mastery:
                    st.session_state.student_mastery[student_id] = {}

                curr = st.session_state.student_mastery[student_id].get(
                    q["concept_id"], 0.5
                )
                new_score = round(curr * 0.7 + (1.0 if is_correct else 0.0) * 0.3, 2)
                st.session_state.student_mastery[student_id][q["concept_id"]] = (
                    new_score
                )

                st.success(
                    f"Submitted! Your updated mastery score for {q['concept_id']}: {new_score}"
                )
                if new_score < 0.6:
                    st.error(
                        f"Concept marked weak (<0.6). Root causes evaluated: {get_root_causes([q['concept_id']])}"
                    )
                else:
                    st.balloons()
