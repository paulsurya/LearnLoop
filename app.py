import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

from models import DEFAULT_NUM_CTX, MODELS, generate_quiz
from prompting import build_user_prompt, parse_quiz
from quiz import chunk_text, extract_text

st.set_page_config(page_title="LearnLoop", page_icon="📚")
st.title("LearnLoop")
st.caption("Compare your local Ollama models on PDF quiz generation.")

st.sidebar.header("Setup")

uploaded = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])
model_names = [m["name"] for m in MODELS]
selected = st.sidebar.multiselect(
    "Models", options=model_names, default=model_names
)
n_questions = st.sidebar.slider("Number of questions", 3, 15, 5)
difficulty = st.sidebar.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
num_ctx = st.sidebar.slider(
    "Context window (num_ctx)",
    min_value=2048,
    max_value=32768,
    value=DEFAULT_NUM_CTX,
    step=2048,
    help="Effective context sent to the model. Keep low on limited RAM.",
)
generate = st.sidebar.button("Generate quiz", type="primary", use_container_width=True)

if "results" not in st.session_state:
    st.session_state.results = {}

if not uploaded:
    st.info("Upload a PDF and pick your models to get started.")
    st.stop()

if generate:
    with st.spinner("Extracting text..."):
        pdf_bytes = uploaded.getvalue()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        full_text = extract_text(tmp_path)
    # chunk size (tokens) must fit inside the context window with headroom
    chunk_size = max(512, int(num_ctx * 0.6))
    chunks = chunk_text(full_text, chunk_size=chunk_size)

    document = "\n\n".join(chunks)
    prompt = build_user_prompt(document, n_questions, difficulty)

    st.sidebar.markdown(
        f"**Extracted:** ~{len(full_text):,} chars -> **{len(chunks)}** chunk(s)"
    )

    def run_one(model_name):
        t0 = time.time()
        try:
            raw = generate_quiz(model_name, prompt, num_ctx)
            questions = parse_quiz(raw)
            elapsed = time.time() - t0
            return {
                "status": "ok",
                "questions": questions,
                "time": elapsed,
                "raw": raw,
            }
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "error": str(exc), "time": time.time() - t0}

    results = {}
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        futures = {pool.submit(run_one, name): name for name in selected}
        for fut in futures:
            name = futures[fut]
            results[name] = fut.result()

    st.session_state.results = results

if st.session_state.results:
    for m in MODELS:
        name = m["name"]
        if name not in st.session_state.results:
            continue
        res = st.session_state.results[name]
        label = f"{m['label']} · {name}"
        if res["status"] == "error":
            with st.expander(f"❌ {label} — error"):
                st.error(res["error"])
            continue
        qs = res["questions"]
        with st.expander(f"✅ {label} — {len(qs)} questions ({res['time']:.1f}s)"):
            for i, q in enumerate(qs, 1):
                st.markdown(f"**Q{i}.** {q.get('question', '')}")
                if q.get("type") == "mcq":
                    for opt in (q.get("options") or []):
                        st.markdown(f"- {opt}")
                st.markdown(f"*Answer:* {q.get('answer', '')}")
                if q.get("explanation"):
                    st.markdown(f"<small>Why: {q['explanation']}</small>", unsafe_allow_html=True)
                st.divider()
