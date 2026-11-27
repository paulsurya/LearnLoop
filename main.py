from fastapi import FastAPI, UploadFile, File, HTTPException
import shutil
import os
from models import QueryRequest, StudentEvaluationRequest
from ingestor import PDFIngestor
from graph_manager import KnowledgeGraphManager
from vector_store import VectorStoreManager
from hybrid_engine import HybridRAGGraphRAG
from assessment import AssessmentEngine

app = FastAPI(title="LearnLoop API", version="1.0.0")

graph_mgr = KnowledgeGraphManager()
vector_mgr = VectorStoreManager()
ingestor = PDFIngestor()
hybrid_engine = HybridRAGGraphRAG(vector_mgr, graph_mgr)
assessment_engine = AssessmentEngine(graph_mgr)

@app.post("/ingest")
async def ingest_pdf(file: UploadFile = File(...)):
    temp_path = f"temp_{file.filename}"
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        chunks = ingestor.extract_text_from_pdf(temp_path)
        vector_mgr.add_chunks(chunks)

        for chunk in chunks[:5]:
            extracted = ingestor.extract_concepts_and_prerequisites(chunk["text"])
            for c in extracted:
                if isinstance(c, dict) and "id" in c:
                    graph_mgr.add_concept(
                        concept_id=c["id"],
                        name=c.get("name", c["id"]),
                        description=c.get("description", ""),
                        prerequisites=c.get("prerequisites", [])
                    )

        os.remove(temp_path)
        return {"status": "success", "processed_chunks": len(chunks)}
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/graph")
async def get_graph():
    return graph_mgr.get_graph_data()

@app.post("/query")
async def process_query(req: QueryRequest):
    weak_concepts = []
    if req.student_id in assessment_engine.student_mastery:
        scores = assessment_engine.student_mastery[req.student_id]
        weak_concepts = [cid for cid, score in scores.items() if score < 0.6]

    explanation = hybrid_engine.generate_remedial_explanation(req.query_text, weak_concepts)
    return {"response": explanation, "tracked_weak_concepts": weak_concepts}

@app.post("/evaluate")
async def evaluate_quiz(req: StudentEvaluationRequest):
    res = assessment_engine.evaluate_submissions(req.student_id, req.submissions)
    return res

@app.get("/quiz/{concept_id}")
async def get_quiz(concept_id: str):
    questions = assessment_engine.generate_quiz_for_concepts([concept_id])
    return {"questions": questions}
