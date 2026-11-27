from pydantic import BaseModel
from typing import List, Optional, Dict

class ConceptNode(BaseModel):
    id: str
    name: str
    description: str
    prerequisites: List[str] = []

class DocumentChunk(BaseModel):
    chunk_id: str
    text: str
    page: int
    concepts: List[str] = []

class QuizQuestion(BaseModel):
    question_id: str
    concept_id: str
    question_text: str
    options: List[str]
    correct_option_index: int
    explanation: str

class QuizSubmission(BaseModel):
    question_id: str
    concept_id: str
    selected_option_index: int
    correct_option_index: int

class StudentEvaluationRequest(BaseModel):
    student_id: str
    submissions: List[QuizSubmission]

class QueryRequest(BaseModel):
    student_id: str
    query_text: str
    current_concept_id: Optional[str] = None
