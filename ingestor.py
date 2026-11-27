import fitz  # PyMuPDF
import json
from typing import List, Dict
from config import LLM_MODEL
from openrouter import chat


class PDFIngestor:
    def __init__(self):
        pass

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
            print(f"Error calling Ollama for concept extraction: {e}")
            return []
