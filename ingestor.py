import json
import traceback
from typing import List, Dict, Any

import fitz  # PyMuPDF


class PDFIngestor:
    """Extract text and concepts from PDF course materials.

    Handles image-based PDFs gracefully and returns empty lists
    rather than crashing when extraction fails.
    """

    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        """Extract text chunks from a PDF, page by page.

        Returns:
            List of dicts with "page" and "text" keys. Returns []
            if the PDF cannot be opened or has no extractable text.
        """
        try:
            doc = fitz.open(pdf_path)
            chunks = []
            for page_num in range(len(doc)):
                try:
                    page = doc[page_num]
                    text = page.get_text("text").strip()
                    if text:
                        chunks.append({"page": page_num + 1, "text": text})
                except Exception:
                    # Skip pages that can't be read
                    continue
            doc.close()
            return chunks
        except Exception as e:
            st.error(f"PDF extraction error: {e}")
            return []

    def extract_concepts_and_prerequisites(self, text_chunk: str) -> List[Dict]:
        """Extract concepts and prerequisite relationships from text.

        Uses Gemini API via google.generativeai. Returns an empty list
        if the API call fails or the response is malformed, rather than
        raising an exception.
        """
        try:
            import google.generativeai as genai

            # Use flash model for speed/cost in extraction tasks
            model = genai.GenerativeModel("gemini-1.5-flash")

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
                try:
                    first = raw.index("```")
                    last = raw.rindex("```")
                    raw = raw[first + 3:last].strip()
                except ValueError:
                    pass

            # Parse JSON list
            try:
                concepts = json.loads(raw)
                if isinstance(concepts, list) and len(concepts) > 0:
                    valid = []
                    for c in concepts:
                        if isinstance(c, dict) and "id" in c:
                            valid.append(
                                {
                                    "id": c.get("id"),
                                    "name": c.get("name", c.get("id", "")),
                                    "description": c.get("description", ""),
                                    "prerequisites": c.get("prerequisites", []),
                                }
                            )
                    return valid if valid else []
            except json.JSONDecodeError:
                pass

            # If we got a dict with "concepts" key, recurse
            if isinstance(concepts, dict) and "concepts" in concepts:
                return self.extract_concepts_and_prerequisites(json.dumps(concepts["concepts"]))

            return []
        except Exception as e:
            # Never crash the app; just log and return empty
            st.warning(f"Concept extraction failed: {e}")
            return []