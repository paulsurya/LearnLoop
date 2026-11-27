import json
import traceback
from typing import List, Dict, Any

import google.generativeai as genai


class AssessmentEngine:
    """Manages student mastery tracking and diagnostic quiz generation.

    Uses Gemini API for question generation and maintains per-student
    mastery scores. All errors are caught gracefully so the UI never
    crashes.
    """

    def __init__(self, graph_manager):
        self.graph_manager = graph_manager
        self.student_mastery: Dict[str, Dict[str, float]] = {}

    def evaluate_submissions(self, student_id: str, submissions: List[Dict]) -> Dict:
        """Evaluate quiz submissions and update mastery scores.

        Uses a weighted average: new_score = old * 0.7 + (1 if correct else 0) * 0.3.
        Scores below 0.6 are flagged as weak.
        """
        try:
            if student_id not in self.student_mastery:
                self.student_mastery[student_id] = {}

            weak_concepts = []
            mastered_concepts = []

            for sub in submissions:
                # Safe access with defaults
                is_correct = (
                    sub.get("selected_option_index", -1)
                    == sub.get("correct_option_index", -1)
                )
                curr_score = self.student_mastery[student_id].get(
                    sub.get("concept_id", ""), 0.5
                )
                new_score = curr_score * 0.7 + (1.0 if is_correct else 0.0) * 0.3
                self.student_mastery[student_id][sub.get("concept_id", "")] = round(new_score, 2)

                if new_score < 0.6:
                    weak_concepts.append(sub.get("concept_id", ""))
                else:
                    mastered_concepts.append(sub.get("concept_id", ""))

            root_causes = (
                self.graph_manager.get_root_causes(weak_concepts)
                if weak_concepts
                else []
            )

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
        """Generate diagnostic multiple-choice questions for given concepts.

        Each question is a dict with: question_id, concept_id, question_text,
        options [A-D], correct_option_index, explanation.
        """
        try:
            questions = []
            for cid in concept_ids:
                try:
                    node = self.graph_manager.graph.nodes.get(cid, {})
                    cname = node.get("name", cid)
                    desc = node.get("description", "")

                    model = genai.GenerativeModel("gemini-1.5-flash")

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
                    raw = response.text if hasattr(response, "text") else ""

                    # Strip code fences if present
                    if raw.startswith("```"):
                        try:
                            first = raw.index("```")
                            last = raw.rindex("```")
                            raw = raw[first + 3:last].strip()
                        except ValueError:
                            pass

                    try:
                        q_data = json.loads(raw)
                        # Validate all required keys exist
                        required = [
                            "question_id",
                            "concept_id",
                            "question_text",
                            "options",
                            "correct_option_index",
                            "explanation",
                        ]
                        if all(k in q_data for k in required):
                            questions.append(q_data)
                    except json.JSONDecodeError:
                        # Skip this concept; don't crash
                        continue
                except Exception:
                    continue

            return questions
        except Exception as e:
            st.error(f"Quiz generation error: {e}")
            return []