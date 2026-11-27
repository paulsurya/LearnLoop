import json
from typing import List, Dict
from models import QuizSubmission
from graph_manager import KnowledgeGraphManager
from config import LLM_MODEL
from openrouter import chat


class AssessmentEngine:
    def __init__(self, graph_manager: KnowledgeGraphManager):
        self.graph_manager = graph_manager
        self.student_mastery: Dict[str, Dict[str, float]] = {}

    def evaluate_submissions(
        self, student_id: str, submissions: List[QuizSubmission]
    ) -> Dict:
        if student_id not in self.student_mastery:
            self.student_mastery[student_id] = {}

        weak_concepts = []
        mastered_concepts = []

        for sub in submissions:
            is_correct = sub.selected_option_index == sub.correct_option_index
            curr_score = self.student_mastery[student_id].get(sub.concept_id, 0.5)
            new_score = curr_score * 0.7 + (1.0 if is_correct else 0.0) * 0.3
            self.student_mastery[student_id][sub.concept_id] = round(new_score, 2)

            if new_score < 0.6:
                weak_concepts.append(sub.concept_id)
            else:
                mastered_concepts.append(sub.concept_id)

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
