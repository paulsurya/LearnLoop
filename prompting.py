import json

QUIZ_SYSTEM = (
    "You are a quiz generator for a study aid. Given a document, produce "
    "quiz questions to help a learner understand it."
)

USER_TEMPLATE = """\
From the document(s) below, generate exactly {n_questions} quiz questions at {difficulty} difficulty.

For each question include:
- "type": "mcq" or "short"
- "question": the question text
- "options": only for mcq, a list of 4 answer choices
- "answer": the correct answer (letter for mcq, text for short)
- "explanation": a short explanation of the answer

Respond with ONLY a JSON object in this exact shape:
{{"questions": [
  {{
    "type": "mcq",
    "question": "...",
    "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
    "answer": "A",
    "explanation": "..."
  }},
  {{
    "type": "short",
    "question": "...",
    "answer": "...",
    "explanation": "..."
  }}
]}}

DOCUMENT:
{document}


"""


def build_user_prompt(document, n_questions, difficulty):
    return USER_TEMPLATE.format(
        n_questions=n_questions, difficulty=difficulty, document=document
    )


def parse_quiz(raw):
    if not raw:
        raise ValueError("empty model response")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        text = raw.strip()
        # try to find the JSON array/object if the model wrapped it in code fences
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("no JSON found in response")
        data = json.loads(text[start:end + 1])
    questions = data.get("questions", [])
    if not isinstance(questions, list):
        raise ValueError("response has no questions list")
    return questions
