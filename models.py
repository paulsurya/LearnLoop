import ollama

# num_ctx is the effective context window sent to Ollama.
# On low-RAM machines (e.g. 4-8 GB) a large num_ctx fails to allocate the
# KV cache. 8192 is a safe default; raise it only if your hardware allows.
DEFAULT_NUM_CTX = 8192

MODELS = [
    {"name": "gemma4:e4b", "label": "Gemma 4 (8B)", "max_ctx": 131072},
    {"name": "phi4-mini:3.8b", "label": "Phi-4 Mini (3.8B)", "max_ctx": 131072},
    {"name": "qwen3:4b", "label": "Qwen 3 (4B)", "max_ctx": 262144},
    {"name": "llama3.2:3b", "label": "Llama 3.2 (3B)", "max_ctx": 131072},
]

MODEL_BY_NAME = {m["name"]: m for m in MODELS}


def generate_quiz(model_name, prompt, num_ctx):
    response = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are a quiz generator."},
            {"role": "user", "content": prompt},
        ],
        format="json",
        options={"num_ctx": num_ctx},
    )
    return response["message"]["content"]
