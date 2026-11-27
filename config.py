import os
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "meta-llama/llama-3.1-8b-instruct")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "local-hash")

CHROMADB_DIR = os.getenv("CHROMADB_DIR", "./chroma_db")
COLLECTION_NAME = "learnloop_course_material"
GRAPH_FILE = "knowledge_graph.json"