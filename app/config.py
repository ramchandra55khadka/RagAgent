import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# === API Keys ===
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("❌ Missing required GOOGLE_API_KEY. Please set it in your .env file.")

LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")

# === LangChain Settings ===
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "EchoAIBot_RAG_v4")
LANGCHAIN_ENDPOINT = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")

# === Paths ===
VECTOR_DB_PATH = Path(os.getenv("VECTOR_DB_PATH", "./data/chroma_db"))
PDF_DATA_PATH = Path(os.getenv("PDF_DATA_PATH", "./data"))

# === Chunking ===
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# === Logging ===
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_PATH = Path(os.getenv("LOG_PATH", "./logs/rag_chatbot.log"))
ERROR_LOG_PATH = Path(os.getenv("ERROR_LOG_PATH", "./logs/rag_chatbot_error.log"))
