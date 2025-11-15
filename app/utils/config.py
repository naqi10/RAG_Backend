import os
from pathlib import Path
from dotenv import load_dotenv

# assume .env is at backend/.env
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

PDF_DIR = os.getenv("PDF_DIR", str(ROOT / "data" / "pdfs"))
VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", str(ROOT / "data" / "vector_store"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

# ensure directories exist
os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(VECTORSTORE_DIR, exist_ok=True)
