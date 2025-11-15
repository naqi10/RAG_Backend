from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import pdf, rag
from dotenv import load_dotenv
from .utils.logger import logger

app = FastAPI(title="RAG Groq Backend")

app.include_router(pdf.router, prefix="/pdf", tags=["pdf"])
app.include_router(rag.router, prefix="/rag", tags=["rag"])



# Load .env variables
load_dotenv()

logger.info("Environment variables loaded successfully.")

# allow local frontend (change origin as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
