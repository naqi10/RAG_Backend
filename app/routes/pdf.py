# import os
# from fastapi import APIRouter, UploadFile, File, HTTPException

# from ..utils.helpers import save_upload_file
# from ..services.loader import process_and_index
# from ..utils.config import PDF_DIR
# from ..utils.logger import logger

# router = APIRouter()

# @router.post("/upload")
# async def upload_pdf(file: UploadFile = File(...)):
#     """Upload a PDF and index it (chunks -> vectordb)."""
#     if not file.filename.lower().endswith(".pdf"):
#         raise HTTPException(status_code=400, detail="Only PDF files are supported.")
#     dest = os.path.join(PDF_DIR, file.filename)
#     await save_upload_file(file, dest)
#     added = process_and_index(dest)
#     return {"message": f"{file.filename} processed", "chunks_added": added}


import os
import traceback
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from ..utils.helpers import save_upload_file
from ..services.loader import process_and_index
from ..utils.config import PDF_DIR
from ..utils.logger import logger

from langchain_community.document_loaders import PyMuPDFLoader, PDFPlumberLoader

router = APIRouter()

@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF and index it (smart chunking + embeddings).
    Handles complex layouts, headings, code, tables, and diagrams text.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save uploaded file
    dest = os.path.join(PDF_DIR, file.filename)
    await save_upload_file(file, dest)

    try:
        # -------------------------
        # 🧠 STEP 1: Extract text smartly
        # -------------------------
        try:
            loader = PyMuPDFLoader(dest)  # Fast + layout-aware
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages using PyMuPDFLoader.")
        except Exception as e:
            logger.warning(f"PyMuPDF failed: {e}. Falling back to PDFPlumberLoader.")
            loader = PDFPlumberLoader(dest)
            documents = loader.load()

        # -------------------------
        # 🧩 STEP 2: Preprocess text for better context
        # -------------------------
        cleaned_docs = []
        for doc in documents:
            text = doc.page_content
            # Remove excessive whitespace
            text = " ".join(text.split())

            # Smart preservation of structure
            text = text.replace("###", "\n\n### ").replace("```", "\n```")
            text = text.replace("Table", "\nTable").replace("Figure", "\nFigure")

            # Keep structured sections like code/definition
            cleaned_docs.append({
                "page_content": text,
                "metadata": doc.metadata
            })

        logger.info(f"Preprocessed {len(cleaned_docs)} pages successfully.")

        # -------------------------
        # 🧠 STEP 3: Index chunks (your RAG step)
        # -------------------------
        added_chunks = process_and_index(dest, cleaned_docs)

        return JSONResponse({
            "message": f"✅ {file.filename} processed successfully!",
            "chunks_added": added_chunks,
            "pages": len(cleaned_docs)
        })

    except Exception as e:
        logger.error(f"Error processing PDF: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Error processing {file.filename}: {str(e)}")
