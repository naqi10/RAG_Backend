import json
import re
from typing import Optional, List, Dict, Any, Tuple
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate

# from langchain.prompts import PromptTemplate

from ..services.intent import detect_intent
from ..services.llm import get_llm
from ..services.vectordb import vectorstore
from ..services.memory import memory
from ..services.prompt import (
    build_qa_prompt,
    build_summarize_prompt,
    build_json_prompt,
    build_exam_prompt,
    build_flashcard_prompt,
    SYSTEM_INSTRUCTIONS,
)
from ..utils.logger import logger

router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    k: Optional[int] = 4
    session_id: Optional[str] = None


class FlashcardRequest(BaseModel):
    query: str
    k: Optional[int] = 4
    session_id: Optional[str] = None
    n_cards: Optional[int] = 10


def _filter_docs_by_session(docs: List[Any], session_id: Optional[str]) -> List[Any]:
    """
    If session_id present, return only docs whose metadata.session_id == session_id.
    If that yields zero docs, return empty list (caller may fallback to global docs).
    If session_id is None, return original docs.
    """
    if not session_id:
        return docs
    filtered = []
    for d in docs:
        md = getattr(d, "metadata", {}) or {}
        if md.get("session_id") == session_id or md.get("source_session") == session_id:
            filtered.append(d)
    return filtered


def _resolve_page(metadata: Dict[str, Any]) -> Optional[int]:
    page_candidates = [
        metadata.get("page"),
        metadata.get("page_number"),
        metadata.get("page_index"),
    ]
    for candidate in page_candidates:
        if candidate is None:
            continue
        try:
            candidate_int = int(candidate)
        except (TypeError, ValueError):
            continue
        if candidate_int < 0:
            return None
        return candidate_int + 1 if candidate_int == 0 else candidate_int
    return None


def _prepare_flashcard_prompt_template() -> PromptTemplate:
    template_body = """
{system_instructions}

You are assisting a student by turning retrieved document excerpts into flashcards.

Chat History:
{chat_history}

User Query:
{input}

Context:
{context}

Task:
Create {n_cards} concise flashcards. Each flashcard must include:
- question: a single sentence question or prompt
- answer: a concise answer grounded strictly in the context
- source: the supporting document name and, if available, the page number

Return strictly as a JSON array of objects using the keys 'question', 'answer', and 'source'.
Do not include any commentary outside the JSON array.
"""

    base_prompt = PromptTemplate(
        input_variables=["context", "input", "chat_history", "n_cards", "system_instructions"],
        template=template_body,
    )
    return base_prompt.partial(system_instructions=SYSTEM_INSTRUCTIONS)


def _deduplicate_sources(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: set[Tuple[str, Optional[int]]] = set()
    unique_sources: List[Dict[str, Any]] = []
    for chunk in chunks:
        key = (chunk.get("source") or "unknown", chunk.get("page"))
        if key in seen:
            continue
        seen.add(key)
        unique_sources.append({"source": key[0], "page": key[1]})
    return unique_sources


def _parse_flashcards_output(raw_text: str) -> List[Dict[str, Any]]:
    if not raw_text:
        return []

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", cleaned)
        if not match:
            raise
        payload = json.loads(match.group(0))

    if isinstance(payload, dict):
        payload = payload.get("flashcards") or payload.get("cards") or payload.get("data")

    if not isinstance(payload, list):
        raise ValueError("Flashcard payload is not a list.")

    normalized: List[Dict[str, Any]] = []
    for card in payload:
        if not isinstance(card, dict):
            continue
        question = card.get("question") or card.get("front") or card.get("prompt") or ""
        answer = card.get("answer") or card.get("back") or card.get("response") or ""
        source_info = card.get("source") or card.get("reference") or {}
        if isinstance(source_info, str):
            source_info = {"source": source_info, "page": None}
        elif not isinstance(source_info, dict):
            source_info = {"source": "unknown", "page": None}
        normalized.append(
            {
                "question": question.strip(),
                "answer": answer.strip(),
                "source": {
                    "source": source_info.get("source", "unknown"),
                    "page": source_info.get("page"),
                },
            }
        )
    return [card for card in normalized if card["question"] and card["answer"]]


def _tokenize_text(text: str) -> set:
    tokens = re.findall(r"\w+", text.lower())
    return set(tokens)


def _score_chunk_for_flashcard(card_text: str, chunk_text: str) -> float:
    if not card_text or not chunk_text:
        return 0.0
    card_tokens = _tokenize_text(card_text)
    if not card_tokens:
        return 0.0
    chunk_tokens = _tokenize_text(chunk_text)
    if not chunk_tokens:
        return 0.0
    overlap = card_tokens.intersection(chunk_tokens)
    if not overlap:
        return 0.0
    return len(overlap) / len(card_tokens)


def _assign_sources_to_flashcards(flashcards: List[Dict[str, Any]], chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not flashcards or not chunks:
        return flashcards

    for card in flashcards:
        best_chunk: Optional[Dict[str, Any]] = None
        best_score = 0.0
        combined_text = f"{card.get('question', '')} {card.get('answer', '')}".strip()

        for chunk in chunks:
            score = _score_chunk_for_flashcard(combined_text, chunk.get("text", ""))
            if score > best_score:
                best_score = score
                best_chunk = chunk

        if best_chunk is None and chunks:
            best_chunk = chunks[0]

        chapter = best_chunk.get("chapter") if best_chunk else None
        source_name = chapter or (best_chunk.get("source") if best_chunk else "unknown")
        page_number = best_chunk.get("page") if best_chunk else None

        existing_source = card.get("source") if isinstance(card.get("source"), dict) else {}
        card["source"] = {
            "source": source_name or existing_source.get("source", "unknown"),
            "page": page_number if page_number is not None else existing_source.get("page"),
        }

    return flashcards


@router.post("/flashcards")
def generate_flashcards(req: FlashcardRequest):
    if vectorstore.store is None:
        logger.warning("Flashcards requested but vectorstore is empty.")
        raise HTTPException(
            status_code=400,
            detail="No documents indexed. Upload PDFs first (/pdf/upload).",
        )

    n_cards = req.n_cards if req.n_cards and req.n_cards > 0 else 10
    retriever = vectorstore.as_retriever()
    retriever.search_kwargs["k"] = req.k or 4
    llm = get_llm()

    session_id = req.session_id
    raw_history = memory.get_formatted_history(session_id) if session_id else ""
    chat_history_text = raw_history or "No prior chat history."

    similar_past = memory.search_semantic_memory(session_id, req.query) if session_id else []
    if similar_past:
        chat_history_text += "\n\n[Related Past Conversations]\n" + "\n".join(similar_past)

    # Retrieve relevant documents
    try:
        docs = retriever.invoke(req.query)
    except Exception as exc:
        logger.exception("Retriever invocation failed")
        raise HTTPException(status_code=500, detail=f"Retriever failed: {exc}")

    if not docs:
        logger.warning("No documents found for flashcard query.")
        raise HTTPException(
            status_code=404,
            detail="No relevant content found in the indexed documents.",
        )

    session_docs = _filter_docs_by_session(docs, session_id)
    used_docs = session_docs if session_docs else docs

    # Prepare chunks
    chunks: list[dict] = []
    for doc in used_docs:
        metadata = getattr(doc, "metadata", {}) or {}
        chunks.append(
            {
                "text": getattr(doc, "page_content", ""),
                "source": metadata.get("source", "unknown"),
                "chapter": metadata.get("chapter") or metadata.get("section"),
                "page": _resolve_page(metadata),
            }
        )

    if not chunks:
        raise HTTPException(status_code=500, detail="Unable to prepare document chunks.")

    # -------------------------------
    # 🔹 Flashcard Generation
    # -------------------------------
    flashcard_prompt = _prepare_flashcard_prompt_template()
    try:
        combine_docs_chain = create_stuff_documents_chain(
            llm=llm,
            prompt=flashcard_prompt,
            document_variable_name="context",
        )
        qa_chain = create_retrieval_chain(
            retriever=retriever,
            combine_docs_chain=combine_docs_chain,
        )
    except Exception as exc:
        logger.exception("Failed to build flashcard retrieval chain")
        raise HTTPException(status_code=500, detail=f"Failed to build flashcard chain: {exc}")

    invoke_payload = {
        "input": req.query,
        "chat_history": chat_history_text,
        "n_cards": str(n_cards),
        "context": "\n".join([chunk["text"] for chunk in chunks]),
        "source": ", ".join([chunk["source"] for chunk in chunks]),
        "page": ", ".join([str(chunk["page"]) for chunk in chunks]),
        "system_instructions": "You are an AI assistant that generates study flashcards and concise summaries.",
    }

    # Invoke model
    try:
        result = qa_chain.invoke(invoke_payload)
    except Exception as exc:
        logger.exception("Flashcard chain invocation failed")
        raise HTTPException(status_code=500, detail=f"Flashcard generation failed: {exc}")

    raw_answer = result.get("answer") if isinstance(result, dict) else str(result)

    # -------------------------------
    # 🔹 Parse Flashcards
    # -------------------------------
    try:
        flashcards = _parse_flashcards_output(raw_answer)
    except Exception as exc:
        logger.exception("Failed to parse flashcard output")
        raise HTTPException(status_code=500, detail=f"Failed to parse flashcards: {exc}")

    if not flashcards:
        raise HTTPException(status_code=502, detail="Model did not return any flashcards.")

    flashcards = flashcards[:n_cards]
    flashcards = _assign_sources_to_flashcards(flashcards, chunks)
    sources = _deduplicate_sources(chunks)

    # -------------------------------
    # 🔹 Summary Generation
    # -------------------------------
    try:
        summary_prompt = PromptTemplate.from_template(
            """You are a summarization assistant.
            Summarize the following content in 3-5 clear sentences suitable for quick revision.
            Focus only on key points relevant to learning.

            Content:
            {context}
            """
        )
        summary_chain = summary_prompt | llm
        summary_result = summary_chain.invoke({"context": "\n".join([chunk["text"] for chunk in chunks])})
        summary_text = summary_result.strip() if isinstance(summary_result, str) else str(summary_result)
    except Exception as exc:
        logger.warning("Summary generation failed: %s", exc)
        summary_text = "Summary unavailable due to model error."

    # -------------------------------
    # 🔹 Save to Memory
    # -------------------------------
    if session_id:
        try:
            memory.append(session_id, "user", req.query)
            memory.append(session_id, "assistant", json.dumps({"flashcards": flashcards, "summary": summary_text}))
        except Exception:
            logger.exception("Failed to append flashcard interaction to memory (non-fatal)")

    # -------------------------------
    # 🔹 Final Response
    # -------------------------------
    response = {
        "task_type": "flashcards",
        "summary": summary_text,
        "flashcards": flashcards,
        "sources": sources,
        "context_count": len(chunks),
        "history_length": len(chat_history_text.splitlines()),
        "confidence": "Medium",
    }

    logger.info("Flashcards + summary generated | session=%s | cards=%d", session_id, len(flashcards))
    return response


# -------------------------------
# Helper function to assign pages
# -------------------------------
def _assign_sources_to_flashcards(flashcards: list, chunks: list) -> list:
    """
    Assign the correct page number to each flashcard based on chunk metadata.
    """
    for card in flashcards:
        card_source = card.get("source", {}).get("source") or card.get("source")
        matching_chunk = next(
            (chunk for chunk in chunks
             if chunk.get("chapter") == card_source or chunk.get("source") == card_source),
            None
        )
        if matching_chunk:
            card["source"]["page"] = matching_chunk.get("page")
    return flashcards


@router.post("/ask")
def ask(req: QueryRequest):
    if vectorstore.store is None:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed. Upload PDFs first (/pdf/upload)."
        )

    retriever = vectorstore.as_retriever()
    retriever.search_kwargs["k"] = req.k
    llm = get_llm()

    max_lines = getattr(req, "max_lines", 0) or 0

    formatted_history = memory.get_formatted_history(req.session_id) if req.session_id else ""
    similar_past = memory.search_semantic_memory(req.session_id, req.query) if req.session_id else []

    if similar_past:
        formatted_history = (formatted_history + "\n\n[Related Past Conversations]\n" + "\n".join(similar_past)).strip()

    logger.info(f"Session {req.session_id}: Retrieved memory lines={len(formatted_history.splitlines())}")

    docs = retriever.get_relevant_documents(req.query)
    if not docs:
        return {"answer": "No relevant content found in the indexed documents.", "sources": []}

    session_docs = _filter_docs_by_session(docs, req.session_id)
    if session_docs:
        used_docs = session_docs
        logger.info(f"Using {len(session_docs)} session-scoped documents for session {req.session_id}")
    else:
        used_docs = docs
        if req.session_id:
            logger.info(f"No session-scoped docs found for {req.session_id}; falling back to global docs ({len(docs)})")

    def _resolve_page(metadata: Dict[str, Any]) -> Optional[int]:
        page_candidates = [
            metadata.get("page"),
            metadata.get("page_number"),
            metadata.get("page_index"),
        ]
        page_value: Optional[int] = None
        for candidate in page_candidates:
            if candidate is None:
                continue
            try:
                candidate_int = int(candidate)
            except (TypeError, ValueError):
                continue
            page_value = candidate_int
            break

        if page_value is None:
            return None

        if page_value < 0:
            return None

        # many loaders are zero-based; ensure user-facing pages are 1-based
        return page_value + 1 if page_value == 0 else page_value

    chunks = []
    for d in used_docs:
        md = getattr(d, "metadata", {}) or {}
        chunks.append({
            "text": d.page_content if hasattr(d, "page_content") else (d.get("page_content") if isinstance(d, dict) else str(d)),
            "source": md.get("source", "unknown"),
            "page": _resolve_page(md),
        })

    try:
        task_type = detect_intent(req.query)
        logger.info(f"Detected task type via Smart Intent: {task_type}")

        if task_type == "summary":
            prompt = build_summarize_prompt(chunks, formatted_history, style="academic")
        elif task_type == "flashcards":
            prompt = build_flashcard_prompt(chunks, formatted_history, n_cards=10)
        elif task_type == "exam":
            prompt = build_exam_prompt(chunks, formatted_history, n_questions=10, difficulty="mixed", format="MARKDOWN")
        elif task_type == "json":
            prompt = build_json_prompt(req.query, chunks, formatted_history)
        else:
            import re
            match = re.search(r"in (\d+)\s*lines", req.query.lower())
            max_lines = int(match.group(1)) if match else max_lines
            prompt = build_qa_prompt(req.query, chunks, formatted_history, style="academic", max_lines=max_lines)

    except Exception as e:
        logger.exception("Prompt building failed")
        raise HTTPException(status_code=500, detail=f"Prompt generation failed: {e}")

    logger.info(f"Final task type: {task_type}")

    try:
        if hasattr(prompt, "input_variables") and "context" not in prompt.input_variables:
            prompt = PromptTemplate(
                input_variables=list(prompt.input_variables) + ["context"],
                template=(prompt.template if hasattr(prompt, "template") else str(prompt)) + "\n\n{context}"
            )
    except Exception:
        prompt = PromptTemplate(
            input_variables=["system_instructions", "context", "chat_history", "input", "style", "max_lines"],
            template="""
{system_instructions}

Chat History:
{chat_history}

Context:
{context}

Question:
{input}

Style: {style}
Answer in {max_lines} lines (if specified).
"""
        )

    try:
        combine_docs_chain = create_stuff_documents_chain(
            llm=llm,
            prompt=prompt,
            document_variable_name="context"
        )

        qa = create_retrieval_chain(
            retriever=retriever,
            combine_docs_chain=combine_docs_chain
        )

    except Exception as e:
        logger.exception("Failed to build retrieval chain")
        raise HTTPException(status_code=500, detail=f"Failed to build retrieval chain: {e}")

    invoke_inputs: Dict[str, Any] = {
        "input": req.query,
        "chat_history": formatted_history,
        "max_lines": max_lines,
        "system_instructions": "You are a highly intelligent and factual academic AI assistant. Respond clearly, cite context sources, and follow the prompt instructions strictly.",
        "style": "academic",
    }

    logger.info("Running retrieval + generation pipeline...")
    try:
        result = qa.invoke(invoke_inputs)
    except Exception as e:
        logger.exception("Chain invocation failed")
        raise HTTPException(status_code=500, detail=f"Chain invocation failed: {e}")

    answer = None
    if isinstance(result, dict):
        answer = result.get("answer") or result.get("result") or result.get("output")
    elif isinstance(result, str):
        answer = result
    answer = answer or "No answer generated."

    source_docs = []
    raw_sources = result.get("source_documents") or result.get("context") or result.get("sources") or []
    for item in raw_sources:
        md = getattr(item, "metadata", None)
        if md is None and isinstance(item, dict):
            md = item.get("metadata", {}) or {}
        if md is None:
            md = {}
        source_docs.append({
            "source": md.get("source", "unknown"),
            "page": _resolve_page(md),
        })

    # ✅ --- Post-process the answer to ensure Sources & Confidence ---
    def format_sources_for_text(sources_list):
        s = []
        seen = set()
        for sdoc in sources_list:
            src = sdoc.get("source") or "unknown"
            page = sdoc.get("page")
            key = f"{src}|{page}"
            if key in seen:
                continue
            seen.add(key)
            if page is not None:
                s.append(f"{src} (page {page})")
            else:
                s.append(f"{src}")
            if len(s) >= 3:
                break
        return s

    text_sources = format_sources_for_text(source_docs)

    if "Sources Referenced: None" in answer:
        if text_sources:
            sources_block = "Sources Referenced:\n\n" + "\n".join([f"- {x}" for x in text_sources])
        else:
            sources_block = "Sources Referenced:\n\n- None"
        answer = answer.replace("Sources Referenced: None", sources_block)

    if "Sources Referenced:" not in answer:
        if text_sources:
            answer += "\n\nSources Referenced:\n\n" + "\n".join([f"- {x}" for x in text_sources])
        else:
            answer += "\n\nSources Referenced:\n\n- None"

    import re
    if "Confidence:" not in answer:
        answer += "\n\nConfidence: Medium"
        confidence = "Medium"
    else:
        match = re.search(r"Confidence:\s*(High|Medium|Low)", answer, re.IGNORECASE)
        confidence = match.group(1).capitalize() if match else "Medium"

    # ✅ --- End of post-processing ---

    if req.session_id:
        try:
            memory.append(req.session_id, "user", req.query)
            memory.append(req.session_id, "assistant", answer)
        except Exception:
            logger.exception("Failed to append to memory (non-fatal)")

    response = {
        "task_type": task_type,
        "answer": answer.strip(),
        "sources": source_docs,
        "confidence": confidence,
        "context_count": len(chunks),
        "related_contexts": len(similar_past),
        "history_length": len(formatted_history.splitlines()),
    }

    logger.info(f"Response ready for session {req.session_id}, task: {task_type}")
    return response
