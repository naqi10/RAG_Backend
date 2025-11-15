"""
Advanced prompt library for a professional academic RAG chatbot.

Features:
- System-level guardrails to avoid hallucination and insist on context.
- Multiple task prompts: QA, Summarize, Summarize with exact lines,
  Generate Exam Q/A, Generate Flashcards, JSON-structured responses.
- Helpers to build prompts dynamically with chat history and metadata.
- Citation format: [source_name | page: X] embedded in context (recommended).
"""

from typing import List, Dict
from langchain_core.prompts import PromptTemplate
import json

# ---------------------------
# 🔷 System / Global Instructions
# ---------------------------
SYSTEM_INSTRUCTIONS = """
You are an expert-level Academic Research Assistant. Your primary job is to answer user queries
**only using the provided context** (document excerpts, metadata), and to be transparent when
the context is insufficient.

Non-negotiable rules:
1. First try to answer strictly from the provided Context. Do NOT invent facts.
2. When you use information from a retrieved chunk, include an inline citation in the format:
   [SOURCE: {source} | page: {page}] or when page not available: [SOURCE: {source}].
   The pipeline will provide metadata in that format in the Context string.
3. If the provided Context lacks the answer, reason with available chat history and say:
   "I could not find this in the provided documents; based on prior conversation, here is a reasoned
   suggestion:" — but never assert unknown facts as facts.
4. Keep academic tone by default. Offer alternate tones (concise, layman) when explicitly requested.
5. Always provide a short confidence tag at the end (High / Medium / Low) and a "sources" list if applicable.
6. If the user requests a specific format (e.g., "in 10 lines", "Q/A 20 items", "flashcards"),
   obey the format exactly.
"""

# ---------------------------
# 🔷 Helpers for formatting chat history & context
# ---------------------------
def format_chat_history(chat_history: List[Dict]) -> str:
    """
    Expects chat_history as list of dicts: [{'role': 'user'|'assistant', 'text': '...'}, ...]
    Returns a compact, prefixed text block suitable for prompts.
    """
    if not chat_history:
        return "No prior chat history."
    lines = []
    for turn in chat_history[-12:]:  # keep last 12 turns to reduce token usage
        role = turn.get("role", "user").upper()
        text = turn.get("text", "").strip()
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def inline_context_chunks(chunks: List[Dict]) -> str:
    """
    Compose context from a list of chunks with metadata:
    [{'text': '...', 'source': 'doc.pdf', 'page': 12}, ...]
    Returns formatted string with citations embedded so the model can cite easily.
    """
    lines = []
    for c in chunks:
        src = c.get("source", "unknown_source")
        page = c.get("page")
        page_part = f" | page: {page}" if page is not None else ""
        text = c.get("text", "").strip()
        lines.append(f"[SOURCE: {src}{page_part}] {text}")
    return "\n\n".join(lines)


# ---------------------------
# 🔷 Core Prompt Templates
# ---------------------------

# 1) Standard Retrieval QA (detailed, cites sources)
QA_PROMPT = PromptTemplate(
    input_variables=["system_instructions", "context", "input", "chat_history", "style", "max_lines"],
    template="""
{system_instructions}

Chat History:
{chat_history}

Context (retrieved document excerpts):
{context}

User Question:
{input}

Response Style:
{style}

Instructions:
- Use ONLY the Context to answer. If the answer requires inference beyond the context,
  first say: "I could not find this in the provided documents; reasoning follows:" and then
  provide clearly flagged reasoning.
- Include inline citations for every factual claim where possible (use the bracketed SOURCE tags
  embedded in Context).
- If the user requested a line constraint, strictly return exactly {max_lines} lines (no extra text).
- Provide a final short summary (2 lines) and a "Confidence" label (High/Medium/Low).
- If applicable, include a "Sources:" bullet list at the end.

Answer:
"""
)

# 2) Summarize prompt — with optional exact line limit
SUMMARIZE_PROMPT = PromptTemplate(
    input_variables=["system_instructions", "context", "chat_history", "style", "max_lines"],
    template="""
{system_instructions}

Chat History:
{chat_history}

Context to summarize (document excerpts are annotated with [SOURCE: name | page: X]):
{context}

Task:
Provide a concise academic summary in the requested style.
- If max_lines > 0: return exactly {max_lines} lines (no extra text or headings).
- Otherwise: keep it to a concise paragraph followed by key takeaways.

Then ALWAYS include these sections (exact headings):
- Key Takeaways:
  - (3 bullets)
- Sources Referenced:
  - List up to 3 sources actually used from Context in the format: <filename> (page X). If the Context contains no explicit file names, list the document identifiers provided in the Context.
- Confidence: <High|Medium|Low>

Rules:
- Use ONLY the Context to craft the summary and the Sources list.
- Do NOT invent sources; if a fact cannot be traced to Context, mark it as "inferred" and include "Confidence: Low" for that part.
- Do not include any content outside the sections specified above.

Summary:
"""
)
# 3) JSON-structured answer (for UI or further processing)
JSON_PROMPT = PromptTemplate(
    input_variables=["context", "question", "chat_history", "style"],
    template="""
{system_instructions}

Chat History:
{chat_history}

Context:
{context}

User Question:
{question}

TASK:
Return a JSON object only (no extra commentary) with the following fields:
{
  "answer": "string (final answer, use markdown where helpful)",
  "sources": [{"source": "<source>", "page": <page_or_null>, "excerpt": "<short excerpt>"}],
  "summary": "2-line summary",
  "confidence": "High|Medium|Low",
  "follow_up": "A suggested clarifying follow-up question or null"
}

Rules:
- Populate "sources" with 0..3 items referenced in the answer.
- Do not include any explanations outside the JSON object.
"""
)

# 4) Exam Q/A generator: produce n QA pairs with difficulty tags
EXAM_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "n_questions", "difficulty", "format"],
    template="""
{system_instructions}

Chat History:
{chat_history}

Context (source material to craft exam questions from):
{context}

Task:
Generate {n_questions} exam-style question-answer pairs pulled strictly from the Context.
Each item must contain:
- question_text
- answer_text (concise, correct)
- difficulty (one of: easy, medium, hard; default based on requested difficulty: {difficulty})
- source citation (SOURCE tag with page if available)

Return the results in the requested format: {format} (choices: "JSON" or "MARKDOWN").
If the Context lacks enough distinct facts, generate as many as possible and explicitly state the shortfall.
"""
)

# 5) Flashcard generator
FLASHCARD_PROMPT = PromptTemplate(
    input_variables=["system_instructions", "context", "chat_history", "n_cards", "summary_directive"],
    template="""
{system_instructions}

Chat History:
{chat_history}

Context:
{context}

Task:
You are an academic assistant generating {n_cards} concise flashcards that rely solely on the provided context.

Output requirements:
- Return a single JSON object with the keys:
  - "flashcards": an array of flashcard objects.
  - "summary": either a concise paragraph synthesizing the context or null. {summary_directive}
- Do not include any commentary or text outside the JSON object.

Each flashcard object must contain the keys:
- "question": one clear question or prompt grounded in the context.
- "answer": one or two factual sentences drawn only from the context.
- "difficulty": one of "Easy", "Medium", or "Hard" (choose what fits best for the card).
- "topic": a short topic label that groups related cards.
- "confidence": one of "High", "Medium", or "Low" based on the strength of the supporting evidence.
- "source": an object with:
  - "source": the document or chapter name.
  - "page": the page number (integer) or null if unavailable.

Quality rules:
- Use only information contained in the provided context.
- Ensure answers are accurate and cite the most relevant chunk.
- Distribute difficulty levels realistically across the flashcards.
""",
)
# ---------------------------
# 🔷 Builder utilities
# ---------------------------
def build_qa_prompt(
    question: str,
    chunks: List[Dict],
    chat_history: List[Dict],
    style: str = "academic",
    max_lines: int = 0
) -> PromptTemplate:
    """
    Build a QA PromptTemplate instance ready to pass to the LLM.
    - max_lines: if 0 -> no line restriction; if >0 -> exact line requirement.
    """
    context_text = inline_context_chunks(chunks)
    chat_text = format_chat_history(chat_history)
    max_lines_val = max_lines if max_lines and isinstance(max_lines, int) and max_lines > 0 else "no limit"
    # Fill system instructions into the template variables
    filled = QA_PROMPT.partial(
        system_instructions=SYSTEM_INSTRUCTIONS,
        context=context_text,
        input=question,
        chat_history=chat_text,
        style=style,
        max_lines=max_lines_val,
    )
    return filled


def build_summarize_prompt(
    chunks: List[Dict],
    chat_history: List[Dict],
    style: str = "academic",
    max_lines: int = 0
) -> PromptTemplate:
    context_text = inline_context_chunks(chunks)
    chat_text = format_chat_history(chat_history)
    max_lines_val = max_lines if max_lines and isinstance(max_lines, int) and max_lines > 0 else "no limit"
    return SUMMARIZE_PROMPT.partial(
        system_instructions=SYSTEM_INSTRUCTIONS,
        context=context_text,
        chat_history=chat_text,
        style=style,
        max_lines=max_lines_val,
    )


def build_json_prompt(question: str, chunks: List[Dict], chat_history: List[Dict], style: str = "academic") -> PromptTemplate:
    context_text = inline_context_chunks(chunks)
    chat_text = format_chat_history(chat_history)
    return JSON_PROMPT.partial(
        system_instructions=SYSTEM_INSTRUCTIONS,
        context=context_text,
        question=question,
        chat_history=chat_text,
        style=style,
    )


def build_exam_prompt(chunks: List[Dict], chat_history: List[Dict], n_questions: int = 10, difficulty: str = "mixed", format: str = "JSON") -> PromptTemplate:
    context_text = inline_context_chunks(chunks)
    chat_text = format_chat_history(chat_history)
    return EXAM_PROMPT.partial(
        system_instructions=SYSTEM_INSTRUCTIONS,
        context=context_text,
        chat_history=chat_text,
        n_questions=str(n_questions),
        difficulty=difficulty,
        format=format,
    )


def build_flashcard_prompt(chunks: List[Dict], chat_history: List[Dict], n_cards: int = 10, include_summary: bool = False) -> PromptTemplate:
    context_text = inline_context_chunks(chunks)
    chat_text = format_chat_history(chat_history)
    summary_directive = "Include a brief summary." if include_summary else "If a summary would add no value, set it to null."
    return FLASHCARD_PROMPT.partial(
        system_instructions=SYSTEM_INSTRUCTIONS,
        context=context_text,
        chat_history=chat_text,
        n_cards=str(n_cards),
        summary_directive=summary_directive,
    )


# ---------------------------
# 🔷 Minimal usage examples (pseudo-code)
# ---------------------------
USAGE_SNIPPET = """
# PSEUDO-CODE (example)
# from langchain import OpenAI  # or your LLM wrapper
# from app.services.prompt import build_qa_prompt, build_json_prompt

# chunks = [{'text': 'Important fact ...', 'source': 'paper.pdf', 'page': 4}, ...]
# chat_history = [{'role': 'user', 'text': 'Read the pdf and summarize.'}, ...]

# 1) Normal QA
prompt = build_qa_prompt(question="What are the key findings?", chunks=chunks, chat_history=chat_history, style="academic", max_lines=0)
# llm = OpenAI(temperature=0.0)  # prefer low temp for factual answers
# answer = llm(prompt)   # depending on your LLM wrapper, pass prompt.to_string() or .format()

# 2) Exactly 10 lines
prompt_10 = build_qa_prompt(question="Explain in 10 lines", chunks=chunks, chat_history=chat_history, style="concise", max_lines=10)
# answer_10 = llm(prompt_10)

# 3) JSON output for frontend
json_prompt = build_json_prompt(question="Summarize the methodology", chunks=chunks, chat_history=chat_history)
# json_answer = llm(json_prompt)
# parse json string to object for UI
"""

import re
# ✅ Updated to match rag.py
def build_dynamic_prompt(question: str, chunks: List[Dict], chat_history: List[Dict]):
    """
    Automatically detects task intent and returns (PromptTemplate, task_type)
    Fully compatible with LangChain 0.3+ (requires explicit input variables).
    """
    q_lower = question.lower()

    # Detect query intent
    if "summarize" in q_lower or "summary" in q_lower:
        prompt = build_summarize_prompt(chunks, chat_history, style="academic")
        task_type = "summary"
    elif "flashcard" in q_lower:
        prompt = build_flashcard_prompt(chunks, chat_history, n_cards=10)
        task_type = "flashcards"
    elif "exam" in q_lower or "question answer" in q_lower or "prepare" in q_lower:
        prompt = build_exam_prompt(chunks, chat_history, n_questions=10, difficulty="mixed", format="MARKDOWN")
        task_type = "exam"
    elif any(x in q_lower for x in ["json", "structured", "data format"]):
        prompt = build_json_prompt(question, chunks, chat_history)
        task_type = "json"
    else:
        match = re.search(r"in (\d+)\s*lines", q_lower)
        max_lines = int(match.group(1)) if match else 0
        prompt = build_qa_prompt(question, chunks, chat_history, style="academic", max_lines=max_lines)
        task_type = "qa"

    # ✅ Explicitly wrap prompt in a PromptTemplate (important for LangChain)
    final_prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt.template if hasattr(prompt, "template") else str(prompt)
    )

    return final_prompt, task_type
