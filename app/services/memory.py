from typing import Dict, List, Optional, Tuple
from threading import Lock
import time
import hashlib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class ConversationMemory:
    """
    🧠 Advanced hybrid memory system for AI chatbots.
    Combines:
    - Short-term memory (recent messages)
    - Long-term summary memory
    - Semantic vector memory (meaning-based recall)
    """

    def __init__(
        self,
        max_messages: int = 25,
        summary_trigger: int = 10,
        max_vector_memory: int = 300,
    ):
        """
        Args:
            max_messages: number of short-term messages to keep
            summary_trigger: number of messages before summarizing
            max_vector_memory: maximum stored semantic entries per session
        """
        self._store: Dict[str, Dict] = {}
        self._lock = Lock()
        self.max_messages = max_messages
        self.summary_trigger = summary_trigger
        self.max_vector_memory = max_vector_memory

        # Use compact SentenceTransformer for local embeddings
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # --------------------------
    # 🔹 Utility Methods
    # --------------------------
    def _generate_session_key(self, session_id: str) -> str:
        """Secure hashed key for internal storage."""
        return hashlib.sha256(session_id.encode()).hexdigest()

    def _summarize_conversation(self, messages: List[dict]) -> str:
        """Light summary of last few messages."""
        summary_lines = []
        for msg in messages[-self.summary_trigger :]:
            role = msg["role"].capitalize()
            text = msg["text"].strip().replace("\n", " ")
            summary_lines.append(f"{role}: {text[:120]}{'...' if len(text) > 120 else ''}")
        return "\n".join(summary_lines)

    # --------------------------
    # 🔹 Memory Operations
    # --------------------------
    def append(self, session_id: str, role: str, text: str) -> None:
        """Add message to memory (short + vector memory)."""
        with self._lock:
            key = self._generate_session_key(session_id)
            session = self._store.setdefault(
                key,
                {
                    "messages": [],
                    "summary": "",
                    "last_active": time.time(),
                    "vectors": [],  # [(embedding, text)]
                },
            )

            session["messages"].append({"role": role, "text": text, "ts": time.time()})
            session["last_active"] = time.time()

            # Summarize older chats
            if len(session["messages"]) > self.summary_trigger:
                summary = self._summarize_conversation(session["messages"])
                session["summary"] += "\n" + summary
                session["messages"] = session["messages"][-self.max_messages :]

            # Add semantic embedding
            embedding = self.embedder.encode([text])[0]
            session["vectors"].append((embedding, text))
            if len(session["vectors"]) > self.max_vector_memory:
                session["vectors"].pop(0)

    def get(self, session_id: str) -> List[Tuple[str, str]]:
        """Return summarized + recent messages."""
        with self._lock:
            key = self._generate_session_key(session_id)
            session = self._store.get(key)
            if not session:
                return []

            history = []
            if session.get("summary"):
                history.append(("system", f"[Summary of past chats]\n{session['summary']}"))
            for msg in session["messages"]:
                history.append((msg["role"], msg["text"]))
            return history

    def get_formatted_history(self, session_id: str) -> str:
        """Return history as text formatted for LLM prompts."""
        history = self.get(session_id)
        return "\n".join([f"{role}: {text}" for role, text in history])

    def search_semantic_memory(
        self, session_id: str, query: str, top_k: int = 3
    ) -> List[str]:
        """
        Search long-term semantic memory for related messages by meaning.
        Returns the top_k most relevant past snippets.
        """
        with self._lock:
            key = self._generate_session_key(session_id)
            session = self._store.get(key)
            if not session or not session.get("vectors"):
                return []

            query_vec = self.embedder.encode([query])[0]
            embeddings = np.array([v[0] for v in session["vectors"]])
            texts = [v[1] for v in session["vectors"]]
            sims = cosine_similarity([query_vec], embeddings)[0]
            top_idx = np.argsort(sims)[::-1][:top_k]
            return [texts[i] for i in top_idx]

    def clear(self, session_id: str) -> None:
        """Clear all memory of this session."""
        with self._lock:
            key = self._generate_session_key(session_id)
            if key in self._store:
                del self._store[key]

    def all_sessions(self) -> Dict[str, dict]:
        """Admin access to all memory data."""
        with self._lock:
            return dict(self._store)

    def cleanup_inactive(self, ttl_hours: int = 24) -> None:
        """Forget sessions inactive for too long."""
        now = time.time()
        ttl = ttl_hours * 3600
        with self._lock:
            inactive = [
                sid for sid, s in self._store.items()
                if now - s["last_active"] > ttl
            ]
            for sid in inactive:
                del self._store[sid]


# Global singleton
memory = ConversationMemory()
