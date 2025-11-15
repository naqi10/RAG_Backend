import os
from ..services.embeddings import get_embedder
from langchain_community.vectorstores import FAISS
from ..utils.config import VECTORSTORE_DIR

class VectorStoreManager:
    def __init__(self, persist_directory: str = VECTORSTORE_DIR):
        self.persist_directory = persist_directory
        os.makedirs(self.persist_directory, exist_ok=True)
        self.store = None
        # try load if exists
        try:
            self.store = FAISS.load_local(
                self.persist_directory,
                get_embedder(),
                allow_dangerous_deserialization=True,
            )
        except Exception:
            self.store = None

    def add_documents(self, docs):
        if not docs:
            return
        if self.store is None:
            self.store = FAISS.from_documents(docs, get_embedder())
        else:
            self.store.add_documents(docs)
        self.store.save_local(self.persist_directory)

    def as_retriever(self, k: int = 4):
        if self.store is None:
            raise ValueError("Vector store is empty. Upload and index some docs first.")
        return self.store.as_retriever(search_kwargs={"k": k})

# single instance to import anywhere
vectorstore = VectorStoreManager()
