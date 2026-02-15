from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import logging
import time

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB vector store with persistence."""

    def __init__(self, persist_dir: str = "./chroma_db",
                 collection_name: str = "documents",
                 model_name: str = "all-MiniLM-L6-v2"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        logger.info(f"Loading embedding model: {model_name}...")
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=model_name
        )
        self.vectorstore = None

    def add_documents(self, chunks: list) -> None:
        """Add document chunks to vector store."""
        start = time.time()

        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_model,
            persist_directory=self.persist_dir,
            collection_name=self.collection_name,
        )

        elapsed = round(time.time() - start, 2)
        logger.info(f"Stored {len(chunks)} chunks in {elapsed}s")

    def similarity_search(self, query: str, k: int = 5) -> list:
        """Retrieve top-k similar chunks with scores."""
        if not self.vectorstore:
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embedding_model,
                collection_name=self.collection_name,
            )
        return self.vectorstore.similarity_search_with_score(query, k=k)

    def get_doc_count(self) -> int:
        """Get total number of stored documents."""
        if not self.vectorstore:
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embedding_model,
                collection_name=self.collection_name,
            )
        return self.vectorstore._collection.count()