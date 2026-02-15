from langchain.text_splitter import RecursiveCharacterTextSplitter
import hashlib
import logging

logger = logging.getLogger(__name__)


class DocumentChunker:
    """Split documents into retrieval-optimized chunks."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def chunk_documents(self, documents: list) -> list:
        """Chunk documents with enriched metadata."""
        chunks = self.splitter.split_documents(documents)

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = hashlib.md5(
                chunk.page_content.encode()
            ).hexdigest()[:8]
            chunk.metadata["chunk_index"] = i
            chunk.metadata["char_count"] = len(chunk.page_content)

        logger.info(
            f"Created {len(chunks)} chunks from {len(documents)} documents "
            f"(chunk_size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
        return chunks