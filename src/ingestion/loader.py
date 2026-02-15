from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader, CSVLoader
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Load documents from multiple formats with metadata tracking."""

    LOADER_MAP = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".csv": CSVLoader,
    }

    def load_single(self, file_path: str) -> list:
        """Load a single document."""
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()

        if suffix not in self.LOADER_MAP:
            raise ValueError(f"Unsupported file type: {suffix}")

        loader = self.LOADER_MAP[suffix](str(file_path))
        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = str(file_path)
            doc.metadata["file_type"] = suffix
            doc.metadata["file_name"] = file_path.name

        logger.info(f"Loaded {len(docs)} pages from {file_path.name}")
        return docs

    def load_directory(self, dir_path: str) -> list:
        """Load all supported documents from a directory."""
        documents = []
        dir_path = Path(dir_path)

        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        for file_path in dir_path.rglob("*"):
            if file_path.suffix.lower() in self.LOADER_MAP:
                try:
                    docs = self.load_single(str(file_path))
                    documents.extend(docs)
                except Exception as e:
                    logger.error(f"Failed to load {file_path}: {e}")

        logger.info(f"Total documents loaded: {len(documents)}")
        return documents