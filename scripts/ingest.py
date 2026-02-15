import sys
sys.path.insert(0, ".")

from src.ingestion.loader import DocumentLoader
from src.ingestion.chunker import DocumentChunker
from src.embeddings.store import VectorStore

# Step 1: Load documents
print("Step 1: Loading documents...")
loader = DocumentLoader()
docs = loader.load_directory("data/raw")
print(f"  Loaded {len(docs)} pages")

# Step 2: Chunk documents
print("\nStep 2: Chunking documents...")
chunker = DocumentChunker(chunk_size=1000, chunk_overlap=200)
chunks = chunker.chunk_documents(docs)
print(f"  Created {len(chunks)} chunks")

# Step 3: Store in ChromaDB
print("\nStep 3: Generating embeddings & storing in ChromaDB...")
store = VectorStore(persist_dir="./chroma_db")
store.add_documents(chunks)
print(f"  Stored {store.get_doc_count()} chunks in vector database")

# Step 4: Test search
print("\nStep 4: Testing search...")
query = "What is retrieval augmented generation?"
results = store.similarity_search(query, k=3)

print(f"\nQuery: '{query}'")
print(f"Top {len(results)} results:\n")
for doc, score in results:
    print(f"  Score: {score:.4f}")
    print(f"  Source: {doc.metadata['file_name']}")
    print(f"  Preview: {doc.page_content[:150]}...")
    print()