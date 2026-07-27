import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from rag.ingestion import load_documents
from rag.chunking import chunk_documnets
from rag.embeddings import get_embedding_model
from rag.vector_store import build_vector_store
from rag.config import DEFAULT_DOCUMENT, CHUNK_SIZE, CHUNK_OVERLAP, FAISS_INDEX_PATH


def main():
    docs = load_documents(str(DEFAULT_DOCUMENT))
    print(f"Loaded {len(docs)} document(s)")

    chunks = chunk_documnets(
        docs,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    print(f"split into {len(chunks)} chunks")

    embedding_model = get_embedding_model()

    build_vector_store(chunks, embedding_model, save_path=str(FAISS_INDEX_PATH))
    print("FAISS index built successfully")


if __name__ == "__main__":
    main()
