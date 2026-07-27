import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from rag.embeddings import get_embedding_model
from rag.vector_store import load_vector_store
from rag.retrieval import retrieve
from rag.config import FAISS_INDEX_PATH, RETRIEVAL_K


def main():
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model, save_path=str(FAISS_INDEX_PATH))

    query = input("Ask a question: ")
    result = retrieve(query, vector_store, k=RETRIEVAL_K)

    for r in result:
        print(r.metadata, r.page_content[:300])
        print('---')

if __name__ == "__main__":
    main()
    