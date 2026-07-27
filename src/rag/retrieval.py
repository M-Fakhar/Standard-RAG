from rag.embeddings import get_embedding_model
from rag.vector_store import load_vector_store


def retrieve(query, vector_store, k=3):
    return vector_store.similarity_search(query, k=k)


if __name__ == "__main__":
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)
    
    query = "what is post pulse ai"
    result = retrieve(query, vector_store)

    for r in result:
        print(r.metadata, "\n", r.page_content[:200], "\n---")
        
