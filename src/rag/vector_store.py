from langchain_community.vectorstores import FAISS
from rag.ingestion import load_documents
from rag.chunking import chunk_documnets
from rag.embeddings import get_embedding_model

def build_vector_store(chunks, embedding_model, save_path="data/faiss_index"):
    vector_store = FAISS.from_documents(chunks,embedding_model)
    vector_store.save_local(save_path)
    return vector_store

def load_vector_store(embedding_model,save_path="data/faiss_index"):
    return FAISS.load_local(save_path, embedding_model, allow_dangerous_deserialization=True)
    

if __name__ == "__main__":
    docs = load_documents("data/raw/PostPulseAI.docx")
    chunks = chunk_documnets(docs)
    embedding_model = get_embedding_model()
    build_vector_store(chunks, embedding_model)
    print("Vector store built and saved to data/faiss_index")
