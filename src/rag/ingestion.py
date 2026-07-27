from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader

def load_documents(file_path:str):
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        loader = PyMuPDFLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"unsuppoted file type : {ext}")

    return loader.load()


if __name__ == "__main__":
    docs = load_documents('data/raw/PostPulseAI.docx')
    print(f'Loaded {len(docs)} document(s)')
    print(docs[0].page_content[:300])
    print(docs[0].metadata)
    