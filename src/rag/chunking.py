from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.ingestion import load_documents

def chunk_documnets(docs, chunk_size = 1000, chunk_overlap = 200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        separators = ["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_documents(docs)



if __name__ == "__main__":
    docs = load_documents('data/raw/PostPulseAI.docx')
    chunks = chunk_documnets(docs)
    print(chunks[0].page_content)