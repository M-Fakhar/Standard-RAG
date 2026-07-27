from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
FAISS_INDEX_PATH = BASE_DIR / "data" / "processed" / "faiss_index"
DEFAULT_DOCUMENT = RAW_DATA_DIR / "PostPulseAI.docx"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'

RETRIEVAL_K = 3
