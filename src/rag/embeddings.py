from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embedding_model():
    return HuggingFaceEmbeddings(model_name= "sentence-transformers/all-MiniLM-L6-v2")

if __name__ == "__main__":
    model = get_embedding_model()
    vector = model.embed_query('test sentence')
    print(len(vector))