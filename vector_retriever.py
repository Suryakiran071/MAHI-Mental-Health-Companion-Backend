#vector_retriever.py
import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

base_path = os.path.dirname(__file__)
faiss_path = os.path.join(base_path, "faiss_index")

embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_db = FAISS.load_local(
    faiss_path,
    embedder,
    allow_dangerous_deserialization=True  # ✅ Trust your own index
)
retriever = vector_db.as_retriever(search_kwargs={"k": 1})

def get_similar_meditation(user_query: str):
    return retriever.get_relevant_documents(user_query)
