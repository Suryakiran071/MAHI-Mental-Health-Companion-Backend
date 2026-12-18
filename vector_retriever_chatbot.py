#vector_retriever_chatbot.py
import json
import os
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

# ✅ Setup paths
base_dir = os.path.dirname(os.path.abspath(__file__))
index_path = os.path.join(base_dir, "chat_faiss_index")
json_path = os.path.join(base_dir, "chatbot_rag_knowledge.json")

# ✅ Load FAISS index and embeddings
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
index = FAISS.load_local(index_path, embedding_model, allow_dangerous_deserialization=True)

def get_similar_chat_snippet(query: str, return_score=False):
    try:
        with open("chatbot_rag_knowledge.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        docs = [Document(page_content=item["content"], metadata={"topic": item["topic"]}) for item in data]

        embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        db = FAISS.from_documents(docs, embedding_model)
        result = db.similarity_search_with_score(query, k=1)
        if result:
            doc, score = result[0]
            if return_score:
                return doc.page_content, score
            return doc.page_content
        return None
    except Exception as e:
        print(f"❌ Chat RAG retrieval error: {e}")
        return None
