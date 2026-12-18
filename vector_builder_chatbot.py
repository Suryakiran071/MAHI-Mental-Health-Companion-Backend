import json
import os
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document

# ✅ Load chatbot RAG knowledge
with open("chatbot_rag_knowledge.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# ✅ Convert to LangChain Documents
documents = [
    Document(page_content=entry["content"], metadata={"topic": entry["topic"]})
    for entry in data
]

# ✅ Initialize embedding model
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# ✅ Create FAISS index
faiss_index = FAISS.from_documents(documents, embedding_model)

# ✅ Save the FAISS index to disk
index_path = os.path.join("chat_faiss_index")
faiss_index.save_local(index_path)

print("✅ FAISS index for chatbot RAG saved at:", index_path)
