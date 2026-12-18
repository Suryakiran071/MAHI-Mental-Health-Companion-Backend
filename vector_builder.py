#vector_builder.py
import os
os.environ["USE_TF"] = "0"  # Prevent TF imports

import json
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema.document import Document

# Continue as before...


base_path = os.path.dirname(__file__)
json_path = os.path.join(base_path, "guided_scripts.json")
faiss_index_path = os.path.join(base_path, "faiss_index")

# Load data
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Create documents
docs = []
for entry in data:
    metadata = {
        "issue": entry.get("issue", ""),
        "title": entry.get("title", ""),
        "tags": ", ".join(entry.get("tags", [])),
        "duration": entry.get("duration_minutes", None)
    }
    docs.append(Document(page_content=entry["script"], metadata=metadata))

# Embedding model
embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Build FAISS index
vectorstore = FAISS.from_documents(docs, embedder)
vectorstore.save_local(faiss_index_path)

print("✅ FAISS index built and saved to:", faiss_index_path)
