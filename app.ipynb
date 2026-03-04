from fastapi import FastAPI
from pydantic import BaseModel
import os

from rag_pipeline import (
    load_and_process_pdf,
    create_vector_store,
    load_vector_store,
    create_rag_chain
)

PDF_PATH = "data/swiggy_annual_report.pdf"
VECTOR_DB_PATH = "faiss_index"

app = FastAPI(title="Swiggy Annual Report RAG QA System")

# Load or create vector store
if not os.path.exists(VECTOR_DB_PATH):
    print("Creating vector database...")
    chunks = load_and_process_pdf(PDF_PATH)
    vector_store = create_vector_store(chunks)
else:
    print("Loading existing vector database...")
    vector_store = load_vector_store()

qa_chain = create_rag_chain(vector_store)


class QueryRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_question(query: QueryRequest):
    response = qa_chain(query.question)

    answer = response["result"]
    sources = [
        {
            "page_content": doc.page_content,
            "metadata": doc.metadata
        }
        for doc in response["source_documents"]
    ]

    return {
        "answer": answer,
        "source_documents": sources
    }