"""
main.py
--------
This is the "brain" server. It doesn't have any visible UI - it just
listens for requests and responds with data (JSON). The Streamlit
frontend (frontend/app.py) is what actually calls this.

FastAPI is a Python web framework: it lets you turn a Python function
into a web "endpoint" (a URL someone/something can send a request to)
with a single decorator like @app.post("/chat").

We expose exactly two endpoints:
  POST /upload  -> give it a PDF, it builds the vector database
  POST /chat    -> give it a question, it runs the LangGraph agent
                    and returns an answer

Run this file with:  uvicorn backend.main:app --reload
(explained fully in README.md)
"""

import os
import shutil

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import config
from . import rag_pipeline
from . import agent_graph

app = FastAPI(title="Enterprise Knowledge Assistant")

# CORS = Cross-Origin Resource Sharing. Without this, a browser would
# BLOCK the Streamlit frontend (running on a different port/address)
# from calling this backend, as a security default. We explicitly allow
# it here since we control both sides.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------
# GLOBAL STATE (kept simple for a prototype - not production-grade, but
# fine for a solo demo project). These get set/updated when a PDF is
# uploaded, and used by the /chat endpoint afterward.
# ---------------------------------------------------------------------
_state = {
    "retriever": None,
    "graph": None,
}


class ChatRequest(BaseModel):
    """
    Defines the shape of the JSON the frontend must send to /chat.
    FastAPI uses this to auto-validate incoming requests - if someone
    sends a request missing "question", FastAPI rejects it automatically
    before your code even runs.
    """
    question: str


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Accepts a PDF file upload, runs it through the full RAG pipeline
    (load -> chunk -> embed -> store), and rebuilds the LangGraph agent
    so it knows about the new retriever.
    """
    os.makedirs("data", exist_ok=True)
    save_path = os.path.join("data", file.filename)

    # Save the uploaded file to disk so PyPDFLoader can read it.
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    chunks = rag_pipeline.load_and_chunk_pdf(save_path)
    if not chunks:
        raise HTTPException(status_code=400, detail="Could not extract any text from this PDF.")

    vectorstore = rag_pipeline.build_vectorstore(chunks)
    retriever = rag_pipeline.get_retriever(vectorstore)

    # Rebuild the graph with the new retriever plugged in.
    _state["retriever"] = retriever
    _state["graph"] = agent_graph.build_graph(retriever)

    return {
        "filename": file.filename,
        "chunks_created": len(chunks),
        "message": "Document processed and ready for questions.",
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Accepts a question, runs it through the compiled LangGraph agent,
    and returns the answer.
    """
    if _state["graph"] is None:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Upload a PDF first via /upload.",
        )

    result = _state["graph"].invoke({
        "question": request.question,
        "route": "",
        "context": "",
        "answer": "",
    })

    return {"answer": result["answer"]}


@app.get("/")
async def health_check():
    """
    A simple endpoint to confirm the server is alive. Visiting this URL
    in a browser should just show {"status": "ok"} - useful for checking
    a deployment actually worked.
    """
    return {"status": "ok", "docs_loaded": _state["retriever"] is not None}
