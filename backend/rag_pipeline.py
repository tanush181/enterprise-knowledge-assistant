"""
rag_pipeline.py
----------------
This file IS "RAG" - Retrieval-Augmented Generation. If an interviewer asks
"walk me through your RAG pipeline," this file is your answer, step by step:

  1. LOAD    - read a PDF into raw text
  2. CHUNK   - split that text into small overlapping pieces
  3. EMBED   - turn each piece into a vector (a list of numbers representing meaning)
  4. STORE   - save those vectors in a vector database (Chroma)
  5. RETRIEVE - given a question, embed IT too, then find the stored chunks
               whose vectors are closest in meaning (not just keyword match)

Steps 1-4 happen once, when a document is uploaded.
Step 5 happens every time a user asks a question.
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from . import config


def load_and_chunk_pdf(file_path: str):
    """
    Step 1 + 2: LOAD the PDF, then CHUNK it.

    Why chunk at all? LLMs can only "see" a limited amount of text at once,
    and stuffing an entire 50-page PDF into every question would be slow,
    expensive, and mostly irrelevant to what was actually asked. So instead
    we break the document into small pieces and later fetch only the
    pieces relevant to a given question.
    """
    loader = PyPDFLoader(file_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)
    return chunks


def get_embedding_function():
    """
    Step 3 setup: returns the embedding model.

    This downloads a small open-source model the first time it runs
    (~80MB) and then runs entirely on your machine/server - free forever,
    no API key, no per-call cost. This is different from the LLM (Gemini),
    which DOES call an external API.
    """
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)


def build_vectorstore(chunks):
    """
    Step 3 + 4: EMBED each chunk and STORE it in Chroma.

    Chroma is a vector database - like a normal database, but instead of
    searching "WHERE name = 'x'", it searches "which stored vectors are
    mathematically closest to THIS vector." That's what lets it find
    relevant text by MEANING instead of exact keyword match.
    """
    embedding_fn = get_embedding_function()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_fn,
        collection_name=config.COLLECTION_NAME,
        persist_directory=config.CHROMA_PERSIST_DIR,
    )
    return vectorstore


def load_existing_vectorstore():
    """
    Reconnects to a Chroma DB that was already built, without re-embedding
    everything again. Used when the app restarts and documents were
    already uploaded in a previous session.
    """
    embedding_fn = get_embedding_function()
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embedding_fn,
        persist_directory=config.CHROMA_PERSIST_DIR,
    )


def get_retriever(vectorstore):
    """
    Step 5: turns the vectorstore into a "retriever" - an object with one
    job: given a question, return the top-K most relevant chunks.
    """
    return vectorstore.as_retriever(search_kwargs={"k": config.RETRIEVAL_TOP_K})
