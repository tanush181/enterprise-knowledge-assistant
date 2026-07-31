"""
config.py
---------
Every project needs ONE place where settings live, instead of scattering
API keys and file paths across every file. This is that place.

In an interview, you can say: "I centralized configuration so swapping
the LLM provider or vector DB location only requires changing one file."
That's a real, defensible engineering reason - not just tidiness.
"""

import os
from dotenv import load_dotenv

# Loads variables from a .env file (which you create locally, never commit it)
load_dotenv()

# --- LLM settings ---
# We use Google Gemini's free tier. Get a free key at https://aistudio.google.com/apikey
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
LLM_MODEL_NAME = "gemini-2.5-flash"  # fast + free-tier friendly

# --- Embedding settings ---
# This model runs LOCALLY on your machine/server - no API key, no cost, no rate limit.
# It's what converts text into the numeric vectors that get stored in the vector DB.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# --- Vector DB settings ---
# Chroma stores its data as files on disk at this path. That's the entire "database."
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
COLLECTION_NAME = "knowledge_base"

# --- Retrieval settings ---
# How many chunks of text to pull back per question. Too low = missed context.
# Too high = you pay for it in LLM token usage and slower answers.
RETRIEVAL_TOP_K = 4

# --- Chunking settings ---
# Documents get split into overlapping pieces before embedding.
# CHUNK_SIZE = how big each piece is (in characters).
# CHUNK_OVERLAP = how much consecutive chunks share, so an answer that spans
# a chunk boundary doesn't get cut off and lost.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
