# Enterprise Knowledge Assistant

A chatbot that answers questions using ONLY the content of documents you
upload to it (PDFs) - instead of guessing or making things up. This is
the same core idea behind most real "company chatbot" products.

This README explains every term, every file, and every step from zero.
Read it top to bottom once before running anything.

---

## 1. What this project actually does (in plain English)

1. You upload a PDF (a company policy, a brochure, your notes - anything).
2. The app reads it, breaks it into small pieces, and stores those pieces
   in a special database that understands *meaning*, not just keywords.
3. You ask a question in a chat box.
4. The app decides: "does this question need the document, or is it off-topic?"
5. If it needs the document, it finds the most relevant pieces and asks
   an AI model to answer USING ONLY those pieces.
6. If the question is unrelated, it honestly says "I don't have that
   information" instead of making something up.

That whole pipeline is called **RAG - Retrieval-Augmented Generation**:
"Retrieval" = finding relevant chunks. "Augmented Generation" = the AI
generates an answer augmented (helped) by what was retrieved.

---

## 2. Every term explained

| Term | What it actually means |
|---|---|
| **LLM** (Large Language Model) | The AI model that reads text and writes a response - here, Google's Gemini. |
| **Embedding** | Converting a piece of text into a list of numbers (a "vector") that represents its *meaning*. Similar meanings produce similar numbers. |
| **Vector Database** | A database built to store these number-lists and quickly find which ones are most similar to a new one. We use **Chroma** - free, open-source, runs as local files (no server signup needed). |
| **Chunking** | Splitting a long document into smaller overlapping pieces before embedding, since LLMs can't (and shouldn't) read an entire document at once for every question. |
| **Cosine similarity** | The math used to measure how "close" two embeddings are - this is what the vector database uses to find relevant chunks. You don't write this math yourself; Chroma handles it internally. |
| **RAG** | The overall pattern: retrieve relevant chunks, then generate an answer from them. |
| **LangChain** | A Python library with ready-made building blocks for every RAG step (loading files, chunking, embeddings, vector stores, calling the LLM), so you don't write all of that from scratch. |
| **LangGraph** | Built on LangChain. Lets you define your app as a flowchart of decision steps ("nodes" connected by "edges") instead of one fixed sequence. This is what makes the app "agentic" - it makes a decision (route the question) rather than blindly following one path. |
| **FastAPI** | A Python framework for building a web server - i.e., turning Python functions into URLs that can be called over the internet. This is our "backend." |
| **Streamlit** | A Python framework for building a simple webpage/UI without writing HTML/CSS/JS. This is our "frontend" - what you actually see and click. |
| **API key** | A password-like string that proves to Google's servers that YOU are making the request, so they know who to (not) bill and rate-limit. Never share it or upload it publicly. |
| **Endpoint** | A specific URL your backend responds to, e.g. `/chat` or `/upload`. |
| **localhost** | Means "this same computer." `http://localhost:8000` = "port 8000 on my own machine," not the internet. |
| **Virtual environment (venv)** | An isolated folder of Python packages just for this project, so it doesn't clash with other Python projects on your laptop. |
| **requirements.txt** | A plain list of every package this project needs, so anyone (including you, on a different machine) can install them all with one command. |
| **.env file** | A file holding secrets (like your API key) that stays only on your machine and is never uploaded to GitHub. |
| **.gitignore** | Tells Git which files/folders to never track or upload (secrets, cache files, generated data). |

---

## 3. Folder structure

```
enterprise-knowledge-assistant/
├── backend/
│   ├── __init__.py       - marks this folder as a Python package (no need to edit)
│   ├── config.py         - every setting (API key, model names, file paths) in one place
│   ├── rag_pipeline.py   - load PDF -> chunk -> embed -> store -> retrieve
│   ├── agent_graph.py    - the LangGraph flowchart: router -> retrieve -> answer
│   └── main.py           - the FastAPI server; exposes /upload and /chat
├── frontend/
│   └── app.py            - the Streamlit chat UI you'll actually see
├── data/                 - uploaded PDFs get saved here temporarily
├── chroma_db/            - auto-created; this IS the vector database (just files on disk)
├── requirements.txt      - full list of packages to install
├── .env.example          - template showing what secret you need (copy -> rename to .env)
├── .gitignore            - files Git should never upload
└── README.md             - this file
```

---

## 4. Running it on your own laptop - step by step

### Step 1: Get a free Gemini API key
1. Go to https://aistudio.google.com/apikey
2. Sign in with a Google account
3. Click "Create API key" and copy it

### Step 2: Set up your secrets file
Copy `.env.example`, rename the copy to `.env`, and paste your key in:
```
GOOGLE_API_KEY=your_real_key_here
```

### Step 3: Create a virtual environment and install packages
Open a terminal in the project folder and run:
```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```
This downloads every package listed in `requirements.txt`, including the
small local embedding model (a one-time ~80MB download).

### Step 4: Run the backend (first terminal window)
```bash
uvicorn backend.main:app --reload
```
Leave this running. It's now listening on `http://localhost:8000`.

### Step 5: Run the frontend (second terminal window, new tab)
```bash
streamlit run frontend/app.py
```
This opens a browser tab with the chat UI.

### Step 6: Use it
1. Upload a PDF (try the Cognizant brochure, or any college document)
2. Wait for "Processed... Ask away!"
3. Ask a question about its content
4. Try an unrelated question too (e.g. "what's the capital of France?") -
   it should decline instead of guessing, proving the router works.

---

## 5. Deploying it live (so you have a real public link)

- **Backend** → deploy on **Render** (free tier): connect your GitHub repo,
  set the start command to `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`,
  and add your `GOOGLE_API_KEY` in Render's environment variable settings
  (never commit it to GitHub).
- **Frontend** → deploy on **Streamlit Community Cloud** (free): connect
  the same GitHub repo, point it at `frontend/app.py`, and update the
  `BACKEND_URL` variable in `app.py` to your Render backend's live URL
  instead of `localhost`.

---

## 6. How to explain this project in an interview (in your own words)

- "I built a RAG-based enterprise knowledge assistant - upload documents,
  ask questions, get answers grounded only in those documents."
- "The RAG pipeline chunks documents, embeds them locally with a free
  sentence-transformers model, and stores them in ChromaDB for similarity search."
- "I used LangGraph to add a routing/agent layer on top of plain RAG - the
  agent first decides whether a question is answerable from the documents
  before deciding to retrieve, instead of blindly retrieving every time."
- "Backend is FastAPI, frontend is Streamlit, both deployed on free tiers
  (Render + Streamlit Cloud), with Gemini's free API as the LLM."
