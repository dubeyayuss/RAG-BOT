# RAG-BOT

A Retrieval-Augmented Generation (RAG) app that lets you upload any PDF and ask questions about it using Google Gemini, LangChain, and FAISS.

## Tech Stack
- **Backend**: Python, Flask, LangChain, FAISS, Google Gemini API
- **Frontend**: Vanilla HTML/CSS/JS (dark, minimal UI)
- **RAG Pipeline**: PyPDF → RecursiveCharacterTextSplitter → FAISS (MMR) → Gemini 1.5 Flash

## Setup

### 1. Clone & install
```bash
git clone https://github.com/dubeyayuss/RAG-BOT.git
cd RAG-BOT
pip install -r requirements.txt
```

### 2. Set your Gemini API key
```bash
cp .env.example .env
# Edit .env and paste your key from https://aistudio.google.com/app/apikey
```

The `.env` file is ignored by git, so your local API key will not be pushed.

### 3. Run
```bash
python app.py
```

Open http://localhost:5000 in your browser.

## How It Works

```
PDF Upload
    ↓
PyPDFLoader → pages
    ↓
RecursiveCharacterTextSplitter (1000 chars, 200 overlap)
    ↓
GoogleGenerativeAIEmbeddings (embedding-001)
    ↓
FAISS VectorStore (indexed in memory)
    ↓
User Question → MMR Retrieval (top 5 chunks)
    ↓
Gemini 1.5 Flash → Answer + Source Pages
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/upload` | Upload PDF, returns session_id |
| POST | `/api/ask` | Ask question with session_id |
| GET | `/api/history/<session_id>` | Get chat history |
| POST | `/api/clear/<session_id>` | Clear chat history |

## Key Features
- **MMR retrieval** for diverse, non-redundant context
- **Conversational memory** (last 6 turns)
- **Source page tracking** — know exactly where answers come from
- **Session-based** — supports multiple users
- **Persistent index** — save/load FAISS index to disk

## Project Structure
```
RAG-BOT/
├── app.py           # Flask routes & session management
├── rag_engine.py    # RAG pipeline (load, embed, retrieve, answer)
├── requirements.txt
├── .env.example
├── README.md
├── uploads/         # Uploaded PDFs (auto-created)
└── static/
    └── index.html   # Frontend UI
```
