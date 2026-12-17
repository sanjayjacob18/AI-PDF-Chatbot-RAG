# AI PDF Chatbot (RAG)

A full-stack Retrieval-Augmented Generation (RAG) API built with **FastAPI**, **MongoDB Atlas Vector Search**, **SentenceTransformers**, and **Google Gemini**. Upload any PDF document and ask natural-language questions grounded strictly in your document's contents.

## Features
- **PDF Ingestion (`POST /upload`):** Extracts text from PDFs, splits content into overlapping chunks (`1000` chars with `200` overlap), generates `384`-dimensional embeddings locally using `all-MiniLM-L6-v2`, and stores them in MongoDB Atlas.
- **Semantic Vector Search & Answer Generation (`GET /query`):** Retrieves the top 3 most relevant chunks via MongoDB `$vectorSearch` and synthesizes a concise, factual answer using **Gemini (`gemini-3.5-flash-lite`)** alongside source citations.
- **Interactive API Docs:** Automatically launches and redirects `/` to Swagger UI (`/docs`) for instant testing.

## Tech Stack
- **Backend:** Python, FastAPI, Uvicorn
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector Database:** MongoDB Atlas (`$vectorSearch`)
- **LLM Generation:** Google GenAI SDK (`gemini-3.5-flash-lite`)
- **PDF & Text Processing:** `pypdf`, `langchain-text-splitters`

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/sanjayjacob18/AI-PDF-Chatbot-RAG.git
cd AI-PDF-Chatbot-RAG
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure MongoDB Atlas Vector Search
1. Create a free cluster on [MongoDB Atlas](https://mongodb.com).
2. Create a database named `pdf_chat_db` with a collection named `chunks`.
3. Create a **Vector Search Index** named `vector_index` on `pdf_chat_db.chunks` using this JSON configuration:
```json
{
  "fields": [
    {
      "type": "vector",
      "path": "vector",
      "numDimensions": 384,
      "similarity": "cosine"
    }
  ]
}
```

### 4. Set Environment Variables
**Windows (PowerShell):**
```powershell
$env:MONGO_URI="your_mongodb_connection_string"
$env:GEMINI_API_KEY="your_gemini_api_key"
```

**macOS / Linux:**
```bash
export MONGO_URI="your_mongodb_connection_string"
export GEMINI_API_KEY="your_gemini_api_key"
```

### 5. Run the Server
```bash
uvicorn main:app --reload
```
Your browser will automatically open **`http://localhost:8000/docs`**.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Redirects automatically to `/docs` |
| `POST` | `/upload` | Upload a PDF file to extract, chunk, embed, and store vectors |
| `GET` | `/query?question=...` | Ask a question and receive a Gemini-generated answer + top 3 source chunks |
