# AI PDF Chatbot (RAG)

A full-stack Retrieval-Augmented Generation (RAG) web application built with **FastAPI**, **MongoDB Atlas Vector Search**, **SentenceTransformers**, and **Google Gemini**. Upload any PDF document through an interactive chat interface and ask natural-language questions grounded strictly in your document's contents.

## Features
- **Interactive Web Chat UI (`GET /`):** Clean dark-mode chat interface (`index.html`) supporting one-click PDF uploads, Enter-to-send messaging, expandable source citations with cosine similarity scores, and instant session reset.
- **PDF Ingestion (`POST /upload`):** Extracts and sanitizes text from PDFs, splits content into overlapping chunks (`1000` chars with `200` overlap), generates `384`-dimensional embeddings locally using `all-MiniLM-L6-v2`, and stores them in MongoDB Atlas.
- **Hybrid Vector Retrieval & Answer Generation (`GET /query`):** Queries MongoDB `$vectorSearch` (with an automatic in-memory NumPy cosine-similarity fallback for zero indexing lag) and synthesizes concise, grounded answers using **Gemini (`gemini-3.5-flash-lite`)**.
- **Interactive API Docs (`GET /docs`):** Built-in Swagger UI accessible directly from the app header.

## Tech Stack
- **Backend:** Python, FastAPI, Uvicorn
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (`index.html`)
- **Embeddings & Similarity:** `sentence-transformers` (`all-MiniLM-L6-v2`), `numpy`
- **Vector Database:** MongoDB Atlas (`$vectorSearch`)
- **LLM Generation:** Google GenAI SDK (`gemini-3.5-flash-lite`)
- **PDF & Environment Management:** `pypdf`, `langchain-text-splitters`, `python-dotenv`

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
Create a `.env` file in the project root folder:
```env
MONGO_URI=your_mongodb_connection_string
GEMINI_API_KEY=your_gemini_api_key
```

### 5. Run the Application
```bash
uvicorn main:app --reload
```
Your browser will automatically open **`http://localhost:8000`** with the Chat UI ready to use.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive PDF Chat UI (`index.html`) |
| `GET` | `/docs` | Interactive FastAPI Swagger API documentation |
| `POST` | `/upload` | Upload a PDF file to extract, chunk, embed, and store vectors |
| `GET` | `/query?question=...` | Ask a question and receive a Gemini-generated answer + top 3 source chunks |
