import os
import webbrowser
from dotenv import load_dotenv
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import RedirectResponse
from pymongo import MongoClient
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from google import genai

load_dotenv()

@asynccontextmanager
async def lifespan(app: FastAPI):
    webbrowser.open("http://localhost:8000")
    yield

app = FastAPI(lifespan=lifespan)

# Redirect root (http://localhost:8000) directly to /docs
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

# 1. Connect to MongoDB Atlas (loads MONGO_URI from your .env file)
MONGO_URI = os.getenv("MONGO_URI", "")
client = MongoClient(MONGO_URI)
db = client["pdf_chat_db"]
collection = db["chunks"]

# 2. Load the free local embedding model & Gemini client (loads GEMINI_API_KEY from .env)
print("Loading AI Embedding Model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
gemini_client = genai.Client()
print("Model loaded successfully!")

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        reader = PdfReader(file.file)
        raw_text = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                raw_text += text + "\n"

        if not raw_text.strip():
            return {"error": "The uploaded PDF contains no extractable text."}

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_text(raw_text)

        documents_to_insert = []
        for i, chunk in enumerate(chunks):
            clean_chunk = str(chunk).replace("\x00", "").strip()
            if not clean_chunk:
                continue
            vector = embedding_model.encode(clean_chunk).tolist()
            documents_to_insert.append({
                "filename": file.filename,
                "chunk_id": i,
                "text": clean_chunk,
                "vector": vector
            })

        collection.insert_many(documents_to_insert)

        return {
            "filename": file.filename,
            "total_chunks": len(chunks),
            "message": f"Successfully processed and stored {len(chunks)} text chunks!"
        }
    except Exception as e:
        return {"error": str(e)}

@app.get("/query")
def query_pdf(question: str):
    try:
        query_vector = embedding_model.encode(question).tolist()

        pipeline = [
            {
                "$vectorSearch": {
                    "index": "vector_index",
                    "path": "vector",
                    "queryVector": query_vector,
                    "numCandidates": 10,
                    "limit": 3
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "filename": 1,
                    "text": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]
        results = list(collection.aggregate(pipeline))

        if not results:
            return {"answer": "No relevant information found in the uploaded PDFs."}

        context = "\n\n".join([r["text"] for r in results])
        prompt = f"""Answer the user's question clearly and briefly using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}
Answer:"""

        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )

        return {
            "question": question,
            "answer": response.text.strip(),
            "sources": results
        }
    except Exception as e:
        return {"error": str(e)}
