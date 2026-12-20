import os
import webbrowser
import numpy as np
from dotenv import load_dotenv
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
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

app = FastAPI(lifespan=lifespan, title="AI PDF Chatbot (RAG)")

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

# 3. Serve the clean Chat UI at http://localhost:8000/
@app.get("/", include_in_schema=False)
def serve_chat_ui():
    return FileResponse("index.html")

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        reader = PdfReader(file.file)
        raw_text = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                raw_text += text + "\n"

        clean_raw_text = "".join(
            ch for ch in raw_text.encode("utf-8", "ignore").decode("utf-8")
            if ch.isprintable() or ch in "\n\t"
        ).strip()

        if not clean_raw_text:
            return {"error": "The uploaded PDF contains no extractable text."}

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_text(clean_raw_text)

        documents_to_insert = []
        for i, chunk in enumerate(chunks):
            clean_chunk = str(chunk).strip()
            if not clean_chunk:
                continue
            vector = embedding_model.encode(clean_chunk).tolist()
            documents_to_insert.append({
                "filename": file.filename,
                "chunk_id": i,
                "text": clean_chunk,
                "vector": vector
            })

        if not documents_to_insert:
            return {"error": "No valid text chunks could be extracted from this PDF."}

        collection.delete_many({})
        collection.insert_many(documents_to_insert)

        return {
            "filename": file.filename,
            "total_chunks": len(documents_to_insert),
            "message": f"Successfully processed and stored {len(documents_to_insert)} text chunks!"
        }
    except Exception as e:
        return {"error": str(e)}

@app.get("/query")
def query_pdf(question: str):
    try:
        clean_question = str(question).strip()
        query_vector = embedding_model.encode(clean_question).tolist()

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

        # Instant fallback if MongoDB Atlas is still indexing freshly uploaded chunks
        if not results:
            all_docs = list(collection.find({}, {"_id": 0, "filename": 1, "text": 1, "vector": 1}))
            if all_docs:
                q_vec = np.array(query_vector)
                scored = []
                for doc in all_docs:
                    d_vec = np.array(doc["vector"])
                    denom = np.linalg.norm(q_vec) * np.linalg.norm(d_vec)
                    score = float(np.dot(q_vec, d_vec) / denom) if denom else 0.0
                    scored.append({
                        "filename": doc["filename"],
                        "text": doc["text"],
                        "score": score
                    })
                scored.sort(key=lambda x: x["score"], reverse=True)
                results = scored[:3]

        if not results:
            return {"answer": "No PDF has been uploaded yet. Please upload a PDF first."}

        context = "\n\n".join([r["text"] for r in results])
        prompt = f"""Answer the user's question clearly and briefly using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {clean_question}
Answer:"""

        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )

        return {
            "question": clean_question,
            "answer": response.text.strip(),
            "sources": results
        }
    except Exception as e:
        return {"error": str(e)}
