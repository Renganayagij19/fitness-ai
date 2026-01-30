# ui/pages/fitness_ai_rag/rag_server.py
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import json
from pathlib import Path

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "data" / "faiss_index"

# ---------- load model + index ----------
print("🔹 Loading SentenceTransformer model...")
MODEL = SentenceTransformer("all-MiniLM-L6-v2")

index_path = INDEX_DIR / "faiss.index"
meta_path = INDEX_DIR / "metadata.json"

if not index_path.exists():
    raise RuntimeError(f"FAISS index not found at {index_path}")

if not meta_path.exists():
    raise RuntimeError(f"metadata.json not found at {meta_path}")

print(f"🔹 Loading FAISS index from {index_path}")
INDEX = faiss.read_index(str(index_path))

with open(meta_path, "r", encoding="utf-8") as f:
    METADATA = json.load(f)

print("✅ RAG server ready.")


class SearchReq(BaseModel):
    query: str
    k: int = 3


class SummaryReq(BaseModel):
    query: str
    k: int = 3
    model: str = "llama3"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search_embeddings(req: SearchReq):
    try:
        q_emb = MODEL.encode([req.query])
        distances, ids = INDEX.search(q_emb, req.k)

        results = []
        for idx, score in zip(ids[0], distances[0]):
            if idx == -1:
                continue
            item = METADATA[str(idx)]
            item["score"] = float(score)
            results.append(item)

        return {"results": results}
    except Exception as e:
        # This is what becomes your “Internal Server Error”
        print("❌ /search failed:", repr(e))
        return {"error": str(e)}


@app.post("/summary")
def summary(req: SummaryReq):
    try:
        q_emb = MODEL.encode([req.query])
        distances, ids = INDEX.search(q_emb, req.k)

        context = []
        for idx in ids[0]:
            if idx == -1:
                continue
            context.append(METADATA[str(idx)]["text"])

        combined = "\n\n".join(context)

        summary_text = f"""
User query: {req.query}

Top {req.k} evidence:
{combined}

Summary:
{combined[:400]}...
        """.strip()

        return {"summary": summary_text}
    except Exception as e:
        print("❌ /summary failed:", repr(e))
        return {"error": str(e)}