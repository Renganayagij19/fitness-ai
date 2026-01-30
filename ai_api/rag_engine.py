# ai_api/rag_engine.py
"""
Simple RAG engine wrapper:
 - Expects a FAISS index in ui/pages/fitness_ai_rag/data/faiss_index/faiss.index
 - Metadata JSON at same folder metadata.json mapping index -> {source, text}
 - Uses sentence-transformers to embed queries
If index/metadata missing, returns helpful error messages.
"""

from pathlib import Path
import json
import numpy as np

BASE = Path(__file__).resolve().parent.parent
INDEX_DIR = BASE / "ui" / "pages" / "fitness_ai_rag" / "data" / "faiss_index"
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
METADATA_PATH = INDEX_DIR / "metadata.json"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def get_embedding_fn():
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise ImportError("sentence-transformers not installed: " + str(e))
    model = SentenceTransformer(EMBED_MODEL_NAME)
    return model.encode

def search(query: str, k: int = 3):
    # load index & metadata
    if not FAISS_INDEX_PATH.exists() or not METADATA_PATH.exists():
        return {"error": "FAISS index or metadata not found. Run ingestion routine first."}

    import faiss
    import json
    idx = faiss.read_index(str(FAISS_INDEX_PATH))
    metadata = json.load(open(METADATA_PATH, "r", encoding="utf-8"))

    embed_fn = get_embedding_fn()
    q_emb = embed_fn([query])
    q_emb = np.array(q_emb).astype("float32")
    D, I = idx.search(q_emb, k)
    results = []
    for dist, idxid in zip(D[0], I[0]):
        if idxid < 0:
            continue
        meta = metadata.get(str(int(idxid)), {})
        results.append({
            "id": int(idxid),
            "score": float(dist),
            "source": meta.get("source"),
            "text_snippet": meta.get("text")[:800]
        })
    return {"query": query, "results": results}

def get_evidence(query: str, k: int = 3):
    # returns a list of text snippets
    out = search(query, k=k)
    if "error" in out:
        return out
    return [r["text_snippet"] for r in out["results"]]
