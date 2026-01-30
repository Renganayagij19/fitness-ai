# ui/pages/fitness_ai_rag/ingest.py
import os, json, math
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from pathlib import Path
import textract  # pip install textract (or use pdfminer.six)

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
PDF_DIR = DATA_DIR / "pdfs"
TXT_DIR = DATA_DIR / "txt"
FAISS_DIR = DATA_DIR / "faiss_index"
FAISS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

def read_pdf_text(path):
    # textract supports many formats; fallback to simple open for txt
    try:
        txt = textract.process(str(path)).decode("utf-8", errors="ignore")
    except Exception:
        try:
            txt = Path(path).read_text(encoding="utf-8", errors="ignore")
        except:
            txt = ""
    return txt

def chunk_text(text, chunk_size=500, overlap=50):
    tokens = text.split()
    chunks = []
    i = 0
    while i < len(tokens):
        chunk = " ".join(tokens[i:i+chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

def build_index():
    docs = []
    for p in list(PDF_DIR.glob("**/*")) + list(TXT_DIR.glob("**/*")):
        if p.is_file():
            txt = read_pdf_text(p)
            if not txt.strip():
                continue
            chunks = chunk_text(txt, chunk_size=400, overlap=50)
            for j, c in enumerate(chunks):
                docs.append({"source": str(p.name), "text": c, "chunk_id": j})

    if not docs:
        print("No documents found in data/pdfs or data/txt")
        return

    texts = [d["text"] for d in docs]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    d = embeddings.shape[1]

    index = faiss.IndexFlatL2(d)
    index = faiss.IndexIDMap(index)  # allow storing indices
    ids = np.arange(len(embeddings)).astype("int64")
    index.add_with_ids(embeddings.astype("float32"), ids)

    faiss.write_index(index, str(FAISS_DIR / "faiss.index"))
    with open(FAISS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    print(f"Built index with {len(docs)} chunks")

if __name__ == "__main__":
    build_index()
