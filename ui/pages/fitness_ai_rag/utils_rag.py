import os
import json
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = DATA_DIR / "faiss_index"

INDEX_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# -------------------------------
# Embedding
# -------------------------------
def embed_text(texts):
    if isinstance(texts, str):
        texts = [texts]
    return EMBED_MODEL.encode(texts, convert_to_numpy=True)


# -------------------------------
# FAISS index helpers
# -------------------------------
def load_faiss_index():
    index_path = INDEX_DIR / "faiss.index"
    meta_path = INDEX_DIR / "metadata.json"

    if not index_path.exists() or not meta_path.exists():
        return None, None

    index = faiss.read_index(str(index_path))

    with open(meta_path, "r") as f:
        metadata = json.load(f)

    return index, metadata


def save_faiss_index(index, metadata):
    index_path = INDEX_DIR / "faiss.index"
    meta_path = INDEX_DIR / "metadata.json"

    faiss.write_index(index, str(index_path))

    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)


# -------------------------------
# Chunking
# -------------------------------
def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

    return chunks
