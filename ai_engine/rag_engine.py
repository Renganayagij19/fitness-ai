"""
ai_engine/rag_engine.py
------------------------

This module handles retrieval-augmented generation (RAG) for Fitness AI.
It connects to Ollama (local LLM) or uses a fallback evidence base
if Ollama is not available.

Functions:
- get_evidence(query: str) -> list[str]
"""

import os
import subprocess
import json
import requests

# ==============================
# 🔹 Ollama Configuration
# ==============================
OLLAMA_BASE_URL = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:latest")


# ==============================
# 🔹 Core Function
# ==============================

def get_evidence(query: str):
    """
    Returns a list of evidence sentences related to a fitness/supplement query.

    Tries Ollama first. Falls back to static knowledge if unavailable.
    """
    try:
        # Check if Ollama server is running
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        if resp.status_code == 200:
            print("✅ Ollama detected — generating evidence...")

            # Prepare LLM prompt
            prompt = f"""
            You are a scientific fitness assistant.
            Based on exercise science, summarize evidence-based supplement dosage for the following query:
            "{query}"

            Include only concise, research-backed statements with citations.
            """

            payload = {"model": OLLAMA_MODEL, "prompt": prompt}
            response = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, stream=False, timeout=60)

            if response.status_code == 200:
                data = response.text.strip()
                # Ollama streams JSONL chunks — clean it
                lines = [json.loads(l) for l in data.split("\n") if l.strip().startswith("{")]
                combined_text = " ".join([x.get("response", "") for x in lines])
                # Return short bullet points
                evidences = [e.strip() for e in combined_text.split(". ") if e]
                return evidences[:3] if evidences else ["Ollama returned empty response."]
        else:
            print("⚠️ Ollama not reachable, using fallback evidence.")
    except Exception as e:
        print(f"⚠️ Ollama error: {e}")

    # ==============================
    # 🔹 Fallback Evidence (Static)
    # ==============================
    fallback_evidence = [
        "Creatine (3–5 g/day) shown to increase muscle strength and lean mass. [Wackerhage et al., 2021]",
        "Protein intake of 1.6–2.2 g/kg/day supports muscle hypertrophy. [Morton et al., 2018]",
        "Hydration of 2.5–3.0 L/day improves recovery and performance.",
        "Beta-alanine (4–6 g/day) may enhance endurance and high-intensity performance.",
    ]

    return fallback_evidence