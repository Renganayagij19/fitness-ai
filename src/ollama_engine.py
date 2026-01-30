import requests
import json

OLLAMA_URL = "http://localhost:11434/api/generate"

def ollama_recommendation(user_profile):
    prompt = f"""
    You are a professional AI Fitness Coach.
    Based on this user profile:
    {json.dumps(user_profile, indent=2)}
    
    Provide:
    1. Personalized fitness goal
    2. Recommended supplement dosages (Creatine, Whey Protein, BCAA, Multivitamin)
    3. Brief scientific evidence with reference
    4. 3 best workouts suitable for this user
    Return in JSON format.
    """

    data = {"model": "llama3", "prompt": prompt}

    try:
        r = requests.post(OLLAMA_URL, json=data)
        result = r.json().get("response", "{}")
        return json.loads(result)
    except Exception as e:
        return {"error": str(e)}
