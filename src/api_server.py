from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
from sqlalchemy import create_engine
from ollama_engine import ollama_recommendation
from rag_engine import get_evidence
import os

app = Flask(__name__)
CORS(app)

# SQLite DB for users
engine = create_engine('sqlite:///../db.sqlite3')

model_path = "../models"
goal_model = joblib.load(f"{model_path}/goal_model.pkl")
dosage_model = joblib.load(f"{model_path}/dosage_model.pkl")
scaler = joblib.load(f"{model_path}/scaler.pkl")
feature_cols = joblib.load(f"{model_path}/feature_columns.pkl")

@app.route('/api/register', methods=['POST'])
def register():
    data = request.json
    df = pd.DataFrame([data])
    df.to_sql("users", con=engine, if_exists="append", index=False)
    return jsonify({"message": "User registered successfully!"})

@app.route('/api/login', methods=['POST'])
def login():
    data = request.json
    users = pd.read_sql("SELECT * FROM users", con=engine)
    user = users[(users['email'] == data['email']) & (users['password'] == data['password'])]
    if not user.empty:
        return jsonify({"status": "success", "user": user.to_dict(orient='records')[0]})
    return jsonify({"status": "fail", "message": "Invalid credentials"}), 401

@app.route('/api/predict', methods=['POST'])
def predict():
    user_data = request.json
    df = pd.DataFrame([user_data])
    X = scaler.transform(df[feature_cols])
    predicted_goal = goal_model.predict(X)[0]
    dosage_value = dosage_model.predict(X)[0]

    # Ollama personalized advice
    ai_result = ollama_recommendation(user_data)
    return jsonify({
        "predicted_goal": predicted_goal,
        "recommended_dosage": dosage_value,
        "ai_recommendation": ai_result
    })

@app.route('/api/chat', methods=['POST'])
def chat():
    query = request.json.get("query")
    evidence = get_evidence(query)
    return jsonify({"query": query, "evidence": evidence})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
