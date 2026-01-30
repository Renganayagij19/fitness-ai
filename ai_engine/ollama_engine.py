from langchain.memory import ConversationBufferMemory
from langchain.llms import Ollama

memory = ConversationBufferMemory()
llm = Ollama(model="llama3")

def generate_ai_explanation(user_input, prediction):
    """
    Generates a contextual AI explanation with memory.
    """
    prompt = f"""
    You are a personal AI fitness coach.
    User: {user_input}
    AI Prediction: {prediction}
    Explain the plan in 3 sentences, friendly tone.
    """
    memory.save_context({"user": str(user_input)}, {"ai": str(prediction)})
    response = llm(prompt)
    return response
