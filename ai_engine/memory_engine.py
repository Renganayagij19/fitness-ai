from langchain_ollama import OllamaLLM
from langchain_community.chat_message_histories import ChatMessageHistory

# ✅ Initialize Ollama model
llm = OllamaLLM(model="llama3")

# ✅ Initialize memory
chat_history = ChatMessageHistory()

def chat_with_memory(user_input: str):
    """
    AI Fitness Coach with persistent conversational memory
    Compatible with LangChain v1.0+
    """

    # Rebuild past conversation from memory
    past_conversation = "\n".join(
        f"{m.type.capitalize()}: {m.content}" for m in chat_history.messages
    )

    # AI prompt with context
    prompt = f"""
    You are Reni’s personalized AI fitness coach.
    Remember previous chats and give consistent, evidence-based fitness advice.

    Past conversation:
    {past_conversation}

    User: {user_input}
    AI:"""

    # Get AI response
    ai_reply = llm.invoke(prompt)

    # Save user + AI message to memory
    chat_history.add_user_message(user_input)
    chat_history.add_ai_message(ai_reply)

    return ai_reply
