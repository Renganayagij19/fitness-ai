# ui/pages/11_ai_coach.py
"""
AI Coach page for Streamlit.

Features:
 - Chatbot mode (persistent chat history in session_state)
 - RAG search (research evidence)
 - LLM summary (calls rag_summary)
 - Defensive error handling / fallbacks
 - Clean layout with expandable sections
"""

import streamlit as st
import json
import requests
from typing import Any, Dict, Optional

st.set_page_config(page_title="AI Coach", layout="wide")

# -----------------------
# Try import shared helpers first (preferred)
# -----------------------
try:
    # your project earlier used `from ui.shared import rag_search, rag_summary, require_login, sidebar_menu`
    # Attempt both `ui.shared` and local `shared` (depending on PATH)
    try:
        from ui.shared import rag_search, rag_summary, require_login, sidebar_menu  # type: ignore
    except Exception:
        from shared import rag_search, rag_summary, require_login, sidebar_menu  # type: ignore
    HAS_SHARED = True
except Exception:
    HAS_SHARED = False
    rag_search = None
    rag_summary = None
    require_login = None
    sidebar_menu = None

# -----------------------
# Fallback HTTP helper functions
# -----------------------
# These will try local endpoints that we've used during development:
# - RAG server (fastapi): http://127.0.0.1:9000/search and /summary
# - Django API (if you use /api/* endpoints on port 8000)
def http_rag_search(query: str, k: int = 3, host: str = "http://127.0.0.1:9000") -> Dict[str, Any]:
    url = f"{host}/search"
    payload = {"query": query, "k": k}
    try:
        resp = requests.post(url, json=payload, timeout=8)
        return resp.json()
    except Exception as e:
        return {"error": f"rag_search_http_failed: {e}"}

def http_rag_summary(query: str, k: int = 3, host: str = "http://127.0.0.1:9000") -> Dict[str, Any]:
    url = f"{host}/summary"
    payload = {"query": query, "k": k}
    try:
        resp = requests.post(url, json=payload, timeout=16)
        return resp.json()
    except Exception as e:
        return {"error": f"rag_summary_http_failed: {e}"}

# -----------------------
# Safe wrappers around rag_search / rag_summary
# -----------------------
def safe_rag_search(query: str, k: int = 3) -> Dict[str, Any]:
    """
    Try shared.rag_search if available, otherwise fallback to HTTP local server.
    Return dict with either 'results' or 'error'.
    """
    if HAS_SHARED and rag_search is not None:
        try:
            # some shared.rag_search might return tuple (res, code)
            result = rag_search(query)  # try single-arg signature
            # If it returns a tuple (res, code), unpack sensibly
            if isinstance(result, tuple) and len(result) >= 1:
                res = result[0]
                # if res is json string, try to parse
                try:
                    if isinstance(res, str):
                        res = json.loads(res)
                except Exception:
                    pass
                return res if isinstance(res, dict) else {"results": res}
            if isinstance(result, dict):
                return result
            return {"results": result}
        except TypeError:
            # fallback signature rag_search(query, k)
            try:
                result = rag_search(query, k)
                if isinstance(result, tuple) and len(result) >= 1:
                    res = result[0]
                    try:
                        if isinstance(res, str):
                            res = json.loads(res)
                    except Exception:
                        pass
                    return res if isinstance(res, dict) else {"results": res}
                if isinstance(result, dict):
                    return result
                return {"results": result}
            except Exception as e:
                return {"error": f"shared_rag_search_failed: {e}"}
        except Exception as e:
            return {"error": f"shared_rag_search_failed: {e}"}
    # fallback to http
    return http_rag_search(query, k)

def safe_rag_summary(query: str, k: int = 3) -> Dict[str, Any]:
    """
    Try shared.rag_summary if available, otherwise fallback to HTTP local server.
    """
    if HAS_SHARED and rag_summary is not None:
        try:
            result = rag_summary(query)  # maybe returns (res, code) or dict
            if isinstance(result, tuple) and len(result) >= 1:
                res = result[0]
                try:
                    if isinstance(res, str):
                        res = json.loads(res)
                except Exception:
                    pass
                return res if isinstance(res, dict) else {"summary": res}
            if isinstance(result, dict):
                return result
            return {"summary": result}
        except TypeError:
            try:
                result = rag_summary(query, k)
                if isinstance(result, tuple) and len(result) >= 1:
                    res = result[0]
                    try:
                        if isinstance(res, str):
                            res = json.loads(res)
                    except Exception:
                        pass
                    return res if isinstance(res, dict) else {"summary": res}
                if isinstance(result, dict):
                    return result
                return {"summary": result}
            except Exception as e:
                return {"error": f"shared_rag_summary_failed: {e}"}
        except Exception as e:
            return {"error": f"shared_rag_summary_failed: {e}"}
    return http_rag_summary(query, k)

# -----------------------
# Chat message utilities
# -----------------------
def add_chat_message(role: str, text: str) -> None:
    if "ai_chat_history" not in st.session_state:
        st.session_state.ai_chat_history = []
    st.session_state.ai_chat_history.append({"role": role, "text": text})

def clear_chat() -> None:
    st.session_state.ai_chat_history = []

# -----------------------
# Page layout
# -----------------------
if require_login:
    try:
        require_login()
    except Exception:
        pass

if sidebar_menu:
    try:
        sidebar_menu()
    except Exception:
        pass

st.title("🤖 AI Fitness Coach")
st.write("Ask questions about fitness, supplements, your InBody report, or research evidence.")

# prepare session state
if "ai_chat_history" not in st.session_state:
    st.session_state.ai_chat_history = []
if "last_rag" not in st.session_state:
    st.session_state.last_rag = None
if "last_summary" not in st.session_state:
    st.session_state.last_summary = None

# -----------------------
# Chat input area & buttons
# -----------------------
col1, col2 = st.columns([3, 1])
with col1:
    user_question = st.text_area("Your question:", height=140, key="ai_question", placeholder="e.g. 'Is creatine safe for women?' or 'What dose of whey should I take for hypertrophy?'")
with col2:
    st.write("")  # spacing
    st.write("")
    if st.button("🔎 Search Research Papers (RAG)"):
        if not user_question or len(user_question.strip()) < 3:
            st.warning("Please enter a query first.")
        else:
            st.info("Running RAG search...")
            rag_res = safe_rag_search(user_question, k=3)
            st.session_state.last_rag = rag_res
            add_chat_message("user", user_question)
            add_chat_message("system", f"RAG search returned {('error' in rag_res)} result")
            st.success("RAG search finished.")
    if st.button("🧠 AI Summary (LLM)"):
        if not user_question or len(user_question.strip()) < 3:
            st.warning("Please enter a query first.")
        else:
            st.info("Running LLM summary...")
            sum_res = safe_rag_summary(user_question, k=3)
            st.session_state.last_summary = sum_res
            add_chat_message("user", user_question)
            add_chat_message("assistant_summary", sum_res.get("summary", str(sum_res)))
            st.success("Summary finished.")

# Chat mode: simple conversation box with history and input
st.markdown("---")
st.subheader("💬 Chatbot")
chat_col_left, chat_col_right = st.columns([3, 1])
with chat_col_left:
    # display conversation
    if st.session_state.ai_chat_history:
        for msg in st.session_state.ai_chat_history:
            role = msg.get("role", "user")
            text = msg.get("text", "")
            if role == "user":
                st.markdown(f"**You:** {text}")
            elif role == "system":
                st.info(text)
            elif role == "assistant_summary":
                st.success("**LLM Summary:**")
                st.write(text)
            else:
                st.write(f"**{role}:** {text}")
    else:
        st.info("No conversation yet. Use the fields above to run RAG or generate a summary, or type a message and press 'Send'.")

with chat_col_right:
    new_msg = st.text_input("Send message to coach (chat mode)", key="chat_send")
    if st.button("Send"):
        if new_msg and len(new_msg.strip()) > 0:
            add_chat_message("user", new_msg)
            # We'll attempt to call rag_summary for a helpful reply (or fallback)
            reply = None
            try:
                sr = safe_rag_summary(new_msg, k=2)
                # If summary exists, use it as reply; otherwise do simple echoify answer
                if "summary" in sr and sr.get("summary"):
                    reply = sr.get("summary")
                elif "error" in sr:
                    reply = f"RAG/LLM error: {sr.get('error')}"
                else:
                    reply = "I couldn't generate a summary; try a shorter / clearer question."
            except Exception as e:
                reply = f"Assistant error: {e}"
            add_chat_message("assistant", reply)
            st.experimental_rerun()
    if st.button("Clear chat"):
        clear_chat()
        st.experimental_rerun()

# -----------------------
# Collapsible sections for evidence + summary
# -----------------------
st.markdown("---")
col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("📄 Research Evidence:")
    if st.session_state.last_rag is None:
        st.info("No RAG search run yet.")
    else:
        rag = st.session_state.last_rag
        if isinstance(rag, dict) and rag.get("error"):
            st.error(json.dumps(rag, indent=2))
        else:
            # try to present results nicely
            try:
                # If 'results' key present and is list of items with 'text' or 'text_snippet'
                results = rag.get("results") if isinstance(rag, dict) else rag
                if isinstance(results, list):
                    for i, it in enumerate(results[:8]):
                        # each item could be a dict or string
                        if isinstance(it, dict):
                            title = it.get("source", it.get("title", f"doc {i+1}"))
                            snippet = it.get("text_snippet", it.get("text", ""))
                            st.markdown(f"**{i+1}. {title}**")
                            st.write(snippet)
                        else:
                            st.markdown(f"**{i+1}.**")
                            st.write(str(it))
                else:
                    # present raw
                    st.json(results)
            except Exception as e:
                st.write("Could not parse RAG results cleanly. Raw:")
                st.json(rag)

with col_right:
    st.subheader("🧾 LLM Summary:")
    if st.session_state.last_summary is None:
        st.info("No LLM summary generated yet.")
    else:
        summary = st.session_state.last_summary
        if isinstance(summary, dict):
            if summary.get("error"):
                st.error(json.dumps(summary, indent=2))
            else:
                # prefer "summary" key
                s = summary.get("summary") or summary.get("data") or summary
                if isinstance(s, str):
                    st.success(s)
                else:
                    st.json(s)
        else:
            st.write(summary)

# -----------------------
# Small note about fallbacks / troubleshooting
# -----------------------
st.markdown("---")
st.info("If RAG/LLM returns errors, ensure your RAG server (FastAPI) is running at port 9000 or your `shared` helpers are available. This page will gracefully show server errors here.")

# -----------------------
# END
# -----------------------
