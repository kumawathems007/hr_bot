# app.py
# Streamlit frontend for the HR assistant chatbot.

import streamlit as st
import requests

# URL for the FastAPI backend
API_URL = "http://localhost:8000"

st.set_page_config(page_title="HR Assistant Chatbot", layout="wide")

st.title("🤖 HR Assistant Chatbot")
st.markdown("---")
st.markdown(
    """
    Hello! I'm your HR assistant. Ask me anything about our employees, like:
    - "Find Python developers with 3+ years experience"
    - "Who has worked on healthcare projects?"
    - "Suggest people for a React Native project"
    - "Find developers who know both AWS and Docker"
    """
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("What would you like to know?"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Get response from the FastAPI backend
    try:
        response = requests.post(f"{API_URL}/chat", json={"query": prompt})
        response.raise_for_status() # Raise an exception for bad status codes
        ai_response_content = response.json().get("response", "Sorry, an error occurred.")
    except requests.exceptions.ConnectionError:
        ai_response_content = "Connection error: The backend API is not running. Please start the FastAPI server."
    except Exception as e:
        ai_response_content = f"An unexpected error occurred: {e}"

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        st.markdown(ai_response_content)
    
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": ai_response_content})


