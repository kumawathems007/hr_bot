# main.py
# FastAPI backend for the HR assistant chatbot, now with Gemini integration.

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any

from rag import RAGSystem
from data import employees_data

# Initialize the FastAPI app
app = FastAPI(
    title="HR Assistant Chatbot API",
    description="An API to handle employee queries using a RAG system.",
    version="1.0.0"
)

# Initialize the RAG system
rag_system = RAGSystem()

# Pydantic model for the chat request
class ChatRequest(BaseModel):
    query: str

# Pydantic model for the employee search response
class EmployeeSearchResponse(BaseModel):
    employees: List[Dict[str, Any]]

# A simple root endpoint for health checks
@app.get("/")
def read_root():
    return {"message": "Welcome to the HR Assistant API!"}

# GET endpoint for direct employee search
@app.get("/employees/search", response_model=EmployeeSearchResponse)
async def search_employees(query: str):
    """
    Search for employees based on a natural language query.
    """
    try:
        retrieved_employees = rag_system.retrieve_employees(query)
        if not retrieved_employees:
            raise HTTPException(status_code=404, detail="No employees found matching the query.")
        return {"employees": retrieved_employees}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")

# POST endpoint for the chatbot conversation
@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Handles a user's chat query and provides a natural language response
    using a full RAG pipeline with a generative AI.
    """
    try:
        # Step 1: Retrieval
        retrieved_employees = rag_system.retrieve_employees(request.query, top_k=3)
        
        # Step 2: Augmentation & Generation
        # This is now an async call to the Gemini API
        response = await rag_system.generate_response(request.query, retrieved_employees)
        
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")
