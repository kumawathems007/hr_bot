# rag.py
# Core RAG system for retrieving and generating responses, now with Gemini integration.

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any
import requests
import json
import asyncio

from data import employees_data

class RAGSystem:
    """
    A Retrieval-Augmented Generation (RAG) system for HR queries,
    using semantic search for retrieval and a Gemini API for generation.
    """
    def __init__(self):
        """Initializes the RAG system, loads data, and creates embeddings."""
        print("Initializing RAG system...")
        self.employees = employees_data
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.employee_profiles = self._create_employee_profiles()
        self.employee_embeddings = self._create_embeddings(self.employee_profiles)
        print("RAG system initialized successfully.")
        
        # NOTE: For deployment, use environment variables to store the API key.
        # This is a placeholder. Replace with your actual key.
        self.api_key = "AIzaSyC4s6j0VoWnx0Z-eLXxzrcleSNmTwfNmt8"
        self.api_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent"

    def _create_employee_profiles(self) -> List[str]:
        """
        Creates a text profile for each employee for embedding.
        The profile combines key information into a single string.
        """
        profiles = []
        for emp in self.employees:
            profile_text = (
                f"Employee name: {emp['name']}. "
                f"Skills: {', '.join(emp['skills'])}. "
                f"Experience: {emp['experience_years']} years. "
                f"Past projects: {', '.join(emp['projects'])}. "
                f"Availability: {emp['availability']}."
            )
            profiles.append(profile_text)
        return profiles

    def _create_embeddings(self, profiles: List[str]) -> np.ndarray:
        """
        Generates sentence embeddings for each employee profile.
        """
        return self.model.encode(profiles)

    def retrieve_employees(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieves the top_k most relevant employees based on a semantic search.
        
        Args:
            query: The user's natural language query.
            top_k: The number of top results to return.

        Returns:
            A list of employee dictionaries.
        """
        query_embedding = self.model.encode([query])
        similarities = cosine_similarity(query_embedding, self.employee_embeddings)
        
        # Get indices of the most similar employees
        top_k_indices = np.argsort(similarities[0])[-top_k:][::-1]
        
        # Retrieve the employee data using the indices
        retrieved_employees = [self.employees[i] for i in top_k_indices]
        
        return retrieved_employees

    async def generate_response(self, query: str, employees: List[Dict[str, Any]]) -> str:
        """
        Generates a natural language response using the Gemini API.
        The retrieved employee data is used as context for the LLM.

        Args:
            query: The user's natural language query.
            employees: A list of retrieved employee dictionaries.

        Returns:
            A string containing the generated response from the LLM.
        """
        # Create a detailed prompt for the LLM
        employee_details = "\n".join([json.dumps(emp) for emp in employees])
        
        prompt = (
            f"You are an HR assistant chatbot. Your task is to respond to a user's query "
            f"using only the provided employee data. Do not make up any information. "
            f"The user's query is: '{query}'. "
            f"Here is the list of relevant employees in JSON format:\n\n{employee_details}\n\n"
            f"Please provide a helpful and friendly response, summarizing the details of the employees found. "
            f"Format the output clearly and professionally, including name, skills, experience, and availability."
        )

        headers = {
            'Content-Type': 'application/json',
        }

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}]
                }
            ]
        }

        params = {'key': self.api_key}

        try:
            # Using a simple requests.post for demonstration. For production,
            # consider an async http client like `aiohttp` or `httpx`.
            response = requests.post(
                f"{self.api_url}?key={self.api_key}",
                headers=headers,
                json=payload
            )
            response.raise_for_status()
            
            result = response.json()
            generated_text = result['candidates'][0]['content']['parts'][0]['text']
            return generated_text
        except requests.exceptions.RequestException as e:
            print(f"API request failed: {e}")
            return "Sorry, I couldn't connect to the generative AI service at the moment."
        except (KeyError, IndexError) as e:
            print(f"Unexpected API response format: {e}")
            return "Sorry, there was an issue processing the AI's response."
