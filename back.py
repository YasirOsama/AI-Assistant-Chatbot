from pydantic import BaseModel
from typing import List
from fastapi import FastAPI
from test import get_response_from_ai_agent  # Make sure `test.py` exists and has this function

class Request(BaseModel):  # Typo fixed: `Resquest` ➜ `Request`
    model_name: str
    model_provider: str
    system_prompt: str
    messages: List[str]
    allow_search: bool

app = FastAPI(title="King is Back")

ALLOWED_MODEL_NAMES = [
    "llama3-70b-8192", 
    "mixtral-8x7b-32768", 
    "llama-3.3-70b-versatile", 
    "gemini-1.5-flash"
]

@app.post('/chat')  # Decorator must be followed by function definition
def chat(request: Request):
    """
    API Endpoint to interact with the Chatbot using LangGraph and search tools.
    It dynamically selects the model specified in the request.
    """
    if request.model_name not in ALLOWED_MODEL_NAMES:
        return {"error": "Invalid model name. Kindly select a valid AI model"}

    # Extract inputs
    llm_id = request.model_name
    query = request.messages[-1]
    allow_search = request.allow_search
    system_prompt = request.system_prompt
    provider = request.model_provider

    # Call external function
    resp = get_response_from_ai_agent(llm_id, query, allow_search, provider, system_prompt)

    # Return the response from the AI agent
    return {"response": resp}
  