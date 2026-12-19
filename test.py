from app.db import init
from app.services.llm import respond

output = respond("You are a helpful assistant.", "What is the capital of France?")
print("Response from LLM:", output)