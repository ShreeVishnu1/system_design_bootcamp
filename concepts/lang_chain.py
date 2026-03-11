import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(ENV_PATH)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv("GEMINI_MODEL")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")
#if not GEMINI_BASE_URL:
 #   raise ValueError("GEMINI_BASE_URL not found in .env file")
if not GEMINI_MODEL:
    raise ValueError("GEMINI_MODEL not found in .env file")

client = ChatOpenAI(
    api_key=GEMINI_API_KEY,
    model=GEMINI_MODEL,
    temperature=0.7
)

response = client.invoke([
    { "role": "system", 
      "content": "You are a helpful farm assistant." },
    { "role": "user", 
      "content": "Explain  what is Tomato late blight and how to prevent it." }
])

print(response.content)


prompt_input = """Explain what what is Tomato late blight and how to prevent it. limit it to 100 words."""
response = client.invoke(prompt_input)

print("--------------------------------")

print(response.content)
