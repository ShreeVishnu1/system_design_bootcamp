
import os
from dotenv import load_dotenv
from openai import OpenAI


ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(ENV_PATH)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
#GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")
#if not GEMINI_BASE_URL:
    #raise ValueError("GEMINI_BASE_URL not found in .env file")
if not GEMINI_MODEL:
    raise ValueError("GEMINI_MODEL not found in .env file")

client = OpenAI(
    api_key=GEMINI_API_KEY,
    
)

completion = client.chat.completions.create(
  model=GEMINI_MODEL,
  messages=[
    { "role": "system", 
      "content": "You are a helpful AI assistant." },
    { "role": "user", 
      "content": "Explain  what is Tomato late blight and how to prevent it." }
  ],
  temperature=0.7
)

print(completion.choices[0].message.content)