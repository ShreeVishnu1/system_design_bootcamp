import os
from dotenv import load_dotenv
from google.genai import Client

# load variables from rag/.env (same directory as this script)
ENV_PATH = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(ENV_PATH)

# instantiate the Google GenAI client with the API key from the environment
client = Client(api_key=os.getenv('GEMINI_API_KEY'))

# simple chat completion using the Python SDK directly
chat = client.chats.create(
    model=os.getenv('GEMINI_MODEL', 'gemini-1.5-flash'),
    config={"systemInstruction": "You are a helpful assistant"},
    history=[
        {"role": "user", "parts": [{"text": "Explain what is Tomato late blight and how to prevent it"}]}
    ],
)

# additional message can be sent via send_message; here we repeat the
# user's question for demonstration purposes
response = chat.send_message(
    "Explain what is Tomato late blight and how to prevent it"
)

# extract and print the text from the first candidate in the response
if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
    print(response.candidates[0].content.parts[0].text)
else:
    print(response)

