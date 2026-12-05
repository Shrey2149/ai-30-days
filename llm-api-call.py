from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

resp = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents = "Write a poem about the beauty of nature."
)

print(resp.text)