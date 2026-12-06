from dotenv import load_dotenv
from google import genai 
from google.genai import types

load_dotenv()
client = genai.Client()

config = types.GenerateContentConfig(
    system_instruction = "You are a friendly tutor. Keep answers short", #hidden prompt that guides the model's behavior
    temperature = 0.7 #handles randomness in the output
)

history = []

while True:
    user = input("You: ")
    if(user.lower() in ("quit","exit")):
        break
    history.append(types.Content(role = "user", parts = [types.Part(text=user)]))

    resp = client.models.generate_content(
        model = "gemini-3.5-flash-lite",
        contents = history,
        config = config,
    )
    print("Bot: ", resp.text)
    print("Token Usage: ", resp.usage_metadata.total_token_count)
    history.append(types.Content(role="model", parts = [types.Part(text=resp.text)])) 
    #if this is not there then the model will not have the context of things that have been asked by the user 


