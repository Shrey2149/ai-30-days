import os 
import json 
from datetime import datetime
from zoneinfo import ZoneInfo
from openai import OpenAI

client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"])
MODEL = os.environ["LLM_MODEL"]

def calculate(a, b, op):
    if op == "add": return a + b
    if op == "subtract": return a - b
    if op == "multiply": return a * b
    if op == "divide": return a / b if b else "error: divide by zero"
    return f"error: unknown op {op}"

CITY_TZ = {"bengaluru": "Asia/Kolkata", "tokyo": "Asia/Tokyo",
           "london": "Europe/London", "new york": "America/New_York"}

def get_time(city):
    tz = CITY_TZ.get(city.lower())
    if not tz: return f"error: unknown city {city}"
    return datetime.now(ZoneInfo(tz)).strftime("%H:%M, %a %d %b")

TOOLS = [
  {"type": "function", "function": {
    "name": "calculate",
    "description": "Do basic math on two numbers.",
    "parameters": {"type": "object", "properties": {
        "a": {"type": "number"}, "b": {"type": "number"},
        "op": {"type": "string", "enum": ["add", "subtract", "multiply", "divide"]}},
      "required": ["a", "b", "op"]}}},
  {"type": "function", "function": {
    "name": "get_time",
    "description": "Get the current local time in a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}}, "required": ["city"]}}},
]
FUNCS = {"calculate": calculate, "get_time": get_time}

def run(user_msg):
    messages = [{"role": "user", "content": user_msg},
                {"role": "system", "content": "You are a helpful assistant.You can use tools when required."}]
    for _ in range(5):
        msg = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS).choices[0].message
        if not msg.tool_calls:
            return msg.content
        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            print(f"  🔧 {call.function.name}({args})")
            result = FUNCS[call.function.name](**args)
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": str(result)})
    return "Stopped: too many steps"

if __name__ == "__main__":
    while True:
        print("🤖", run(input("You: ")))