from chat import ask_llm
import json
from datetime import datetime
from zoneinfo import ZoneInfo


SYSTEM = """You answer questions step by step and can use tools when required.

Tools:
- calculate: does math on two numbers. Input: {"a": number, "b": number, "op": "add" | "subtract" | "multiply" | "divide"}
- get_time: gives the current local time in a city. Input: {"city": "city name"}

Always reply in this format:
Thought: <your reasoning>
Action: <calculate or get_time>
Action Input: <JSON, e.g. {"a": 5, "b": 3, "op": "add"}>

When you know the answer, reply:
Thought: I know the answer
Final Answer: the answer in one or two sentences

Rules:
- You can only use the tools listed above.
- never write Observation: yourself
"""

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


FUNCS = {"calculate": calculate, "get_time": get_time}

def parse(reply):
    name, args_text = None, None
    for line in reply.splitlines():
        if line.startswith("Action:"):
            name = line[len("Action:"):].strip()
        elif line.startswith("Action Input:"):
            args_text = line[len("Action Input:"):].strip()
    return name, args_text

def run(question):
    transcript = f"Question: {question}\n"
    for step in range(6): 
        reply = ask_llm(prompt=transcript, system=SYSTEM, temperature=0, stop=["Observation:"])
        print(reply)
        transcript += reply + "\n"

        if "Final Answer:" in reply:
            return reply.split("Final Answer:")[1].strip()

        name, args_text = parse(reply)
        if name and args_text:
            args = json.loads(args_text)
            result = FUNCS[name](**args)
            print("Observation:", result)
            transcript += f"Observation: {result}\n" 

    return "Stopped: too many steps"

print("\n🤖", run("What time is it in Tokyo, and what is 12 times 12?"))




