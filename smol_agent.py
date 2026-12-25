import os
from dotenv import load_dotenv
from smolagents import tool, LiteLLMModel, ToolCallingAgent
from datetime import datetime
from zoneinfo import ZoneInfo

load_dotenv()

CITY_TZ = {"bengaluru": "Asia/Kolkata", "tokyo": "Asia/Tokyo",
           "london": "Europe/London", "new york": "America/New_York"}


@tool
def calculate(a:float, b:float, op:str) -> float:
    """Performs a calculation on two numbers.
        Args:
            a: First number.
            b: Second number.
            op: Operation to perform ("add", "subtract", "multiply", "divide").
        """
    if op == "add": return a + b
    if op == "subtract": return a - b
    if op == "multiply": return a * b
    if op == "divide": return a / b if b else "error: divide by zero"
    return f"error: unknown op {op}"

@tool
def get_time(city: str) -> str:
    """Gets the current local time in a city.
    Args:
        city: Name of the city, e.g. "Tokyo" or "London".
    """
    tz = CITY_TZ.get(city.lower())
    if not tz: return f"error: unknown city {city}"
    return datetime.now(ZoneInfo(tz)).strftime("%H:%M, %a %d %b")


model = LiteLLMModel(
    model_id="gemini/gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY"),
)

agent = ToolCallingAgent(
    tools=[calculate, get_time],
    model=model,
    max_steps=6,
)

print(agent.run("What is 23 times 7, then add 5 to it, then divide the result by 2?"))