from dotenv import load_dotenv
from langchain_groq import ChatGroq
from tavily import TavilyClient
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
import os
import requests
from rich import print

load_dotenv()

@tool
def get_weather(city: str) -> str:
    """Get the current weather of a city."""

    api_key = os.getenv("OPENWEATHER_API_KEY")

    url = "https://api.openweathermap.org/data/2.5/weather"

    response = requests.get(
        url,
        params={
            "q": city,
            "appid": api_key,
            "units": "metric"
        },
        timeout=15
    )

    data = response.json()

    if response.status_code != 200:
        return f"Error: {data.get('message', 'Something went wrong')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"Weather in {city}: {desc}, Temperature: {temp}°C"


tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

@tool
def get_search(city: str) -> str:
    """Get the latest news about a city."""

    response = tavily_client.search(
        query=f"Latest news about {city}",
        max_results=5,
        search_depth="basic",
        topic="news"
    )

    results = response.get("results", [])

    if not results:
        return f"No news found for {city}"

    news_list = []

    for r in results:

        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "No summary available")

        news_list.append(
            f"Title: {title}\n"
            f"URL: {url}\n"
            f"Summary: {snippet}"
        )

    return "\n\n".join(news_list)

llm = ChatGroq(model="openai/gpt-oss-120b")

tools={
    "get_weather":get_weather,
    "get_search":get_search
}
# give tool to LLM

llm_with_tools= llm.bind_tools([get_weather,get_search])

# Agent Loop

messages=[]

print(" ============ type exsit the code ============")


while True:  # human Message  
    user_input=input("You:")

    if user_input.strip() =="exit":
        break

    messages.append(HumanMessage(content=user_input))

    while True:  # AI Message
      result = llm_with_tools.invoke(messages)

      messages.append(result)

      # if tool is required

      if result.tool_calls:
         for tool_call in result.tool_calls:
             tool_name= tool_call["name"]

          # HUMAN IN THE LOOP

             confirm =input(f"Agent want to call {tool_name} Approve yes/no")

             if confirm.lower() == "no":
                 break
             #execute tool
             tool_result= tools[tool_name].invoke(tool_call)

             # ToolMessage
             messages.append(
                 ToolMessage(content=tool_result,
                             tool_call_id=tool_call["id"])
             )
         continue  # loop again
      else:
          print("Final Answer")
          print(result.content)
          break

                 


# while True:
#     user_input=input("enter city name").strip()

#     if user_input.lower() in ["0", "exit", "quit"]:
#         break
#     if not user_input:
#         print("Enter Something ")
#         continue
#     try:
#         print("\nWeather Information:")
#         print(get_weather.invoke({"city": user_input}))

#         print("\nLatest News:")
#         print(get_search.invoke({"city": user_input}))

#     except Exception as e:
#         print(f"Error: {e}")





