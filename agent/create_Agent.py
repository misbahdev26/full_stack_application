from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import (
    HumanMessage,
    ToolMessage,
    SystemMessage
)
from langchain_groq import ChatGroq
from rich import print
import os
import requests
from tavily import TavilyClient
from langchain.agents import create_agent
from langchain_google_genai import GoogleGenerativeAI
from langchain.agents.middleware import wrap_tool_call

load_dotenv()

@ tool
def get_weather(city:str)-> str:
    """Get the Current weather of a city"""

    api_key= os.getenv("OPENWEATHER_API_KEY")

    url ="https://api.openweathermap.org/data/2.5/weather"

    response= requests.get(
        url=url,
        params={
             "q": city,
            "appid": api_key,
            "units": "metric"
            },
         timeout=15   
    )
    data= response.json()  

    if response.status_code != 200:
        return f"weather of city {data.get}"

    temp = data["main"]["temp"]

    return f"Weather in {city}: Temperature: {temp}°"


tavily= TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

@tool 
def get_search(city:str)->str:

    """Get the latest news of a city""" 

    news= tavily.search(
        query=f"latest news of city {city}",
        search_depth="advanced",
        max_results=5,
        topic="news"
    )
    results = news.get("results",[])

    if not results:
        return f"not news found for city {city}"

    news_list = []

    for r in results:
       title= r.get("title","No title"),
       base_url= r.get("url","No Url"),
       summary=  r.get("Summary","No summary available")

       news_list.append(
              f"Title: {title}\n"
            f"URL: {base_url}\n"
            f"Summary: {summary}"
       )
    return "\n\n".join(news_list)

llm= ChatGroq(model="openai/gpt-oss-120b")

tools={
    "get_weather":get_weather,
    "get_search":get_search
}

@wrap_tool_call
def approval(request, handler):
    """Approve Before Call any tool"""
    tool_name= request.tool_call["name"]
    confirm= input(f"Agent want to call {tool_name} yes/no").strip()

    if confirm.lower() == "no":
        return ToolMessage(
            content="Tool call denied by user",
            tool_call_id=request.tool_call["id"]
        )

    return handler(request)
   
agent = create_agent(
    model=llm,
   tools=[
       get_weather,
       get_search
   ],
   middleware=[approval],
   
    system_prompt= """You are a helpful AI assistant.,

    You have access to two tools:

    1. get_weather:
       Use this tool to get current weather information.

    2. get_search:
       Use this tool to search for the latest city news.

    Select the appropriate tool according to the user's question.
    Do not invent information.
    """
)

print("========== Close The Chabot of =============")

while True:
    user_in=input("You:").strip()

    if user_in.lower() =="exit":
        break
    if not user_in:
        print("Enter Something ")
        continue

    result= agent.invoke({
        "messages":[{
            "role":"user",
            "content":user_in
        }]
    })
    print("Ai Assistant")
    print(result["messages"][-1].content)

   