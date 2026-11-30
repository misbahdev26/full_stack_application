from dotenv import load_dotenv
from langchain_groq import ChatGroq
from tavily import TavilyClient
from langchain_core.messages import HumanMessage, ToolMessage
import os
import requests
from langchain.tools import tool

load_dotenv()

@tool
def get_weather(city:str)->str:
    
    """Get the current weather of a city 
    """
    api_key= os.getenv("OPENWEATHER_API_KEY")

    url =f"https://api.openweathermap.org/data/2.5/weather"

    response = requests.get(
        url,
        params={
            "q": city,
            "appid": api_key,
            "units": "metric"
        },
        timeout=15
    )

    data= response.json()

    if response.status_code !=200:
        return f"Error {data.get('message', 'Something went wrong')}"

    temp=data["main"]["temp"]
    desc=data["weather"][0]["description"]

    return f"weather {city}, {desc} : {temp} "



# tavily search
tavily_client= TavilyClient(api_key=os.getenv("TAVILY_API_KEY"),                     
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

    # Initialize the list before the loop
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

print("======= press 0 to close Chatbot =============")
  
while True:
    user_input=input("Enter city name ")

    if user_input.lower() in ["0","exist","close"]:
        break

    if not user_input:
        print("Enter Question")
        continue
    try:
        print("Weather Information")
        print(get_weather.invoke({"city":user_input}))

        print("News Information")
        print(get_search.invoke({"city":user_input}))

    except Exception as e:
        print(f"Error {e}")  




