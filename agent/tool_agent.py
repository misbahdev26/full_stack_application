from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain.tools import tool
from langchain.agents import create_agent
from tavily import TavilyClient
from datetime import date, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import ast
import operator
import os
import requests
from rich import print

load_dotenv() #  load the Api keys

def get_embedding(): 
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

def get_vectorestore():

    return Chroma(
        persist_directory="multi-tool-agent",
        embedding_function=get_embedding()
    )

def get_retreive():
    return get_vectorestore().as_retriever(
        search_type="similarity",
        search_kwargs={
            "k":4,
             "fetch_k": 10,
             "lambda_mult":0.7
        }
    )

def get_llm():
    return ChatGroq(model="openai/gpt-oss-120b")

def get_tavily():
    return TavilyClient(
        api_key=os.getenv("TAVILY_API_KEY")
    )

def get_formate_doc(docs):

    if not docs:
        return "no relevant document found in the provided PDF" 

    return "\n\n".join([
        f"page: {doc.metadata.get('page', '?')}\n"
        f"page_content: {doc.page_content}"
         for doc in docs
        ]
    )
# build it once 
retreive= get_retreive()

@tool
def weather(city:str)->str:
    """get the current weather of a city
    """

    url="https://api.openweathermap.org/data/2.5/weather"
    api_key=os.getenv("OPENWEATHER_API_KEY")

    try:

     response= requests.get(
        url=url,
        params={
                "q": city,
                "appid": api_key,
                "units": "metric",
            },
            timeout=15
    )

    except requests.RequestException as e:
        return f"could not reach weather info {e}"

    if response.status_code !=200:
        return f"invlaid url you pass in the code"

    data= response.json()
    temp= data["main"]["temp"]
    dec= data["weather"][0]["description"]
    return f"weather in city {city}, {temp}°C, : {dec}"

@tool
def news(city:str)->str:
    """get current news of a city
    """

    try: info= get_tavily().search(
        query=f"latest news of a city{city}",
        search_depth="advanced",
        max_results=5,
        topic="news"
    )
    except Exception as e:
        return f"could not found news for a city{e}"
    results= info.get("results",[])
    if not results:
        return f"no news fetch for this {city}"

    return "\n\n".join([
         f"Title: {r.get('title', 'No title')}\n"
        f"Url: {r.get('url', '')}\n"
        f"Summary: {r.get('content', 'No summary')}"
        for r in results
    ])

# run two tools at the same time
def city_info():
    return RunnableParallel(
        weather_news=weather,search_news=news
    )

@tool
def search_pdf(ask:str)->str:
    """Search the user uploaded PDF. Use this for any question
    about the content of a PDF. Returns matching passages with page numbers.
    """

    docum= retreive.invoke(ask)

    return get_formate_doc(docum)

@tool
def both_func(city:str)->str:
    """Get both current weather and latest news of a city if user asks for both"""

    r = city_info().invoke({
        "city":city
    })

    return (
        f"WEATHER:\n{r['weather_news']}\n\n"
        f"NEWS:\n{r['search_news']}"
    )
def get_agent():
    return create_agent(
        model=get_llm(),
        tools=[
            weather,
            news,
            search_pdf,
            both_func,
        ],
        system_prompt=f"""""You are a helpful AI assistant.

        Today's date is {date.today():%B %d, %Y}.

        You have access to four tools:
        1. weather:
           Get current weather information.

        2. news:
           Search the latest news about a city.

        3. both_func:
           Get both weather and news together.
           Prefer this tool when the user asks for both.

        4. search_pdf:
           Returns passages from the uploaded PDF.
           Answer PDF questions only from those passages and mention
           the page numbers. If the passages do not contain the answer,
           clearly say it was not found in the PDF."""
    )
agent= get_agent()
print("===== Close the Code ======")
while True:
    user = input("You:").strip()
    if user.lower()=="exit":
        break
    if not user:
        print("say something")
        continue

    res= agent.invoke({
        "messages":[{
            "role":"user",
            "content":user
        }]
    })
    print("Final Answer of Agent")
    print(res["messages"][-1].content)  # it will ignore all the other things 
    


