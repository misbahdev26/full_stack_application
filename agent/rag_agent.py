from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.runnables import RunnableParallel
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_pinecone import PineconeVectorStore
from tavily import TavilyClient
import requests
import os
from datetime import date
from langchain.messages import ToolMessage
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from langchain.agents.middleware import wrap_tool_call
from langchain_community.vectorstores.chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv ()

embedding= HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

vectore_store= Chroma(
   embedding_function=embedding,
   persist_directory="multi-tool-agent",
)

retriver= vectore_store.as_retriever(
    search_type="mmr",
    kwargs={
        "k": 4, 
        "fetch_k": 10,
        "lambda_mult": 0.7
    }
)

tavily= TavilyClient(
   api_key=os.getenv("TAVILY_API_KEY")
)

@tool
def weather(city:str)->str:
    """Get the current weather of a city"""

    url="https://api.openweathermap.org/data/2.5/weather"
    
    api_key=os.getenv("OPENWEATHER_API_KEY")
    
    try:
           response = requests.get(
               url=url,
               params={
                   "q":city,
                   "appid":api_key,
                   "units":"metric",
               },
               timeout=15
           )

    except requests.RequestException as e:
        return f"could not reach the weather {e}"

    if response.status_code!=200:
        return f"weather not found for a city {city}"

    data = response.json()

    # temp= data["main"]["temp"]
    # desc = data["weather"][0]["description"]
    temp = data["main"]["temp"]
    return f"Weather in {city}: Temperature: {temp}°C"

    # return f"Weather in {city}: {data['main']['temp']}°C, {data['weather'][0]['description']}"


@tool 
def  get_city_news(city:str)->str:
    """Get the Latest news of a city"""

    try:
         news = tavily.search(
                query=f"Latest news of a city{city}",
                search_depth="advanced",
                topic="news",
                max_results=5
            )

    except Exception as e:
        return f"could fetch the news of a city {city}: {e}"    

    results= news.get("results",[])

    if not results:
        return f"now news found for a city {city}"

    
    return "\n\n".join(
        f"Title: {r.get('title', 'No title')}\n"
        f"URL: {r.get('url', '')}\n"
        f"Summary: {r.get('content', 'No summary')}"
        for r in results
    )

# Run news and weather at the same time 
city_info =RunnableParallel(weather=weather, news=get_city_news)

@tool
def pdf_search(query:str)->str:
    """Search The user uploaded PDF use this for any question:
    about the content of a pdf
    """
    docs= retriver.invoke(query)

    if not docs:
        return f"not relevant message found of the PDF {docs}"
    
    return "\n\n".join([
     d.page_content for d in docs
    ]
    )

@tool
def city_brifing(city:str)->str:
      """Get both the current weather and news of a city in one call"""

      out=  city_info.invoke({
          "city":city,
      })

      return f"Weather\n{out["weather"]}\n\n:News\n{out["news"]}"


@wrap_tool_call  # Optional CLI Test
def approve_by_human(request, handler):
    """Ask for permission before call any tools
    """

    tool_name=request.tool_call["name"]
    confirm=input(f"Agent want to approve {tool_name} y/n")

    if confirm.lower() == "n":
        ToolMessage(
            content="Tool call denied by users",
            tool_call_id=request.tool_call["id"]
        )
    return handler(request)

# middleware=[approve_by_human] if os.getenv("CLI_APPROVAL") == "1" else []

llm =ChatGroq(model="openai/gpt-oss-120b")

tools={
    "weather":weather,
    "get_city_news":get_city_news,
    "pdf_search":pdf_search,
    "city_brefing":city_brifing

}

agent = create_agent(
model=llm,
  tools=[
      weather,
      get_city_news,
      pdf_search,
      city_brifing
  ],
  

  middleware=[approve_by_human],
  system_prompt=f"""You are a helpful AI assistant. Today's date is {date.today():%B %d, %Y}.

You have these tools:
  You have access to four tools:

    1. get_weather:
       Get the current weather of a city.

    2. get_city_news:
       Search for the latest news about a city.

    3. city_briefing:
       Get current weather AND latest news together.
       Prefer this tool when the user asks for both.

    4. search_pdf:
       Search the user's uploaded PDF documents.
       Answer PDF questions only using retrieved PDF context.

       If no relevant information is found,
       say that it was not found in the documents.

    Choose the appropriate tool for the question.
    Do not invent information.""",
)

# app= FastAPI()

# class Question(BaseModel):
#     question:str

# class Answer (BaseModel):
#     answer:str



# @app.get("/")

# def health():
#     return "Status:ok"

# @app.post("/chat",response_model=Answer)

# def home(data:Question):
#     if not data.question.strip():
#         raise  HTTPException(
#             status_code=400,
#             detail="Enter Question"
#         )
#     try:
#         res = agent.invoke(
#             {"messages": [{"role": "user", "content": data.question}]}                
#         )
#         return Answer(answer=res["messages"][-1].content)
#     except Exception as e:
#         print(f"Agent error: {e}")
#         raise HTTPException(status_code=500, detail="Something went wrong")

print("====== exit the Agent=======")

while True:
    user=input("You:").strip()

    if user.lower()=="exit":
        break
    if not user:
        print("Enter Something")
        continue

    res = agent.invoke(
      {
            "messages":[{
                      "role":"user",
                      "content":user,
                  }]
      }
    )

    print("Final Answer")

    print(res["messages"][-1].content)