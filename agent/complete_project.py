from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from tavily import TavilyClient
from langchain.agents.middleware import wrap_tool_call
import os
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain.messages import(
    HumanMessage,
    ToolMessage
)

load_dotenv()

@tool
def weather(city:str)->str:
     """Get Current Weather of a city"""

     api_key= os.getenv("OPENWEATHER_API_KEY")

     url ="https://api.openweathermap.org/data/2.5/weather"

     response= requests.get(
          url=url,
          timeout=15,
          params={
                "q":city,
                "appid":api_key,
                "units": "metric"
          }    
     )

     data= response.json()
     if response.status_code !=200:
          return f"Weather of city not found{city}"    

     temp= data["main"]["temp"]

     return f"Weather in city {city} : {temp}°C"



tavily= TavilyClient(
     api_key="TAVILY_API_KEY"
)
@tool
def search(city:str,)->str:
     """Get the latest news of a city"""

     news= tavily.search(
          query=f"Latest news of City {city}",
          search_depth="advanced",
          max_results=5,
          topic="news"
     )
     results= news.get("results",[])

     if not results:
          return f"News not found for city {city}"

     news_list=[]

     for i in results:
        title=  i.get("Title","No Title"),
        url=  i.get("Url",""),
        summary= i.get("Summary","No Summary")

        news_list.append(
             f"Title{title}\n",
             f"Url {url}\n",
             f"Summary{summary}"
        )
     return "\n\n".join(news_list)    


llm =ChatGroq(model="openai/gpt-oss-120b")

tools={
     "weather":weather,
     "search":search
}

@ wrap_tool_call
def approve_by_user(request,handler):
     """Approve before calling any tools"""

     tool_name=requests.tool_call["name"]

     confirm= input(f"Agent Want to take permission by user {tool_name} y/n")

     if confirm.lower()=="no":
          return ToolMessage(
               content="Tool call denied by user",
               tool_call_id=request.tool_call["id"]
          )
     return handler(request)

# print("************* Agent Started *****************")
# print("===== Close The Chabot OF the Tool Calling ============")

agent = create_agent(
     llm=llm,
     tools=[
          weather,
          search,
     ],
     middleware=[approve_by_user],
     system_prompt="""You are a helpful AI assistant.

    You have access to two tools:

    1. get_weather:
       Use this tool to get current weather information.

    2. get_search:
       Use this tool to search for the latest city news.

    Select the appropriate tool according to the user's question.

    Do not invent information.
    """
)

app=FastAPI()


class Question(BaseModel):
     question:str


class Answer(BaseModel):
     answer:str


@app.get("/")

def empty():
     return {"Api: is working "} 

@app.post("/chat",response_model=Answer)

def home(point:Question):

     if not point.question.strip():
          raise HTTPException(
               status_code=400,
               detail="Please Enter Question"
          )

     try:
        res=  agent.invoke({
               "message":[{
                    "role":"user",
                    "content":point.question
               }]
          })

        ans=  res["messages"][-1]


        return Answer(
             answer=ans
        )
     except Exception as e:
          print(f"Agent Error {e}")

          raise HTTPException(
               status_code=500,
               detail="Something went wrong"
          )
     



     