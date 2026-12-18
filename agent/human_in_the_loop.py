from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.tools import tool
from langchain.agents import create_agent
from tavily import TavilyClient
import os
import requests
from datetime import time
from langchain_core.messages import(
    ToolMessage,
    HumanMessage,
    SystemMessage
    
)
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

embedding=HuggingFaceEmbeddings(model_name="")


vectore_store=Chroma(
    embedding_function=embedding,
    persist_directory="multi-tool-agent"
)

retrive= vectore_store.as_retriever(
    search_type= "similarity",
    kwargs={

    }
)

tavily= TavilyClient(
    api_key=os.getenv("")
)
@tool
def weather(city:str)->str:
    """Get the current weather of a city"""

    api_key=os.getenv("")

    url=""

    try:
       response= requests.get(
           url=url,
           params={
              "q":city,
             "appid":api_key,
            "units":"metric",
            },

       )

    except requests.RequestException as e:
        return f"could not reach the weather information{e}"

    if response.status_code !=200:
        return f"weather not found for city {city}"

    data = response.json()

    temp= data["main"]["temp"]

    return f"weather of city {city} Temprature {temp}C"


@tool 
def search(city:str)->str:
    """get the latest news of a city"""

    try:
     news=  tavily.search(
            query=f"latest news of a city {city}",
             search_depth="advanced",
             type="news",
             max_results = 5,
            
        )
    except Exception as e:
       return f"could not feach news{e}"

    results= news.get("results",[])

    if not results:
       return  f"now news found {city}"

    news_list=[]

    for i in results:
       title= i.get("title","no title"),
       url= i.get("url",""),
       summary= i.get("Summary", "")

       news_list.append(
          f"title{title}\n",
          f"url{url}\n",
          f"summary{summary}\n"
       )
    return "\n\n".join(
        news_list
    )

city_info= RunnableParallel(weather=weather, news=search)

@tool 
def pdf(query:str)->str:
   """search The user uploaded PDF use this for any question:
    about the content of a pdf """

   docs=retrive.invoke(query)
   if not docs:
           return f"not relevant message found of the PDF {docs}"

   return "\n\n".join([
        d.page_content for d in docs
       ]
       )

@tool
def brifeing(city:str)->str:
    """Get BOTH the current weather and the latest news of a city in one call.
    Use this when the user wants a full update on a city."""

    try:
         out= city_info.invoke({
            "city":city
        })
    
    except FileNotFoundError as e:
       print(f"the news url is invalid{e}")   


    return f"Weather\n{out["weather"]}\n\n:News\n{out["news"]}"
    
tool_list=[weather,search,pdf,brifeing]  

tools={
    "weather":weather,
    "search":search,
    "pdf":pdf,
    "brifeing":brifeing
}

llm =ChatGroq()

llm_with_tools= llm.bind_tools(tool_list) # tool binding

print("+++++++++ Exit the Code ++++++++++")

messages = [
    SystemMessage(
        content=(
            "You are a helpful assistant with four tools: weather, search ,pdf  (city news), (retrive info provided pdf) "
            "and city_briefing (weather AND news together; prefer it when both are wanted). "
            "If a tool call is denied by the user, tell them you could not complete that step. "
            "Do not invent information."
        )
    )
]
# Human Meesage
while True:
    user =input("You").strip()

    if user.lower() =="exit":
        break

    if not user:
        print("+++++")
        continue

    messages.append(HumanMessage(content=user))

    while True:  # Ai Message
        result= llm_with_tools.invoke(messages)
        messages.append(result)

        if result.tool_calls:
          for tool_call in result.tool_calls:
              tool_name= tool_call["name"]

      # Human in the loop

        confirm=input(f"Agent want to approve {tool_name}Y/N")

        if confirm not in ("y", "yes"):
                tool_result = "Tool call denied by the user" 

        else:
            try:
                tool_result=tools[tool_name].invoke(tool_call["args"])

            except Exception as e:
               tool_result = f"Tool error: {e}"
        messages.append(ToolMessage(content=str(tool_result),tool_call_id=tool_call(["id"])))

else:
    print("Stopped: too many tool steps.")           



    
