from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt= ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You Are Ai Assistant That Summarize The news
            """ 
        ),

        ("human",
         
         "{news}"
         )
    ]
)

parser= StrOutputParser()

model= ChatGroq(model="openai/gpt-oss-120b")

search_tool=TavilySearchResults(max_results=5)

chain= prompt | model | parser

tavily_result = search_tool.run("what is the latest model of claude that using right now ")

response = chain.invoke({"news":tavily_result})

print(response)

