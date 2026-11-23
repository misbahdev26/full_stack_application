from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough

load_dotenv()

first_prompt= ChatPromptTemplate.from_messages(
    [
        ("system",
         """
You Are Ai Assistant That summarize the latest news in three lines 
"""
         ),
         ("human", 
          "{topic}"
          )
    ]
)
second_propmpt= ChatPromptTemplate.from_messages(
    [
        ("system",
         """ You are an expert assistant.
             Explain the latest news in detail with examples
        """
         ),
         ("human",
          "{topic}"
          )
    ]
)

model=ChatGroq(model="openai/gpt-oss-120b")

tavily_result= TavilySearchResults(max_results=5)

parser= StrOutputParser()

user=input("Enter Question for latest news")

chain=(
    {"topic":tavily_result} | RunnableParallel({
        "short":first_prompt | model |parser,
        "detail":second_propmpt | model | parser
    })    
)

response = chain.invoke(user)

print(response["short"])
print(response["detail"])