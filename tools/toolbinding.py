from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from rich import print


load_dotenv()

@tool   # decorator 

def home(text:str)->int:
     """count the number of character in a given text
     """
     return len(text)

model=ChatGroq(model="openai/gpt-oss-120b")

#tool binding
llm_with_tools=  model.bind_tools([home])

result= model.invoke("hello")   # normal result
response = llm_with_tools.invoke("hello")  # result with tools

print(response)

print()
print()
print()

print(result)


# if response.tool_calls:
#     args= response.tool_calls[0]["args"]
#     result=home.invoke(args)

#     print(result)





