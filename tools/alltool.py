from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import (
    HumanMessage,
    ToolMessage,
    SystemMessage
)
from langchain_groq import ChatGroq
from rich import print

   # in this file i am going to use all the tools together 
load_dotenv ()

@tool
def get_text_length(text: str) -> int:

    """Count the number of character in given text
    """
    return len(text)

llm=ChatGroq(model="openai/gpt-oss-120b")

# create tool dic
tools={
    "get_text_length":get_text_length
}
# tool binding
llm_with_tools= llm.bind_tools([get_text_length])

# create empty list
message=[]

user=input("You:")

query= HumanMessage(user)

message.append(query)

response = llm_with_tools.invoke(message)  # result with tools AI Message

message.append(response)

if response.tool_calls:
    tool_name = response.tool_calls[0]["name"]  # tool message
    tool_message = tools[tool_name].invoke(response.tool_calls[0])

    message.append(tool_message)
   
result = llm_with_tools.invoke(message)

print(result.content)
