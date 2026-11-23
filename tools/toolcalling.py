from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from rich import print

load_dotenv()

@tool
def get_Text(text:str)->int:
    """Count the number of character in the give text
    """
    return len(text)

llm=ChatGroq(model="openai/gpt-oss-120b")

# binding the tools
llm_with_tool= llm.bind_tools([get_Text])


response = llm_with_tool.invoke("Use the get_Text tool to find the length of : Hello how are you ")

#Execute The Tool
if response.tool_calls:
    tool_call= response.tool_calls[0]
    tool_result= get_Text.invoke(tool_call["args"])

# send back to the LLM
final = llm.invoke(tool_result)

print(final)









