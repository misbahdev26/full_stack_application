from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from rich import print
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

load_dotenv() # to load the API Key using env file 

@tool
def get_text(txt:str)->int:
    """Count the number in the given txt
    """
    return len(txt)

llm=ChatGroq(model="openai/gpt-oss-120b")

llm_with_tool= llm.bind_tools([get_text])

query="Use the get_Text tool to find the length of : Hello how are you"

messages= [(HumanMessage(content=query))]

response = llm_with_tool.invoke(messages)

messages.append(response)

if response.tool_calls:
    tool_call= response.tool_calls[0]
    tool_result= get_text.invoke(tool_call["args"])

# now this time sending the result back into the final answer

messages.append(
    ToolMessage(content=str(tool_result),tool_call_id=tool_call["id"])
)

final = llm_with_tool.invoke(messages)

print(final)

