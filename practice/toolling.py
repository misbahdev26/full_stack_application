from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.messages import (
    HumanMessage, 
    ToolMessage,
    SystemMessage
)
from langchain_tavily import TavilySearch
#from fastapi import FastAPI , HTTPException
from pydantic import BaseModel
from langchain_groq import ChatGroq
from rich import print

load_dotenv()

embedding_name=GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")


vectore_store=PineconeVectorStore(
    index_name="pdf-file-google",
    embedding=embedding_name,
)

retreiver=vectore_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)

#PDF RAG Tool

@tool # decorator
def get_search(query:str) -> str:
    """"Search the uploaded PDF documents in Pinecone,
    Use this tool when the user ask the question about their PDF
    """
    docs=retreiver.invoke(query)

    if not docs:
        return "No relevant information found in this PDF"
    
    context="\n\n".join([
          {doc.page_content} 
          for doc in docs    
        ]
    )

    return context


@tool

def get_text(txt:str)->str:
    """Count the number of character in the given text
    """
    return len(txt)

# Tavily Web Search Tool

tavily_search= TavilySearch(
    max=5,
    search_len="basic"
)

# LLM

llm= ChatGroq(model="openai/gpt-oss-120b")

parser=StrOutputParser()


# bind All Tools

tools=[
    get_search,
    get_text,
    tavily_search
]

llm_with_tools= llm.bind_tools(tools)  # give the tool to LLM

# Create a dictionary to find tools by name

tool_by_name={
    tool.name:tool
    for tool in tools
}

# agent Function

def agent_function(user_ask:str):
    messages=[
        SystemMessage(
            content="You Are Ai Agent with access to three tools."
            """
             1. get_search:
             Use this tool for question about uploaded PDF

             2. tavily_search:
             use this tool to  for current information about  latest news,
             and latest external information or recent news 
             
             3. get_text:
            use this tools when user ask you to count the number
            of character in the given text

            if a question require information from both 
            PDF and web search use both tools
           """
            ),
            HumanMessage(content=user_ask)
    ]
    # Tool calling loop
    for _ in range(5):
       response = llm_with_tools.invoke(messages)

       messages.append(response)

    # check wether model requested a tool
    if not response.tool_calls:
        return parser.invoke(response)

    # execute
    for tool_call in response.tool_calls:
       selected_tool =  tool_by_name[tool_call["name"]]

       tool_result =  selected_tool.invoke(
           tool_call["args"]
       )

       # send toolres to model

       messages.append(
           ToolMessage(
               content=str(tool_result),
               tool_call_id=tool_call["id"]
           )
       )
       return "The agent reached its maximum tool-call limit."


    # Terminal

print("Ai Agent Started")
print("press 0 To Close The Chatbot")    

while True:
        user_input = input("\nEnter your Question")

        if  user_input.lower() in ["0", "exist", "close"]:
            break

        if not user_input:
            print("Enter your question")
            continue

        try:
           result = agent_function(user_input)

           print(result)

        except Exception as e:
             print(f"Error: {e}")
            





 

