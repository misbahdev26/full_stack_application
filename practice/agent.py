
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import (
    HumanMessage,
    ToolMessage,
    SystemMessage
)
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilySearch
from langchain_groq import ChatGroq
from rich import print


load_dotenv()

embedding_name = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview"
)


vectore_store = PineconeVectorStore(
    index_name="pdf-file-google",
    embedding=embedding_name,
)


retreiver = vectore_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)


@tool
def get_search(query: str) -> str:
    """Search the uploaded PDF documents in Pinecone.
    Use this tool when the user asks questions about their PDF.
    """

    docs = retreiver.invoke(query)

    if not docs:
        return "No relevant information found in this PDF"

    context = "\n\n".join([
        doc.page_content
        for doc in docs
    ])

    return context


@tool
def get_text(txt: str) -> int:
    """Count the number of characters in the given text."""

    return len(txt)


tavily_search = TavilySearch(
    max_results=5,
    search_depth="basic"
)

llm = ChatGroq(
    model="openai/gpt-oss-120b"
)

tools = [
    get_search,
    get_text,
    tavily_search
]

llm_with_tools = llm.bind_tools(tools)


tool_by_name = {
    tool.name: tool
    for tool in tools
}

parser = StrOutputParser()

def agent_function(user_ask: str):

    messages = [
        SystemMessage(
            content="""
            You are an AI Agent with access to three tools.

            1. get_search:
            Use this tool for questions about uploaded PDFs.

            2. tavily_search:
            Use this tool for current information,
            latest news, and external information.

            3. get_text:
            Use this tool when the user asks you to
            count the number of characters in given text.

            If a question requires both PDF and web information,
            use both tools.

            Use tool results to generate your final answer.
            Do not invent information.
            """
        ),

        HumanMessage(content=user_ask)
    ]


    # Tool calling loop

    for _ in range(5):

        response = llm_with_tools.invoke(messages)

        # Check whether model requested a tool

        if not response.tool_calls:
            return parser.invoke(response)


        messages.append(response)


        for tool_call in response.tool_calls:

            selected_tool = tool_by_name[
                tool_call["name"]
            ]

            tool_result = selected_tool.invoke(
                tool_call["args"]
            )

            # Send tool result back to model

            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            )


    return "The agent reached its maximum tool-call limit."


print("AI Agent Started")

print("Press 0 to close the chatbot")


while True:

    user_input = input("\nEnter your Question: ").strip()

    if user_input.lower() in ["0", "exit", "close"]:
        break

    if not user_input:
        print("Enter your question")
        continue

    try:

        result = agent_function(user_input)

        print("\nAI Response:")
        print(result)

    except Exception as e:

        print(f"Error: {e}")
