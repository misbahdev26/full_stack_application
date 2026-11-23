from dotenv import load_dotenv 
from langchain_groq import ChatGroq
from langchain_core.prompts  import  ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.runnables import (RunnableParallel, RunnablePassthrough, RunnableLambda)
from fastapi import FastAPI , HTTPException
from pydantic import BaseModel


load_dotenv()

model= ChatGroq(model="openai/gpt-oss-120b")

parser=StrOutputParser()

embedding_name=HuggingFaceEmbeddings()


vectore_store=PineconeVectorStore(
 index_name="rag-pdf",
 embedding= embedding_name
)

retriver= vectore_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10, 
        "lambda_mult": 0.7
        }
)

rag_prompt=ChatPromptTemplate(
    [
        ("system",
         """You Are Ai Assistant That Summarize the PDF
         use only Provided Context in the documents
         if not found in the context
         say: could not find it in the documents
         """
         ),

         ("human",
          """Context: 
          {context}
           
          Question:
          {question}
          """
          )
    ]
)

short_prompt=ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You Are Ai Assitant that give latest news Answer Quickly in three lines"""
        ),
        ("human",
         
         "Explain{topic}"
         )

    ]
)

detail_prompt=ChatPromptTemplate.from_messages(
    [
        ("system",
         """You Are Ai Expert Engineer That Sumarize the latest news in detail
         """
         ),
         ("human",
          "Explain{topic}"
          )
    ]
)

search_tools=TavilySearchResults(max_results=5)

def formate(docs):
    return "\n\n".join(doc.page_content for doc in docs)
  
print("=============== Tap 0 to exist the Code ===============")

while True:

    user1=input("Ask short Question")
    user2= input("Ask Question in detail")
  
    if user1.strip() == 0 or user2.strip()=="0":
        break

    if not user1 or user2:
        print("Enter Question")
        continue

    chain=RunnableParallel(
        {
            "short":RunnableLambda(lambda x:x ["short"])| short_prompt | model | parser,
            "detail":RunnableLambda(lambda x:x)["detail"] | detail_prompt |model | parser
        }
    )

    response= chain.invoke(
        {
            
        "short":{"topic":user1},
        "detail":{"topic":user2}
    })

    print(response["short"])
    print(response["detail"])

    print("Thanks for Asking short and detail Questions")
