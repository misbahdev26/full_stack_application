from fastapi import FastAPI, HTTPException
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_core.runnables import (
    RunnableParallel,
    RunnableLambda,
    RunnablePassthrough
)

load_dotenv ()

embedding_name=HuggingFaceEmbeddings()


vectorestore= PineconeVectorStore(
    index_name="rag-pdf",
    embedding=embedding_name
)

retriver= vectorestore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
       "fetch_k": 10, 
        "lambda_mult": 0.7
    }
)

short_prompt=ChatPromptTemplate.from_messages(
    [
        ("system",
         """You Are Ai Agent That Sumarize The provide Context in three lines"""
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

detail_prompt=ChatPromptTemplate.from_messages(
    [
        ("system",
         """You Are Ai Agent That Summarize The Provided Context in detail with real life example
           use Only The Provided Context 
           if not found in the documents,
           say: you could find it in the documents
         """
         ),
         ("human",
          """Context: {context}

             Question: {question}
          """
          )
    ]
)


def formate(docs):
    return {"\n\n".join(
        [
            doc.page_content for doc in docs
        ]
    )}

model= ChatGroq(model="")

parser=StrOutputParser()


short_chain=(
    {
        "context":RunnableLambda(lambda x:x ["short"]) | retriver | format,
        "question":RunnableLambda(lambda x: x["short"]) | short_prompt | model | parser 
    }
)

detail_chain=(
    {
        "context":RunnableLambda(lambda x:x ["detail"]) | retriver | format,
        "question":RunnableLambda(lambda x: x["detail"]) | detail_prompt | model | parser 
    }
)


parallechain=RunnableParallel(
    {
        "short":short_chain,
        "detail":detail_chain
    }
)

class Short(BaseModel):
    shortques:str
    detailques:str

class Detail(BaseModel):
    short:str
    detail:str    


app= FastAPI()

@app.get("/")
def home ():
    return {"Api: is Running correctly"}


