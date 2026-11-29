from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore
from fastapi import FastAPI ,HTTPException
from langchain.tools import tool
from pydantic import BaseModel
from langchain_core.runnables import RunnableParallel, RunnableLambda


load_dotenv()   # Load ApiKeys

emdedding= GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

vectore_store=PineconeVectorStore(
    embedding=emdedding,
    index_name="pdf-file-docker"
)

retriver= vectore_store.as_retriever(
     search_type="mmr",
        search_kwargs={
            "k":4,
            "fetch_k": 10, 
            "lambda_mult": 0.7
             }
)

llm=ChatGroq(model="openai/gpt-oss-120b")

parser=StrOutputParser()

def formating(docs):
    return "\n\n".join(
        [
            {doc.page_content} for doc in docs
        ]
    )

def rag_build(key:str, instruction:str):

    prompt=ChatPromptTemplate.from_messages(
        [
            ("system",instruction,
             ("human",
              """Context:
                 {context}

                 Question:
                 {question}
              """
              )
             )
        ]
    )
    return ({
            "context":RunnableLambda(lambda x:x[key]) | retriver | formating,
            "question":RunnableLambda(lambda x:x [key])
              
           }
             | prompt
             | llm 
             | parser
           )


def connect_runnable():
    return RunnableParallel({
        "context":rag_build(
            key="context",
            instruction="you are ai Agent That Summarize the PDF in three lines"
        ),
        "question":rag_build(
            key="question",
            instruction="you are Ai Agent that summarize the latest news in 2026 November in detail"
        )
    })

chain = connect_runnable()  # call the Function

print("Press 0 To Close The Program")

while True:
    user1= input("Enter Question for short")
    user2 = input("Enter Long Question for Long")


    if not user1 or not user2.strip == "0":
        break
    print("Enter Any Question")

    response = chain.invoke({
        "context":user1,
        "question":user2
    })

    print(response["short"])
    print(response["detail"])





            

    


