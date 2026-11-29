from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.runnables import RunnableParallel, RunnableLambda
from pydantic import BaseModel
from fastapi import FastAPI , HTTPException             

load_dotenv()


embedding_name=GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

vectore_store=PineconeVectorStore(
    embedding=embedding_name,
    index_name="pdf-file-docker"
)

retiver=vectore_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k": 10, 
        "lambda_mult": 0.7
            }
 )

model= ChatGroq(model="openai/gpt-oss-120b")
parser=StrOutputParser()


def formate(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )

def build_parallel(key_name: str, instruction:str):

    prompt=ChatPromptTemplate.from_messages(
        [
            ("system",instruction),
            ("human",
             """Context:
             {context}

             Question:
             {topic}
             """
             )
        ]
    )

    return (
        {
            "context":RunnableLambda(lambda x:x[key_name]) | retiver | formate,
            "topic":RunnableLambda(lambda x:x[key_name]) 
        }
        | prompt
        | model
        | parser
    )

def rag_build():
    return RunnableParallel({
        "short":build_parallel(
            key_name="short",
            instruction= "You Are Ai Agent That Summarize The PDF in three lines use Only The Provided Context if not available say could not find it in the documents"
        ),
        "detail":build_parallel(
            key_name="detail",
            instruction="You Are Ai Agent That Summarize The PDF in detail  use Only The Provided Context if not available say could not find it in the documents"
        )
    })

chain= rag_build()  # call the function 

app=FastAPI()

class Question(BaseModel):
    short:str
    detail:str

class Answer(BaseModel):
    shortans:str
    detailans:str


@app.get("/")   # end point 

def home():
    return {"Api: is working very well" }

@app.post("/rag")

def route(data:Question):
    if not data.short.strip() or not data.detail.strip():
       raise HTTPException(
           status_code=404,
           detail="both Question are required"
       )

    try:
         response = chain.invoke({
                "short":data.short,
                "detail":data.detail
            })

         return Answer(
             shortans=response["short"],
             detailans=response["detail"]
         )
    except Exception as e:
        print("Error",e)
        raise HTTPException(
            status_code=505,
            detail=str(e)
        )



    






