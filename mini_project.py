from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import (
    RunnableParallel,
    RunnableLambda,
    RunnablePassthrough
)

load_dotenv()

app = FastAPI(title="RAG Parallel AI Application")

# ---------------- EMBEDDINGS ----------------
embedding_name = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

# ---------------- PINECONE ----------------
vector_store = PineconeVectorStore(
    index_name="rag-pdf",
    embedding=embedding_name
)

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.7
    }
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# ---------------- GROQ MODEL ----------------
model = ChatGroq(model="openai/gpt-oss-120b")
parser = StrOutputParser()


# ---------------- PROMPTS ----------------
prompt1 = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an AI assistant.
        Give the answer quickly in two lines.
        Use only the provided document context.
        If the answer is not found in the context,
        say you could not find it in the documents.
        """
    ),
    (
        "human",
        """
        Context:
        {context}

        Question:
        {topic}
        """
    )
])

prompt2 = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an AI assistant.
        Explain the answer in detail with examples.
        Use only the provided document context.
        If the answer is not found in the context,
        say you could not find it in the documents.
        """
    ),
    (
        "human",
        """
        Context:
        {context}

        Question:
        {topic}
        """
    )
])

# ---------------- YOUR PREFERRED LCEL RAG CHAINS ----------------

# Short Chain using RunnableParallel / RunnablePassthrough pattern
short_chain = (
    {
        "context": RunnableLambda(lambda x: x["short"]) | retriever | format_docs,
        "topic": RunnableLambda(lambda x: x["short"])
    }
    | prompt1
    | model
    | parser
)

# Detail Chain using RunnableParallel / RunnablePassthrough pattern
detail_chain = (
    {
        "context": RunnableLambda(lambda x: x["detail"]) | retriever | format_docs,
        "topic": RunnableLambda(lambda x: x["detail"])
    }
    | prompt2
    | model
    | parser
)

# ---------------- RUNNABLE PARALLEL ----------------
chain = RunnableParallel({
    "short": short_chain,
    "detail": detail_chain
})


# ---------------- PYDANTIC MODELS ----------------
class QuestionRequest(BaseModel):
    short_question: str
    detail_question: str

class AnswerResponse(BaseModel):
    short: str
    detail: str

# ---------------- HOME API ----------------
@app.get("/")
def home():
    return {"message": "RAG Parallel API is running"}

# ---------------- QUESTION API ----------------
@app.post("/ask", response_model=AnswerResponse)
def ask_question(data: QuestionRequest):
    if not data.short_question.strip() or not data.detail_question.strip():
        raise HTTPException(
            status_code=400,
            detail="Both questions are required"
        )

    try:
        response = chain.invoke({
            "short": data.short_question,
            "detail": data.detail_question
        })

        return AnswerResponse(
            short=response["short"],
            detail=response["detail"]
        )

    except Exception as e:
        print("ERROR:", e)
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )