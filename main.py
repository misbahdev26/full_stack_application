from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
import os
import time
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

index="rag-agent-calling"

directory=Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

directory.create_index(
    name= index,
    dimension=768,
    metric="cosine",
    spec=ServerlessSpec(cloud="aws",region="us-east-1")
)    




data= PyPDFLoader("documents/FYP_PROPOSAL.pdf")

docs = data.load()


splitting= RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
)

chunks= splitting.split_documents(docs)


embedding_model= GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

vectore_store= Pinecone.from_documents(
    index_name= index,
    embedding= embedding_model,
    documents=chunks
)
print("your Spark PDF is Successfully Uploaded into PineCone Cloud")









