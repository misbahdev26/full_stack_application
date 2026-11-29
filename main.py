from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
import os
import time
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

index="pdf-file-google"

directory=Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

directory.create_index(
    name= index,
    dimension= 3072,
    metric="cosine",
    spec=ServerlessSpec(cloud="aws",region="us-east-1")
)    


data= PyPDFLoader("documents/spark.pdf")

docs = data.load()


splitting= RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
)

chunks= splitting.split_documents(docs)


embedding_model= GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview",output_dimensionality=768)

vectore_store= PineconeVectorStore.from_documents(
    index_name= index,
    embedding= embedding_model,
    documents=chunks
)
print("your Spark PDF is Successfully Uploaded into PineCone Cloud")









