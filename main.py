from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
import os
import time
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

index="rag-pdf"

directory=Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

directory.create_index(
    name= index,
    dimension= 768,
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


embedding_model= HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

vectore_store= PineconeVectorStore.from_documents(
    index_name= index,
    embedding= embedding_model,
    documents=chunks
)
print("your Spark PDF is Successfully Uploaded into PineCone Cloud")









