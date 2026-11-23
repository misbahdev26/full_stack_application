from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore


load_dotenv()

embedding_name=HuggingFaceEmbeddings()

vectorestore=PineconeVectorStore(
    index_name="rag-pdf",
    embedding=embedding_name
)

retreiver= vectorestore.as_retriever(
    search_type="mmr", 
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.7,
    },
)

model=ChatGroq(model="openai/gpt-oss-120b")

prompt= ChatPromptTemplate.from_messages(
    [
        ("system",
         """
You are Ai Agent That Summarize the PDF

Use only the provided Context in the document
if the answer not found in the PDF
say: could not find it in document 
        """
         ),
         ("human",
          """
      Context:
      {context}

      Question:
      {question}

         """)
    ]
)


while True:

    user=input("Ask Any Question about your PDF")

    if user.strip() =="0":
        break

    if not user:
        
     print("Please Enter Question")
     
     continue


    result=retreiver.invoke(user)

    context="\n\n".join([
        doc.page_content for doc in result 
    ])

    final= prompt.invoke({
        "context":context,
        "question":user
    })
    response= model.invoke(final)

    print(response.content)
