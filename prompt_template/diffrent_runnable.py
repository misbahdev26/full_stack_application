from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda


load_dotenv()

prompt1=ChatPromptTemplate.from_messages(
    [
        ("system",
         """
You Are Ai Assistant you need to give the answer quickly in two lines
         """
         ),
         ("human",
          "Explain {topic}"
          )
    ]
)
prompt2=ChatPromptTemplate.from_messages(
    [
        ("system",
         """
You Are Ai Assistant you need to give the answer in detail with example
         """
         ),
         ("human",
          "Explain {topic}"
          )
    ]
)

print("Press 0 To Terminate The Execuation ")

model=ChatGroq(model="openai/gpt-oss-120b")

parser=StrOutputParser()

while True:
    user1=input("Ask Any Question for short ")
    user2= input("Ask Any Question for detail")

    if user1.strip =="0" or user2.strip() =="0":
        break
    if not user1.strip() or  user2.strip():
        print("Enter Question")
        continue

    chain=RunnableParallel({
        "short":RunnableLambda(lambda x:x ["short"]) |prompt1 | model | parser,
        "detail": RunnableLambda(lambda x:x ["detail"]) | prompt2 | model | parser
    })

    response= chain.invoke({
        "short":{"topic":user1},
        "detail":{"topic": user2}
    })

    print("short\n",response["short"])
    print("detail\n",response["detail"])
    