from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableParallel , RunnableLambda, RunnablePassthrough


load_dotenv()

first_prompt=ChatPromptTemplate.from_messages(
    [
        ("system",
         """
You are Ai Agent Answer Quickly in two lines 
        """
         ),
         ("human",
          "Explain {topic}"
          )
    ]
)
second_prompt=ChatPromptTemplate.from_messages(
    [
        ("system"
         """
You Are Computer Scicnce Expert Professor Provide detail Explanation with example 
         """
        ),
        ("human",
         "Explain {topic}"
         )
    ]
)

parser= StrOutputParser()

model=ChatGroq(model="openai/gpt-oss-120b")

short=input("Enter Any Topic for Short Explanation")
long= input("Enter Any Topic For detail Explanation")

chain = RunnableParallel({
     "short":RunnableLambda(lambda x :x ["short"]) | first_prompt | model | parser,
     "detail":RunnableLambda(lambda x:x ["detail"]) | second_prompt | model | parser
}
)

response= chain.invoke({
    "short":{"topic":short},
    "detail":{"topic":long}
})

print("short\n", response["short"])
print("detail\n",response["detail"])