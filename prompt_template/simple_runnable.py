from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel , RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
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
You Are Computer Scicnce Expert Professor Provide detail Explanation 
         """
        ),
        ("human",
         "Explain {topic}"
         )
    ]
)
parser=StrOutputParser()

model=ChatGroq(model="openai/gpt-oss-120b")

print("-------------- Press 0 To Closed The Chatbot ----------------")

while True:
      user=input("Enter Both to get short and long answer")

      if user.strip() == "0":
            break

      if not user:
            print("Asl Question")
            continue
      chain=RunnableParallel({
     "short":first_prompt|model | parser,
     "detail":second_prompt | model | parser
})     
      response = chain.invoke({
       "topic":user
         })

      print("short\n",response["short"])
      print("detail\n",response["detail"])