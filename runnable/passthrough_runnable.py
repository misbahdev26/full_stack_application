from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda


load_dotenv()

define_prompt=ChatPromptTemplate.from_messages(
    [
        ("system",
         """
You Are Ai Assistant code generator 
"""
         ),
         ("human",
          "{topic}")

    ]
)

explain_prompt=ChatPromptTemplate.from_messages(
    [
        ("system",
         """
     you are Ai Assistant The explain the Code in simple words

"""
         ),
         ("human",
          "\n{code}"
          )
    ]
)
parser= StrOutputParser()

model=ChatGroq(model="openai/gpt-oss-120b")

# first Chain Generate Code
seq= define_prompt | model | parser 

# second chain keep code and generate the explanation of the code
seq2= RunnableParallel({
    "coding":RunnablePassthrough(),
    "explain": RunnableLambda(lambda code:{"code":code}) | explain_prompt | model | parser
})

# combine both chain 
chain = seq | seq2

response =chain.invoke({
    "topic":"Please write a code for puzzle game in python "
})

print("\nGenerate Code ")
print(response["coding"])
print(response["explain"])