from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()

prompt= ChatPromptTemplate.from_template(
    "Explain {topic} in simple word"
)

model=ChatGroq(model="openai/gpt-oss-120b")   # we are connecting all three together this time we dont need to invoke 

parser= StrOutputParser()

chain= prompt | model | parser

result= chain.invoke("Flutter")

print(result)


