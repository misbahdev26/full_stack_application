from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel

load_dotenv()

first_prompt= ChatPromptTemplate.from_template(
    "Define {topic} in two lines "
)

second_prompt= ChatPromptTemplate.from_template(
    "Explain {topic} in detail"
)

model=ChatGroq(model="openai/gpt-oss-120b")
parser=StrOutputParser()

chain=RunnableParallel({
    "short":first_prompt | model | parser,
    "detailed":second_prompt | model | parser
})
topic="Flutter App"

result = chain.invoke("topic:" "Flutter App")

print(result["short"])
print(result["detailed"])
