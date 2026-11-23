from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda

load_dotenv()

model=ChatGroq(model="openai/gpt-oss-120b")

parser=StrOutputParser()

short_prompt= ChatPromptTemplate.from_template("Expalin {topic} in two lines")

detail_prompt= ChatPromptTemplate.from_template("Explain {topic} in detail")


chain=RunnableParallel({
    "short":RunnableLambda(lambda x:x ["short"]) | short_prompt | model | parser,
    "detailed":RunnableLambda(lambda x: x ["detailed"]) |detail_prompt | model | parser
})

result= chain.invoke({
    "short":{"topic:":"Machine Learning"},
    "detailed":{"topic: ": "RAG"}
})

print(result['short']) 
print(result["detailed"])


