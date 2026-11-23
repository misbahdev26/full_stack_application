from langchain_core.tools import tool

@tool # decorator
def value(name:str) -> str: # type hint or point org
    """generating a dostring for user
    """

    return f"hello how are you  {name} welcome to the Ai World"

result = value.invoke({"name": "Developer"})  # invoke the function

print(result)
print(value.name)
print(value.description)
print(value.args)




