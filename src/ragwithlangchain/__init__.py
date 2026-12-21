from dotenv import load_dotenv
from importlib.metadata import version
load_dotenv()
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
core_version = version("langchain_core")
lg_version = version("langgraph")

def main() -> None:
    print("Hello from ragwithlangchain!")
    print(f"langchain_core version: {core_version}")
    print(f"langgraph graph version: {lg_version}")


    llm = ChatOpenAI(
        model_name="deepseek-chat",
        # api_key="sk-decccb22f60e4361ac1df4de987615d4",
        base_url="https://api.deepseek.com/v1", 
        temperature=0
    )
    response = llm.invoke("你好，请介绍一下你自己")
    print(response.content)



if __name__== "__main__":
    main()
    pass