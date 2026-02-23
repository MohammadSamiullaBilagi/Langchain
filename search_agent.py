from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

tavily = TavilyClient()


@tool
def search(query: str) -> str:
    """
    Tool that searches for internet

    Args:
        query: The query to search for

    Returns:
        The search result
    """
    print(f"Searching for {query}")
    return tavily.search(query=query)


llm = ChatOpenAI(model="gpt-4o-mini")
tools = [search]
agent = create_agent(model=llm, tools=tools)


def main():
    print(f"Hello from langchain")
    result = agent.invoke(
        {
            "messages": HumanMessage(
                content="search for 3 jobs for an ai engineer using langchain in bengaluru in linkedin and list their details"
            )
        }
    )
    print(result)


if __name__ == "__main__":
    main()
