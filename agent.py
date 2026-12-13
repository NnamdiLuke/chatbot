import dotenv
from typing import Any, cast
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_tavily import TavilySearch

dotenv.load_dotenv()


def get_weather(city: str) -> dict:
    """Get the current weather for a city.
    Arg:
        city: the name of the city
    """
    print("caaaaaled")
    return {"city": city, "weather": "sunny 22C"}


search_tool = TavilySearch(max_results=1)


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.5)
        self.iteration = 0

        self.messages: list[BaseMessage] = [
            SystemMessage(
                "Give short answers. use the provided tools whenever needed."
            ),
        ]

        self.agent = create_agent(model=self.llm, tools=[get_weather, search_tool])

    def chat_loop(self):
        while True:
            self.iteration += 1
            user_input = (
                input('Ask something:(type "q" to terminate): ').strip().lower()
            )

            if user_input == "q":
                print("Good luck")

            self.messages.append(HumanMessage(user_input))

            response = self.agent.invoke(cast(Any, {"messages": self.messages}))

            self.messages.append(response["messages"][-1])

            print(response["messages"][-1].content)


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
