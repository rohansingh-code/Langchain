"""
========================================================
LESSON 1 — SIMPLE AI AGENT
Run:
    python src/agent.py

What I am learning:
1. How to connect an AI model
2. How to create tools
3. How to give tools to an AI agent
4. How the AI uses tools
========================================================
"""

# ------------------------------------------------------
# STEP 1 — Load API Key from .env file
# ------------------------------------------------------

# load_dotenv() reads variables from .env file
from dotenv import load_dotenv

# Load the GROQ_API_KEY into environment
load_dotenv()


# ------------------------------------------------------
# STEP 2 — Create the AI Model
# ------------------------------------------------------

# ChatGroq lets me use Groq LLMs
from langchain_groq import ChatGroq

# Creating the AI model
llm = ChatGroq(

    # Model name
    model="llama-3.3-70b-versatile",

    # temperature=0 means less randomness
    # better for tools and calculations
    temperature=0
)


# ------------------------------------------------------
# STEP 3 — Create Tools
# ------------------------------------------------------

# @tool converts normal Python functions
# into tools that the AI agent can use

from langchain_core.tools import tool


@tool
def multiply(a: float, b: float) -> float:

    """
    Multiply two numbers
    """

    # return multiplication result
    return a * b


@tool
def add(a: float, b: float) -> float:

    """
    Add two numbers
    """

    # return addition result
    return a + b


@tool
def word_count(text: str) -> int:

    """
    Count total words in a sentence
    """

    # split sentence into list of words
    words = text.split()

    # len() gives total number of words
    return len(words)


# ------------------------------------------------------
# STEP 4 — Store All Tools in a List
# ------------------------------------------------------

# The agent can only use tools present in this list
tools = [multiply, add, word_count]


# ------------------------------------------------------
# STEP 5 — Create the Agent
# ------------------------------------------------------

# create_react_agent creates an AI agent
# that can think and use tools

from langgraph.prebuilt import create_react_agent

agent = create_react_agent(

    # AI model
    model=llm,

    # tools available to AI
    tools=tools,

    # Instructions for the AI
    prompt="""
    You are a helpful AI assistant.

    Rules:
    - Use tools for math problems
    - Only use provided tools
    - If no tool is needed, answer normally
    """
)


# ------------------------------------------------------
# STEP 6 — Function to Talk to the Agent
# ------------------------------------------------------

def run_agent(user_question: str):

    print("\n===================================")
    print("USER QUESTION:")
    print(user_question)
    print("===================================\n")

    try:

        # Send question to the AI agent
        result = agent.invoke({

            # LangChain expects messages in this format
            "messages": [("human", user_question)]
        })

        # Get final AI answer
        final_answer = result["messages"][-1].content

        print("AI ANSWER:")
        print(final_answer)

    except Exception as e:

        # Print error if something goes wrong
        print("Error:", e)


# ------------------------------------------------------
# STEP 7 — Run Test Questions
# ------------------------------------------------------

if __name__ == "__main__":

    # Multiplication question
    run_agent("What is 10 multiplied by 5?")

    # Addition question
    run_agent("Add 20 and 30")

    # Word count question
    run_agent("How many words are in 'I love learning AI agents'?")

    # Normal question without tool
    run_agent("What is the capital of India?")