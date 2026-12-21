import os
import gradio as gr
import spaces
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_community.utilities import (
    ArxivAPIWrapper,
    WikipediaAPIWrapper
)

from langchain_community.tools import (
    ArxivQueryRun,
    WikipediaQueryRun,
    DuckDuckGoSearchResults
)

from langchain_classic.agents import (
    AgentExecutor,
    create_tool_calling_agent
)

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

@spaces.GPU
def gpu_placeholder():
    return "This application uses an external API and does not need GPU computation."
# Load environment variables
load_dotenv()


# --------------------------------------------------
# 1. Initialize Search Tools
# --------------------------------------------------

arxiv_wrapper = ArxivAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=200
)

arxiv = ArxivQueryRun(api_wrapper=arxiv_wrapper)

api_wrapper = WikipediaAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=200
)

wiki = WikipediaQueryRun(api_wrapper=api_wrapper)

search = DuckDuckGoSearchResults(name="Search")

tools = [search, arxiv, wiki]


# --------------------------------------------------
# 2. Define Chatbot Function
# --------------------------------------------------

def chat(message, history):

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise gr.Error("GROQ_API_KEY is not configured.")

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="openai/gpt-oss-120b",
        temperature=0,
        streaming=False
    )

    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful assistant. "
            "Use the available tools to answer questions when needed."
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad")
    ])

    agent = create_tool_calling_agent(
        llm,
        tools,
        prompt_template
    )

    search_agent = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True
    )

    result = search_agent.invoke({
        "input": message,
        "chat_history": history
    })

    return result["output"]


# --------------------------------------------------
# 3. Create Gradio Interface
# --------------------------------------------------

demo = gr.ChatInterface(
    fn=chat,
    title="LangChain - Chat With Search",
    description=(
        "Ask questions and search the web, "
        "Wikipedia, and Arxiv using a LangChain agent."
    ),
    examples=[
        "What is machine learning?",
        "Find recent research papers on RAG.",
        "Explain LangChain agents."
    ],
    
)


# --------------------------------------------------
# 4. Launch Application
# --------------------------------------------------

if __name__ == "__main__":
    demo.launch()