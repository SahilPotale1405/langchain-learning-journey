import streamlit as st

from langchain_groq import ChatGroq

from langchain_classic.chains import LLMMathChain, LLMChain

from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_classic.agents import (
    initialize_agent,
    AgentType
)

from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

## Set upi the Stramlit app
st.set_page_config(page_title="Text To Math Problem Solver And Data Search Assistant",page_icon="🧮")
st.title("Text To Math Problem Solver Uing OpenAI Groq Model")

groq_api_key=st.sidebar.text_input(label="Groq API Key",type="password")


if not groq_api_key:
    st.info("Please add your Groq APPI key to continue")
    st.stop()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    groq_api_key=groq_api_key,
    temperature=0
)


## Initializing the tools
wikipedia_wrapper=WikipediaAPIWrapper()
wikipedia_tool=Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description="A tool for searching the Internet to find the vatious information on the topics mentioned"

)

## Initializa the MAth tool

math_chain=LLMMathChain.from_llm(llm=llm)
calculator=Tool(
    name="Calculator",
    func=math_chain.run,
    description="A tools for answering math related questions. Only input mathematical expression need to bed provided"
)

prompt = """
You are a mathematical problem-solving assistant.

Solve the user's question logically.

Instructions:
1. Identify all the given values.
2. Explain what operation is required.
3. Show every calculation step.
4. Explain each step in simple language.
5. Provide the final answer clearly.

Never return only the final answer.

Question: {question}

Detailed Solution:
"""

prompt_template=PromptTemplate(
    input_variables=["question"],
    template=prompt
)

## Combine all the tools into chain
chain=LLMChain(llm=llm,prompt=prompt_template)

reasoning_tool = Tool(
    name="Reasoning tool",
    func=chain.run,
    description="""
    Use this tool to solve mathematical word problems
    and provide detailed, step-by-step explanations.
    Always use it when the user asks a maths question.
    """
)

## initialize the agents

assistant_agent=initialize_agent(
    tools=[wikipedia_tool,calculator,reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)

if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assistant","content":"Hi, I'm a MAth chatbot who can answer all your maths questions"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])

## LEts start the interaction
question=st.text_area("Enter youe question:","I have 5 bananas and 7 grapes. I eat 2 bananas and give away 3 grapes. Then I buy a dozen apples and 2 packs of blueberries. Each pack of blueberries contains 25 berries. How many total pieces of fruit do I have at the end?")

if st.button("find my answer"):
    if question:
        with st.spinner("Generate response.."):
            st.session_state.messages.append({"role":"user","content":question})
            st.chat_message("user").write(question)

            st_cb=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
            # Step 1: Run the agent with its tools
            agent_result = assistant_agent.invoke(
                {"input": question},
                config={"callbacks": [st_cb]}
            )

            agent_answer = agent_result["output"]

            # Step 2: Ask the LLM to provide a detailed explanation
            explanation_prompt = f"""
            `You are a friendly maths tutor.

            Solve the following question and explain it step by step.

            Question:
            {question}

            Initial answer:
            {agent_answer}

            STRICT FORMATTING RULES:
            - Do NOT use tables.
            - Do NOT use Markdown tables.
            - Do NOT use columns.
            - Write in simple paragraphs and numbered steps.
            - Show calculations using mathematical expressions.
            - Explain each calculation in one or two sentences.
            - Finish with a clearly labelled Final Answer.

            Use exactly this structure:

            Step 1: [First calculation]
            Explain the calculation.

            Step 2: [Second calculation]
            Explain the calculation.

            Step 3: [Continue as needed]

            Final Answer:
            [Explain the final result in a complete sentence.]

            Make the explanation easy for a beginner to understand.
            """

            detailed_response = llm.invoke(explanation_prompt)
            response = detailed_response.content

            # Step 3: Display the detailed answer
            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })

            st.write("### Response:")
            st.success(response)

    else:
        st.warning("Please enter the question")









