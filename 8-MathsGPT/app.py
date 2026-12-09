import streamlit as st
import numexpr
import sympy

from langchain_groq import ChatGroq
from langchain_core.tools import Tool
from langchain_core.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_classic.chains import LLMChain
from langchain_classic.agents import (
    AgentExecutor,
    create_tool_calling_agent
)
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler


# --------------------------------------------------
# 1. STREAMLIT APPLICATION SETUP
# --------------------------------------------------

st.set_page_config(
    page_title="MathsGPT - Maths Problem Solver",
    page_icon="🧮"
)

st.title("🧮 MathsGPT - Math Problem Solver")
st.caption("Solve mathematical problems with step-by-step explanations.")


# --------------------------------------------------
# 2. GROQ API KEY
# --------------------------------------------------

groq_api_key = st.sidebar.text_input(
    label="Groq API Key",
    type="password"
)

if not groq_api_key:
    st.info("Please add your Groq API key to continue.")
    st.stop()


# --------------------------------------------------
# 3. INITIALIZE GROQ MODEL
# --------------------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    groq_api_key=groq_api_key,
    temperature=0
)


# --------------------------------------------------
# 4. WIKIPEDIA TOOL
# --------------------------------------------------

wikipedia_wrapper = WikipediaAPIWrapper()

wikipedia_tool = Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description=(
        "Use this tool to search Wikipedia for factual "
        "information about people, places, science, history "
        "and general knowledge."
    )
)


# --------------------------------------------------
# 5. CALCULATOR TOOL
# --------------------------------------------------

def calculate(expression):
    """Evaluate a mathematical expression."""

    try:
        expression = expression.strip()
        expression = expression.replace("^", "**")

        result = numexpr.evaluate(expression)

        return str(result.item())

    except Exception:
        try:
            result = sympy.sympify(expression)
            return str(result.evalf())

        except Exception as e:
            return f"Calculation error: {e}"


calculator = Tool(
    name="Calculator",
    func=calculate,
    description="""
    Use this tool to evaluate mathematical expressions.

    Supports:
    - Addition, subtraction, multiplication and division
    - Percentages and discounts
    - Profit and loss calculations
    - Fractions and decimals
    - Powers and square roots

    Input must be a mathematical expression.
    Convert word problems into expressions before using this tool.
    """
)


# --------------------------------------------------
# 6. REASONING TOOL
# --------------------------------------------------

reasoning_prompt = PromptTemplate(
    input_variables=["question"],
    template="""
    You are a mathematical problem-solving assistant.

    Solve the following question logically.

    Instructions:
    1. Understand the given information.
    2. Identify the mathematical operations required.
    3. Show calculations step by step.
    4. Explain each step in simple language.
    5. Provide the final answer clearly.

    Question: {question}

    Detailed Solution:
    """
)

reasoning_chain = LLMChain(
    llm=llm,
    prompt=reasoning_prompt
)

reasoning_tool = Tool(
    name="Reasoning",
    func=reasoning_chain.run,
    description="""
    Use this tool for mathematical word problems,
    logical reasoning and problems that need multiple steps.
    It provides a detailed solution.
    """
)


# --------------------------------------------------
# 7. COMBINE ALL TOOLS
# --------------------------------------------------

tools = [
    wikipedia_tool,
    calculator,
    reasoning_tool
]


# --------------------------------------------------
# 8. CREATE TOOL-CALLING AGENT
# --------------------------------------------------

agent_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an intelligent MathsGPT assistant.

        For mathematical questions:
        1. Understand the complete question.
        2. Use the Calculator tool for numerical calculations.
        3. Use the Reasoning tool for complex word problems.
        4. Verify the numerical result before answering.
        5. Never invent calculation results.

        For general knowledge questions:
        Use Wikipedia when required.

        Always provide a useful answer.
        """
    ),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])

agent = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=agent_prompt
)

assistant_agent = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=5
)


# --------------------------------------------------
# 9. STREAMLIT CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm MathsGPT. Ask me any mathematical "
                "question, and I'll explain the solution step by step."
            )
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# --------------------------------------------------
# 10. USER QUESTION
# --------------------------------------------------

question = st.text_area(
    "Enter your question:",
    value="",
    placeholder="Example: I have 5 bananas and 7 grapes...",
    height=120
)


if st.button("Find My Answer", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:
                with st.spinner("Solving your question..."):

                    # Step 1: Run the agent
                    st_cb = StreamlitCallbackHandler(
                        st.container(),
                        expand_new_thoughts=False
                    )

                    agent_result = assistant_agent.invoke(
                        {"input": question},
                        config={"callbacks": [st_cb]}
                    )

                    agent_answer = agent_result["output"]

                    # Step 2: Generate a detailed explanation
                    explanation_prompt = f"""
                    You are a friendly mathematics tutor.

                    User's question:
                    {question}

                    Result from the mathematics agent:
                    {agent_answer}

                    Explain the solution in simple language.

                    STRICT FORMATTING RULES:
                    - Do NOT use tables.
                    - Do NOT use columns.
                    - Use numbered steps.
                    - Show each calculation clearly.
                    - Explain why each operation is performed.
                    - Do not invent new numbers.
                    - Finish with a clearly labelled Final Answer.

                    Use this structure:

                    Step 1: Explain the first calculation.

                    Step 2: Explain the next calculation.

                    Continue as needed.

                    Final Answer:
                    Give the final answer in a complete sentence.
                    """

                    detailed_response = llm.invoke(
                        explanation_prompt
                    )

                    response = detailed_response.content

                # Step 3: Display the answer
                st.markdown(response)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as e:
                st.error(f"An error occurred: {e}")
