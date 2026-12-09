import streamlit as st
import openai
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import os
from dotenv import load_dotenv

load_dotenv()

## Langsmith tracking
os.environ['LANGCHAIN_API_KEY']=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]="Q&A Chatbot witj OPENAI"

##Prompt template
prompt= ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant. Please response to the user queries"),
        ("user","Question:{question}")
    ]
)

# def generate_response(question,api_key,llm,temperature,max_tokens):
#     openai.app_key=api_key
#     llm=ChatOpenAI(model=llm)
#     output_parser=StrOutputParser()
#     chain=prompt|llm|output_parser
#     answer=chain.invoke({'question':question})
#     return answer

def generate_response(question, api_key, llm, temperature, max_tokens):
    output_parser = StrOutputParser()

    chat_model = ChatOpenAI(
        model=llm,
        api_key=api_key.strip(),
        temperature=temperature,
        max_tokens=max_tokens
    )

    chain = prompt | chat_model | output_parser
    answer = chain.invoke({"question": question})

    return answer


##Title of the app
st.title("Enhanced Q&A Chatbot with OpenAI")

#Sidebar for setting
st.sidebar.title('Settings')
api_key=st.sidebar.text_input("Enter your Open AI api key:",type="password")

#Drop down to select various OpenAI models
llm=st.sidebar.selectbox("Select an Open AI Model",["gpt-4o","gpt-4-turbo","gpt-4"])

## Adjust response parameter
temperature= st.sidebar.slider("Temperature",min_value=0.0,max_value=1.0,value=0.7)
max_tokens = st.sidebar.slider("max_tokens",min_value=50,max_value=300,value=150)

##Main interface for user inpit
st.write("Go ahead and ask any question")
user_input=st.text_input("You")


if user_input:
    if not api_key.strip():
        st.warning("Enter your OpenAI API key in the sidebar.")
    else:
        try:
            with st.spinner("Generating response..."):
                response = generate_response(
                    user_input,
                    api_key,
                    llm,
                    temperature,
                    max_tokens
                )
            st.write("### Answer")
            st.write(response)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
else:
    st.write("Please provide the query")
