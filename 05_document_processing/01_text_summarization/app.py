
import streamlit as st
import validators
import os

from pathlib import Path
from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import (
    YoutubeLoader,
    UnstructuredURLLoader
)

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

# --------------------------------------------------
# Streamlit App
# --------------------------------------------------

st.set_page_config(
    page_title="LangChain: Summarize Text From YT or Website",
    page_icon="🦜"
)

st.title("🦜 LangChain: Summarize Text From YT or Website")
st.subheader("Summarize URL")

# --------------------------------------------------
# Get Groq API Key and URL
# --------------------------------------------------

with st.sidebar:
    groq_api_key = st.text_input(
        "Groq API Key",
        value="",
        type="password"
    )

generic_url = st.text_input(
    "URL",
    label_visibility="collapsed"
)

# --------------------------------------------------
# Prompt Template
# --------------------------------------------------

prompt_template = """
Provide a summary of the following content in approximately 300 words.

Content:
{text}

Summary:
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["text"]
)

# --------------------------------------------------
# Summarization Button
# --------------------------------------------------

if st.button("Summarize the Content from YT or Website"):

    # Validate inputs
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("Please provide the Groq API Key and URL.")

    elif not validators.url(generic_url):
        st.error("Please enter a valid YouTube or website URL.")

    else:
        try:
            with st.spinner("Fetching content and generating summary..."):

                # Initialize Groq model
                llm = ChatGroq(
                    model="openai/gpt-oss-120b",
                    groq_api_key=groq_api_key,
                    temperature=0
                )

                # Load YouTube or website content
                if "youtube.com" in generic_url or "youtu.be" in generic_url:

                    loader = YoutubeLoader.from_youtube_url(
                        generic_url,
                        add_video_info=False
                    )

                else:

                    loader = UnstructuredURLLoader(
                        urls=[generic_url],
                        ssl_verify=True,
                        headers={
                            "User-Agent": "Mozilla/5.0"
                        }
                    )

                # Extract documents
                docs = loader.load()

                if not docs:
                    st.error("No content could be extracted from this URL.")
                    st.stop()

                # Create summarization chain
                chain = load_summarize_chain(
                    llm,
                    chain_type="stuff",
                    prompt=prompt
                )

                # Generate summary
                response = chain.invoke({
                    "input_documents": docs
                })

                # Display summary
                st.subheader("Summary")
                st.success(response["output_text"])

        except Exception as e:
            st.error("Something went wrong while generating the summary.")
            st.exception(e)
