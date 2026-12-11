import streamlit as st
import validators
import os

from langchain_openai import ChatOpenAI
from pathlib import Path
from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import (
    YoutubeLoader,
    UnstructuredURLLoader
)

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")


## sstreamlit APP
st.set_page_config(page_title="LangChain: Summarize Text From YT or Website", page_icon="🦜")
st.title("🦜 LangChain: Summarize Text From YT or Website")
st.subheader('Summarize URL')



## Get the Groq API Key and url(YT or website)to be summarized

generic_url = st.text_input(
    "URL",
    label_visibility="collapsed"
)

prompt_template = """
Provide a summary of the following content in 300 words:
Content: {text}
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["text"]
)

if st.button("Summarize the Content from YT or Website"):

    if not HF_TOKEN:
        st.error("Hugging Face API token not found in .env file")

    elif not generic_url.strip():
        st.error("Please enter a URL")

    elif not validators.url(generic_url):
        st.error("Please enter a valid URL")

    else:
        try:
            with st.spinner("Processing..."):
                llm = ChatOpenAI(
                    model="google/gemma-4-26B-A4B-it:deepinfra",
                    base_url="https://router.huggingface.co/v1",
                    api_key=HF_TOKEN,
                    temperature=0.7,
                    max_tokens=500
                )

                if "youtube.com" in generic_url or "youtu.be" in generic_url:
                    loader = YoutubeLoader.from_youtube_url(
                    generic_url,
                    add_video_info=False,
                    language=["en", "hi", "mr", "gu"]
                )
                else:
                    loader = UnstructuredURLLoader(
                        urls=[generic_url],
                        ssl_verify=False,
                        headers={"User-Agent": "Mozilla/5.0"}
                    )

                docs = loader.load()

                chain = load_summarize_chain(
                    llm,
                    chain_type="stuff",
                    prompt=prompt
                )

                output_summary = chain.invoke(
                    {"input_documents": docs}
                )

                st.success(output_summary["output_text"])

        except Exception as e:
            st.exception(e)