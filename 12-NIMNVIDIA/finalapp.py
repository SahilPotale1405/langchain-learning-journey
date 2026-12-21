import streamlit as st
import os
# NVIDIA
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_huggingface import HuggingFaceEmbeddings
# PDF loader
from langchain_community.document_loaders import PyPDFDirectoryLoader

# Text splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Document and retrieval chains
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

# Prompts and output parser
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser

# Vector database
from langchain_community.vectorstores import FAISS

from dotenv import load_dotenv
load_dotenv()

## Load the NVidia API KEY

os.environ['NVIDIA_API_KEY']=os.getenv('NVIDIA_API_KEY')

llm=ChatNVIDIA(model="thinkingmachines/inkling-2-mini")

def vector_embedding():
    if "vectors" not in st.session_state:

        st.session_state.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        st.session_state.loader = PyPDFDirectoryLoader("./us_census")

        st.session_state.docs = st.session_state.loader.load()

        print("PDF documents loaded:", len(st.session_state.docs))

        if not st.session_state.docs:
            st.error("No PDF documents found. Check the us_census folder.")
            return

        st.session_state.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=50
        )

        st.session_state.final_documents = (
            st.session_state.text_splitter.split_documents(
                st.session_state.docs[:30]
            )
        )

        print("Final document chunks:", len(st.session_state.final_documents))

        if not st.session_state.final_documents:
            st.error("No text chunks generated from PDFs.")
            return

        st.session_state.vectors = FAISS.from_documents(
            st.session_state.final_documents,
            st.session_state.embeddings
        )

        print("FAISS vector database created successfully!")

st.title("Nvidia NIM Demo")

prompt= ChatPromptTemplate.from_template(
"""
Answer the questions based on the provided context only.
Please provide the most accurate response based on the question
<context>
{context}
<context>
Qusetions:{input}

"""
)


prompt1=st.text_input("Enter your question from documents")

if st.button("Document Embedding"):
    vector_embedding()
    st.write("FAISS Vector Store DB Is Ready Using NvidiaEmbedding")

import time
if prompt1:
    document_chain=create_stuff_documents_chain(llm,prompt)
    retriever=st.session_state.vectors.as_retriever()
    retrieval_chain=create_retrieval_chain(retriever,document_chain)
    start=time.process_time()
    response=retrieval_chain.invoke({'input':prompt1})
    print("Response time :",time.process_time()-start)
    st.write(response['answer'])

    # Write a streamlit expander
    with st.expander("Document Similarrity Search"):
        # find the relevant chunks
        for i , doc in enumerate(response["context"]):
            st.write(doc.page_content)
            st.write("------------------------------------")