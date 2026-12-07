
import streamlit as st
from pathlib import Path
import sqlite3

from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent, SQLDatabaseToolkit
from langchain_classic.agents import AgentType
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from sqlalchemy import create_engine, URL
from langchain_groq import ChatGroq


st.set_page_config(page_title="LangChain: Chat with SQL DB", page_icon="🦜")
st.title("🦜 Langchain:Chat with SQL DB")

LOCALDB="USE_LOCALDB"
MYSQL="USE_MYSQL"

radio_opt=["Use SQLLite 3 database- Student.db","connect to you SQL Database"]

selected_opt=st.radio(label="Choose the DB which you want to chat",options=radio_opt)

if radio_opt.index(selected_opt)==1:
    db_uri=MYSQL
    mysql_host=st.sidebar.text_input("Provide My SQL Host")
    mysql_user=st.sidebar.text_input("MYSQL User")
    mysql_password=st.sidebar.text_input("MYSQL password",type="password")
    mysql_db=st.sidebar.text_input("MySQL database")
else:
    db_uri=LOCALDB


api_key = st.sidebar.text_input(
    label="Groq API KEY",
    type="password"
)

if not api_key:
    st.info("Please enter the Groq API Key to continue")
    st.stop()

llm = ChatGroq(
    groq_api_key=api_key,
    model_name="openai/gpt-oss-20b",
    temperature=0,
    streaming=True
)


@st.cache_resource(ttl="2h")
def configure_db(db_uri,mysql_host=None,mysql_user=None,mysql_password=None,mysql_db=None):
    if db_uri==LOCALDB:
        dbfilepath=(Path(__file__).parent/"student.db").absolute()
        print(dbfilepath)
        creator = lambda: sqlite3.connect(f"file:{dbfilepath}?mode=ro",uri = True)
        return SQLDatabase(
    create_engine(
        f"mysql+mysqlconnector://{mysql_user}:{mysql_password}@{mysql_host}/{mysql_db}"
    )
)
    elif db_uri==MYSQL:
        if not (mysql_host and mysql_user and mysql_password and mysql_db):
            st.error("please provide all MYSQL connection details.")
            st.stop()
        connection_url = URL.create(
            drivername="mysql+mysqlconnector",
            username=mysql_user,
            password=mysql_password,
            host=mysql_host,
            port=3306,
            database=mysql_db
        )
        

        return SQLDatabase(create_engine(connection_url))


if db_uri==MYSQL:
    db=configure_db(db_uri,mysql_host,mysql_user,mysql_password,mysql_db)
else:
    db=configure_db(db_uri)

print("Available tables:", db.get_usable_table_names())

## toolkit
toolkit = SQLDatabaseToolkit(db=db, llm=llm)

agent = create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    verbose=True,
    agent_type="tool-calling"
)


# Chat history
if "messages" not in st.session_state or st.sidebar.button("Clear History"):
    st.session_state["messages"] = [
        {"role": "assistant", "content": "How can I help you?"}
    ]

# Display previous messages
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input - only ONE input
user_query = st.chat_input("Ask me anything from database")

if user_query:
    # Display user question
    st.session_state["messages"].append({
        "role": "user",
        "content": user_query
    })

    with st.chat_message("user"):
        st.write(user_query)

    # Execute SQL agent
    with st.chat_message("assistant"):
        streamlit_callback = StreamlitCallbackHandler(
            st.container()
        )

        response = agent.invoke(
            {"input": user_query},
            config={"callbacks": [streamlit_callback]}
        )

        answer = response["output"]

        st.session_state["messages"].append({
            "role": "assistant",
            "content": answer
        })

        st.write(answer)
