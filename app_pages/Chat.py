import streamlit as st 
from src.agents.graph import Agent
from langchain_core.messages import AIMessage,ToolMessage
from sqlalchemy import create_engine
from sqlalchemy.engine import URL 
 
from dotenv import load_dotenv 
import os 

load_dotenv()


@st.cache_resource
def get_engine():
    db_url = URL.create(drivername='mysql+pymysql',
               username=os.environ['user'],
               password=os.environ['pw'],
               host=os.environ['host'],
               port=os.environ['port'],
               database=os.environ['db_name'])
    
    engine = create_engine(
        url = db_url, 
        pool_size=4,
        pool_timeout=40,
        max_overflow=10,
        pool_recycle=1800,
        pool_pre_ping=True,
            connect_args={"autocommit": True}
    )

    return engine

engine = get_engine()
conn = engine.raw_connection()

@st.cache_resource()
def get_agent(_conn):
    agent_obj = Agent(_conn)
    config = {'configurable':{'thread_id':1}}
    agent = agent_obj.build_graph()
    return config , agent 

st.title('Smart Defect Inspection System')
st.info(':green[This Agent has access to details regarding the manufactured products]')
st.text("")

if st.session_state.get('messages') is None:
    st.session_state['messages'] = []

for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

if prompt:=st.chat_input("What's your query?"):
    st.session_state['messages'].append({'role':'user','content':prompt})

    with st.chat_message('user'):
        st.markdown(prompt)

    config, agent = get_agent(conn)

    with st.chat_message('assistant'):
        for event in agent.stream({'messages':[{'role':'user','content':prompt}]},config=config,stream_mode='updates'):
            for node,data in event.items():
                for message in data.get('messages',[]):
                    if isinstance(message,AIMessage):
                        final_response = message.content
                    elif isinstance(message,ToolMessage):
                        with st.expander('Tool Calls'):
                            st.write(
                                f"`{message.name}` ✅"
                            )   

        st.session_state['messages'].append({'role':'assistant','content':final_response})

        st.markdown(final_response)
