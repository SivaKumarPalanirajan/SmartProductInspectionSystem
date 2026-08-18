import streamlit as st 
from src.agents.graph import Agent
from langchain_core.messages import AIMessage,ToolMessage

@st.cache_resource
def get_agent():
    agent_obj = Agent()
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

    config, agent = get_agent()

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
