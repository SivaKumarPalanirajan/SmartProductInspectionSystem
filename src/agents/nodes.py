from dotenv import load_dotenv
import os 
from langchain_openai import ChatOpenAI 
from src.agents.tools import QueryProductDatabase,GetCurrentDate
from langchain_core.messages import SystemMessage
from langchain_community.tools import DuckDuckGoSearchRun

load_dotenv()

model_endpoint=os.environ["MODEL_ENDPOINT"]
model_name = os.environ["MODEL_NAME"]

model=ChatOpenAI(model=model_name,api_key='NONE',base_url=model_endpoint,extra_body={
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    })

ddg_search = DuckDuckGoSearchRun()

tools = [QueryProductDatabase,GetCurrentDate,ddg_search]

llm = model.bind_tools(tools)
SYSTEM_PROMPT = """You are an expert at Quality assurance and Product inspection. You have access to a MongoDB collection which contains records regarding various manufactured products. You have also have a tool to identify current date."""
def model_node(state):
    return {"messages":[llm.invoke([SystemMessage(SYSTEM_PROMPT)]+state['messages'])]} 

def tools_condition(state):
    last_msg = state['messages'][-1]
    if last_msg.tool_calls:
        return 'tools'
    return '__END__'