import os 
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode 
from langgraph.checkpoint.memory import InMemorySaver
from src.agents.state import State 
from src.agents.nodes import model_node,tools_condition,tools
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver

class Agent:
    def __init__(self,conn):
        self.checkpointer = PyMySQLSaver(conn)
        self.checkpointer.setup()
        
    def build_graph(self):   
        builder = StateGraph(State)
        builder.add_edge(START,'llm')
        builder.add_node('llm',model_node)
        builder.add_node('tools',ToolNode(tools))
        builder.add_conditional_edges('llm',tools_condition,
                                    {'tools':'tools','__END__':END})
        builder.add_edge('tools','llm')

        graph = builder.compile(checkpointer=self.checkpointer)
        return graph 