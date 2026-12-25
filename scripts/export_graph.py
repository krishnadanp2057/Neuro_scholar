"""Print the agent's LangGraph topology as a Mermaid diagram (paste into the README / docs)."""
from neuroscholar.cache import PaperCache
from neuroscholar.config import Settings
from neuroscholar.graph import build_graph
from neuroscholar.llm import LLMClient

graph = build_graph(LLMClient(chat=object()), [], PaperCache(":memory:"), Settings())
print(graph.get_graph().draw_mermaid())
