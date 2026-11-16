from typing import Dict, Any
from langgraph.graph import StateGraph, END
from .agents.router import router as router_node
from .agents.product_agent import product_agent
from .agents.order_agent import order_agent
from .agents.returns_agent import returns_agent
from .agents.escalation_agent import escalation_agent

def build_graph(llm=None, llm_meta: dict | None = None):
    g = StateGraph(dict)
    g.add_node("Router",  lambda s: router_node({**s}, llm=llm))
    g.add_node("PRODUCT", lambda s: product_agent({**s}, llm=llm))
    g.add_node("ORDER",   lambda s: order_agent({**s}, llm=llm))
    g.add_node("RETURNS", lambda s: returns_agent({**s}, llm=llm))
    g.add_node("ESCALATE",lambda s: escalation_agent({**s}, llm=llm))
    g.set_entry_point("Router")

    def choose_next(state: Dict[str, Any]):
        return state.get("routing_decision", "SAFE_FALLBACK")

    g.add_conditional_edges(
        "Router",
        choose_next,
        {"PRODUCT": "PRODUCT", "ORDER": "ORDER", "RETURNS": "RETURNS", "ESCALATE": "ESCALATE", "SAFE_FALLBACK": END},
    )
    g.add_edge("PRODUCT", END)
    g.add_edge("ORDER", END)
    g.add_edge("RETURNS", END)
    g.add_edge("ESCALATE", END)

    compiled = g.compile()
    # optional: expose llm so orchestrator can re-use for STM summary
    if llm is not None:
        setattr(compiled, "_llm", llm)

    if llm_meta:
        print(f"[Graph] Using LLM provider={llm_meta.get('provider')} model={llm_meta.get('model')} temp={llm_meta.get('temperature')}")
    return compiled