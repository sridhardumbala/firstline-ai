"""
Simple agent-flow visualization for Gradio.

Expected trace shape (flexible/defensive):
{
  "query": "Where is my order 12345?",
  "path": [{"agent": "ORDER"}, ...],     # optional; first item usually final agent
  "results": [{"active_agent": "ORDER", "final_response": "..."}],  # optional
  "routing_decision": "ORDER"  # optional
}
"""

from typing import Any, Dict, Optional
import matplotlib.pyplot as plt

# NetworkX is optional. If not installed, we fall back to a text-only plot.
try:
    import networkx as nx  # type: ignore
    _HAS_NX = True
except Exception:
    nx = None  # type: ignore
    _HAS_NX = False


def _infer_active_agent(trace: Dict[str, Any]) -> str:
    """Try multiple places to figure out which agent handled the query."""
    # 1) Path (common)
    try:
        if trace.get("path"):
            agent = trace["path"][0].get("agent")
            if agent:
                return str(agent)
    except Exception:
        pass

    # 2) Results (fallback)
    try:
        if trace.get("results"):
            agent = trace["results"][0].get("active_agent")
            if agent:
                return str(agent)
    except Exception:
        pass

    # 3) Router decision (fallback)
    agent = trace.get("routing_decision")
    if agent:
        return str(agent)

    # Default
    return "Router"


def visualize_agent_flow(trace: Optional[Dict[str, Any]]):
    """
    Create a matplotlib Figure visualizing the last query's agent flow.
    Returns a matplotlib.figure.Figure object (usable by Gradio's Plot component).
    """
    # No trace available
    if not trace or not isinstance(trace, dict):
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(0.5, 0.5, "No agent flow to display.\nAsk a question first.",
                ha="center", va="center", fontsize=10)
        ax.axis("off")
        return fig

    query_str = str(trace.get("query", "Unknown Query"))[:60]
    active_agent = _infer_active_agent(trace)

    # Known nodes & their layout (x, y)
    node_positions = {
        "User": (0, 2),
        "Router": (0, 0),
        "PRODUCT": (-2, -2),
        "ORDER": (0, -2),
        "RETURNS": (2, -2),
    }
    node_colors = {
        "User": "#cceeff",
        "Router": "#fff0b3",
        "PRODUCT": "#ccffcc",
        "ORDER": "#ffffcc",
        "RETURNS": "#ffcccc",
    }

    # If NetworkX is missing, draw a simple text-only panel
    if not _HAS_NX:
        fig, ax = plt.subplots(figsize=(10, 2.4))
        title = f"Agent Flow (no networkx) — Query: '{query_str}{'...' if len(trace.get('query','')) > 60 else ''}'"
        ax.set_title(title, fontsize=11)
        lines = [
            f"Active agent: {active_agent}",
            "Flow (assumed): User → Router → " + active_agent,
        ]
        ax.text(0.02, 0.6, "\n".join(lines), transform=ax.transAxes, fontsize=10, va="top")
        ax.axis("off")
        plt.tight_layout()
        return fig

    # With NetworkX available, draw a small directed graph
    G = nx.DiGraph()

    # Always include User
    G.add_node("User", pos=node_positions["User"], color=node_colors["User"])

    # We *assume* the router is part of the path (your LangGraph pipeline routes)
    G.add_node("Router", pos=node_positions["Router"], color=node_colors["Router"])
    G.add_edge("User", "Router")

    # Specialist node (possibly unknown)
    specialist = active_agent or "Router"
    if specialist not in node_positions:
        # Unknown; place it below Router
        node_positions[specialist] = (0, -4)
        node_colors[specialist] = "#e0e0e0"

    G.add_node(specialist, pos=node_positions[specialist], color=node_colors[specialist])
    G.add_edge("Router", specialist)

    # Draw
    fig, ax = plt.subplots(figsize=(10, 6))
    pos = nx.get_node_attributes(G, "pos")
    colors = [G.nodes[n]["color"] for n in G.nodes()]
    labels = {n: n.replace("_", "\n").title() for n in G.nodes()}

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=3500,
                           alpha=0.95, edgecolors="grey")
    nx.draw_networkx_edges(G, pos, ax=ax, width=2, arrows=True,
                           arrowsize=20, arrowstyle="->", edge_color="grey")
    nx.draw_networkx_labels(G, pos, ax=ax, labels=labels, font_size=9, font_weight="bold")

    title = f"Agent Flow for Query: '{query_str}{'...' if len(trace.get('query','')) > 60 else ''}'"
    ax.set_title(title, fontsize=12)
    ax.axis("off")
    plt.tight_layout()
    return fig
