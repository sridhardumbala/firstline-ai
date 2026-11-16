from pathlib import Path
from firstline_ai.utils.debug import debug_print

try:
    from dotenv import load_dotenv
    repo_root = Path(__file__).resolve().parents[2]
    load_dotenv(repo_root / ".env", override=True)
except Exception:
    pass

from typing import List, Tuple
from .graph import build_graph
from .config import get_llm, get_llm_config
from .utils.stm import ShortTermMemory
from langchain_core.messages import SystemMessage, HumanMessage

_SUMMARY_PROMPT = """You are a conversation summarizer.
Given the previous summary (may be empty) and the latest few turns, produce an updated, concise summary (<= 80 words).
Keep only user intent, key details (ids, brands, amounts), and agent commitments. Do not add facts."""

def _maybe_update_summary(stm: ShortTermMemory, llm) -> None:
    """Refresh rolling summary via LLM; safe no-op if anything is missing."""
    if not (stm and llm):
        return
    transcript = stm.recent_transcript(max_turns=stm.max_turns)
    try:
        msgs = [
            SystemMessage(content=_SUMMARY_PROMPT),
            SystemMessage(content=f"Previous summary:\n{stm.summary or '(none)'}"),
            HumanMessage(content=f"Recent turns:\n{transcript or '(none)'}\n\nUpdate the summary."),
        ]
        resp = llm.invoke(msgs)
        new_summary = (getattr(resp, "content", "") or "").strip()
        if new_summary:
            stm.summary = new_summary
    except Exception:
        pass

def process_retail_query(query: str, chat_history: List = None, graph=None, stm: ShortTermMemory | None = None):
    chat_history = chat_history or []
    stm = stm or ShortTermMemory()

    # Add the user turn to STM before routing
    try:
        stm.add_user(query)
    except Exception:
        pass

    initial_state = {
        "current_query": query,
        "messages": [],           # optional rolling LC messages if you use them
        "stm": stm,               # <-- NEW: pass memory into the graph
        "active_agent": None,
        "agent_scratchpad": "",
        "product_results": None,
        "order_results": None,
        "policy_results": None,
        "final_response": None,
        "error": None,
        "routing_decision": None,
    }

    try:
        g = graph or build_graph(llm=get_llm(), llm_meta=get_llm_config())
        final_state = g.invoke(initial_state)

        response_html = final_state.get("final_response") or "**[SAFE_FALLBACK]**<br>I couldn't generate a response."
        chat_history.append((query, response_html))

        # Refresh rolling summary using the same LLM used by the graph, if available.
        llm = getattr(g, "_llm", None) or get_llm()
        _maybe_update_summary(stm, llm)

        return chat_history, final_state
    except Exception as e:
        error_html = f"**[System Error]**<br>{str(e)}"
        chat_history.append((query, error_html))
        return chat_history, {"error": str(e), "stm": stm}


def _serialize_state_for_json(state):
    """Convert state to JSON-serializable format by handling special objects."""
    if not state:
        return state
    
    serialized = {}
    for key, value in state.items():
        if key == "messages" and value:
            # Convert LangChain messages to simple dicts
            serialized[key] = [
                {
                    "type": type(msg).__name__,
                    "content": getattr(msg, "content", str(msg))
                }
                for msg in value
            ]
        elif key == "stm" and value:
            # Convert STM to simple dict representation
            serialized[key] = {
                "summary": getattr(value, "summary", None),
                "turns_count": len(getattr(value, "turns", [])),
                "max_turns": getattr(value, "max_turns", None)
            }
        elif hasattr(value, "__dict__"):
            # Handle other complex objects by converting to string
            serialized[key] = str(value)
        else:
            # Keep simple types as-is
            serialized[key] = value
    
    return serialized


def cli_entry():
    """
    CLI entry point (matches pyproject.toml: firstline-ai = "firstline_ai.orchestrator:cli_entry").

    Usage:
      # single-shot
      firstline-ai "What's your return policy for handbags?"

      # interactive REPL with short-term memory
      firstline-ai --repl
        (Type /clear to reset memory, /exit to quit)
    """
    import argparse, json
    from .utils.stm import ShortTermMemory

    parser = argparse.ArgumentParser(description="FirstLine AI CLI")
    parser.add_argument("query", nargs="*", help="Retail query to process (omit to enter REPL)")
    parser.add_argument("--repl", action="store_true", help="Start interactive mode with STM")
    args = parser.parse_args()

    # Build LLM + graph once and reuse (STM persists across turns in REPL)
    llm = get_llm()
    llm_meta = get_llm_config()
    graph = build_graph(llm=llm, llm_meta=llm_meta)
    stm = ShortTermMemory()
    history: list[tuple[str, str]] = []

    if args.repl or not args.query:
        print("FirstLineAI REPL. Type /exit to quit, /clear to reset memory.\n")
        while True:
            try:
                user = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not user:
                continue
            if user.lower() in {"/exit", "/quit"}:
                break
            if user.lower() == "/clear":
                stm.reset()
                history = []
                print("(memory cleared)\n")
                continue

            history, state = process_retail_query(user, chat_history=history, graph=graph, stm=stm)
            print("Agent:", state.get("final_response", "(no response)"), "\n")
        return

    # Single-shot
    query = " ".join(args.query).strip()
    history, state = process_retail_query(query, chat_history=[], graph=graph, stm=stm)
    
    # Print full state JSON so you can inspect routing/results if needed
    serializable_state = _serialize_state_for_json(state)
    print(json.dumps(serializable_state, indent=2))
