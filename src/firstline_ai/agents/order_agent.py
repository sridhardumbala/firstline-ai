from typing import Dict, Any
import json
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from ..tools.orders import track_order
from .prompts import order_agent_system_prompt

# --- Helpers ---------------------------------------------------------------

def _summarize_order_for_llm(info: Dict[str, Any]) -> str:
    """Convert tool results into a compact, LLM-friendly text block."""
    if not info:
        return "Order tool returned no data."
    if not info.get("success"):
        return f"Order tool error: {info.get('error', 'Unknown issue')}"
    order_id = info.get("order_id", "N/A")
    customer = info.get("customer", "N/A")
    status = info.get("status", "N/A")
    expected = info.get("expected_delivery", "N/A")
    tracking = info.get("tracking_number") or "N/A"
    total = info.get("total", "N/A")
    prods = info.get("products", []) or []
    lines = [
        f"Order ID: {order_id}",
        f"Customer: {customer}",
        f"Status: {status}",
        f"Expected Delivery: {expected}",
        f"Tracking: {tracking}",
        f"Total: {total}",
    ]
    if prods:
        lines.append("Items:")
        for i, p in enumerate(prods[:20], start=1):
            lines.append(f"  {i}. {p}")
    else:
        lines.append("Items: None listed.")
    return "\n".join(lines)

def _fallback_html(info: Dict[str, Any]) -> str:
    if not info or not info.get("success"):
        msg = (info or {}).get("error", "Unable to find your order.")
        return f"**[ORDER Agent]**<br>{msg}"
    prods = info.get("products", []) or []
    prod_html = "<ul>" + "".join(f"<li>{p}</li>" for p in prods) + "</ul>" if prods else ""
    return (
        f"**[ORDER Agent]**<br>"
        f"Order <b>{info.get('order_id')}</b> for <b>{info.get('customer')}</b><br>"
        f"Status: <b>{info.get('status')}</b><br>"
        f"Expected delivery: {info.get('expected_delivery')}<br>"
        f"Tracking: {info.get('tracking_number') or 'N/A'}<br>"
        f"Total: ${info.get('total')}"
        f"{('<br>Items:' + prod_html) if prods else ''}"
    )

def _trim_code_fences(text: str) -> str:
    if not text:
        return text
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`").strip()
        if t[:4].lower() == "json":
            t = t[4:].strip()
    return t

def _stm_context_messages(stm, max_pairs: int = 3) -> list:
    """
    Build a minimal, token-friendly context from STM:
    - optional summary
    - the last `max_pairs` (user, agent) exchanges as proper chat roles
    """
    msgs = []
    if not stm:
        return msgs
    try:
        if getattr(stm, "summary", ""):
            msgs.append(SystemMessage(content=f"Conversation summary: {stm.summary}"))
        # Pull last k user/agent pairs (2k messages)
        turns = list(getattr(stm, "turns", []))[-(max_pairs * 2):]
        for role, text in turns:
            text = (text or "").strip()
            if not text:
                continue
            if role == "user":
                msgs.append(HumanMessage(content=text))
            else:
                msgs.append(AIMessage(content=text))
    except Exception:
        pass
    return msgs

# --- Agent -----------------------------------------------------------------

def order_agent(state: Dict[str, Any], llm=None) -> Dict[str, Any]:
    """
    Enhanced ORDER agent:
    1) Calls track_order(query)
    2) If llm is provided, feed STM context + tool results + user query to model
    3) Otherwise, return the classic HTML fallback
    """
    query = state.get("current_query", "") or ""
    stm = state.get("stm")

    try:
        info = track_order(query)

        # Note tool error into STM
        if not info.get("success"):
            if stm:
                try:
                    stm.note_tool_error()
                except Exception:
                    pass

        # If no LLM provided, keep current behavior (fallback HTML)
        if not llm:
            html = _fallback_html(info)
            # grow STM with agent reply + resolution guess
            if stm:
                try:
                    stm.add_agent(html)
                    stm.note_resolution("?" not in (html or ""))
                except Exception:
                    pass
            return {
                **state,
                "active_agent": "ORDER",
                "order_results": info,
                "final_response": html,
            }

        # Prepare messages for LLM
        tool_summary = _summarize_order_for_llm(info)

        messages = [
            SystemMessage(content=order_agent_system_prompt),
            # <<< inject STM context here (summary + last few turns) >>>
            *_stm_context_messages(stm, max_pairs=3),
            # tool context next
            SystemMessage(content=f"Order tool results:\n{tool_summary}"),
            # current user intent
            HumanMessage(content=(
                f"Customer query: {query}\n\n"
                "Task: Provide a clear, concise update using the tool results above. "
                "If tracking or delivery details exist, include them succinctly. "
                "If the order is not found or there is an error, ask for the minimal additional details needed "
                "(e.g., order ID, email, zip) in one short sentence."
            )),
        ]

        response = llm.invoke(messages)
        agent_text = _trim_code_fences(getattr(response, "content", "") or "")

        # Light JSON unwrap if someone returns {"answer": "..."}
        final_html = agent_text
        try:
            maybe_json = json.loads(agent_text)
            if isinstance(maybe_json, dict) and "answer" in maybe_json:
                final_html = maybe_json["answer"]
        except Exception:
            pass

        # Append to rolling messages (for your state viewer / debug)
        state_msgs = state.get("messages")
        if isinstance(state_msgs, list):
            try:
                state_msgs = state_msgs + [AIMessage(content=final_html)]
            except Exception:
                pass

        # Grow STM with the agent reply + mark resolution
        if stm:
            try:
                stm.add_agent(final_html)
            except Exception:
                pass
            try:
                stm.note_resolution("?" not in (final_html or ""))
            except Exception:
                pass

        return {
            **state,
            "messages": state_msgs,
            "active_agent": "ORDER",
            "order_results": info,
            "final_response": final_html,
            "error": None,
        }

    except Exception as e:
        if stm:
            try:
                stm.note_tool_error()
            except Exception:
                pass
        return {
            **state,
            "active_agent": "ORDER",
            "error": str(e),
            "final_response": f"**[ORDER Agent Error]**<br>{str(e)}",
        }
