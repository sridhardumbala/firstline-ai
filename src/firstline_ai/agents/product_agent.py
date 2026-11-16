from typing import Dict, Any
import json
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from ..tools.search import search_products
from .prompts import product_agent_system_prompt  # keep same since file sits in same package

# --- Helpers ---------------------------------------------------------------

def _summarize_products_for_llm(result: Dict[str, Any]) -> str:
    """
    Convert tool results into a compact, LLM-friendly text block.
    Keep it deterministic and tight so token counts stay low.
    """
    products = (result or {}).get("products", []) or []
    count = len(products)
    if count == 0:
        return "No products found."

    lines = [f"Found {count} product(s):"]
    for idx, p in enumerate(products[:10], start=1):  # cap at 10 to keep prompts lean
        name = p.get("name", "N/A")
        brand = p.get("brand", "N/A")
        category = p.get("category", "N/A")
        price = p.get("price", "N/A")
        availability = p.get("availability", p.get("stock", "N/A"))
        desc = p.get("description", "")
        if desc and len(desc) > 180:
            desc = desc[:177] + "..."
        lines.append(
            f"{idx}. {name} | Brand: {brand} | Category: {category} | Price: {price} | Availability: {availability}"
            + (f"\n   Desc: {desc}" if desc else "")
        )
    return "\n".join(lines)


def _fallback_html(products: list) -> str:
    if not products:
        return "**[PRODUCT Agent]**<br>No products found for your query."
    items = "".join(
        f"<li><b>{p.get('name')}</b> — ${p.get('price')} "
        f"({p.get('brand')}, {p.get('category')})</li>"
        for p in products
    )
    return "**[PRODUCT Agent]**<br>Here are some options:<ul>" + items + "</ul>"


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

def product_agent(state: Dict[str, Any], llm=None) -> Dict[str, Any]:
    """
    Enhanced PRODUCT agent:
    1) Calls search_products(query)
    2) If llm is provided, feed STM context + results + product_agent_system_prompt + user query to model
    3) Otherwise, return the classic HTML fallback
    """
    query = state.get("current_query", "") or ""
    stm = state.get("stm")

    try:
        result = search_products(query, max_results=4)

        if isinstance(result, dict) and result.get("error"):
            if stm:
                try:
                    stm.note_tool_error()
                except Exception:
                    pass

        products = result.get("products", []) or []

        # If no LLM provided, keep current behavior (fallback HTML)
        if not llm:
            html = _fallback_html(products)
            # grow STM with agent reply + resolution guess
            if stm:
                try:
                    stm.add_agent(html)
                    stm.note_resolution("?" not in (html or ""))
                except Exception:
                    pass
            return {
                **state,
                "active_agent": "PRODUCT",
                "product_results": result,
                "final_response": html,
            }

        # Prepare messages for LLM
        tool_summary = _summarize_products_for_llm(result)

        messages = [
            SystemMessage(content=product_agent_system_prompt),
            # <<< inject STM context here (summary + last few turns) >>>
            *_stm_context_messages(stm, max_pairs=3),
            # tool context next
            SystemMessage(content=f"Product search tool results:\n{tool_summary}"),
            # current user intent
            # HumanMessage(content=(
                # f"Customer query: {query}\n\n"
                # "Task: Provide a concise, helpful answer using the tool results above. "
                # "If items are relevant, list 3–5 best fits with brand, price and a short tip. "
                # "If none fit, say so and ask a brief clarifying question."
            # )),
        ]

        response = llm.invoke(messages)
        agent_text = _trim_code_fences(getattr(response, "content", "") or "")

        # If the model returned JSON (some templates do), unwrap or render
        final_html = agent_text
        try:
            maybe_json = json.loads(agent_text)
            if isinstance(maybe_json, dict) and "answer" in maybe_json:
                final_html = maybe_json["answer"]
        except Exception:
            pass

        # Also append the agent text to any rolling message list if you keep one in state
        state_msgs = state.get("messages")
        if isinstance(state_msgs, list):
            try:
                state_msgs = state_msgs + [AIMessage(content=final_html)]
            except Exception:
                pass

        # Grow short-term memory with the agent reply
        if stm:
            try:
                stm.add_agent(final_html)
            except Exception:
                pass
            # Mark resolution (cheap heuristic: if we asked a follow-up question, not resolved)
            try:
                stm.note_resolution("?" not in (final_html or ""))
            except Exception:
                pass

        return {
            **state,
            "messages": state_msgs,
            "active_agent": "PRODUCT",
            "product_results": result,
            "final_response": final_html,
            "error": None,
        }

    except Exception as e:
        if state.get("stm"):
            try:
                state["stm"].note_tool_error()
            except Exception:
                pass

        return {
            **state,
            "active_agent": "PRODUCT",
            "error": str(e),
            "final_response": f"**[PRODUCT Agent Error]**<br>{str(e)}",
        }
