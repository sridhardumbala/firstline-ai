# src/firstline_ai/agents/returns_agent.py
from typing import Dict, Any
import os
import json

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from ..tools.policies import get_return_policy
from ..tools.azure_vectorstore import search_with_responses_file_search  # NEW (AI Studio Responses + file_search)
from firstline_ai.utils.debug import debug_print  # for soft-fail logging

# Import system prompt for RETURNS agent
try:
    from .prompts import returns_agent_system_prompt
except Exception:
    from firstline_ai.agents.prompts import returns_agent_system_prompt  # absolute fallback


# --- Helpers ---------------------------------------------------------------

def _summarize_policies_for_llm(res: Dict[str, Any]) -> str:
    """
    Convert tool results into a compact, LLM-friendly block.
    Expect shape like: {"policies": [{"category","return_window","conditions","exceptions"}...]}
    """
    if not res:
        return "Policy tool returned no data."

    policies = res.get("policies", []) or []
    if not policies:
        return "No matching policies found for the query."

    lines = [f"Found {len(policies)} policy section(s):"]
    for i, p in enumerate(policies[:12], start=1):  # cap for brevity
        category = p.get("category", "General")
        window = p.get("return_window", "N/A")
        conditions = p.get("conditions", []) or []
        exceptions = p.get("exceptions", []) or []
        lines.append(f"{i}. Category: {category} | Return window: {window}")
        if conditions:
            lines.append("   Conditions:")
            for c in conditions[:8]:
                lines.append(f"     - {c}")
        if exceptions:
            lines.append("   Exceptions:")
            for e in exceptions[:8]:
                lines.append(f"     - {e}")
    return "\n".join(lines)


def _fallback_html(res: Dict[str, Any]) -> str:
    policies = (res or {}).get("policies", []) or []
    if not policies:
        return ("**[RETURNS Agent]**<br>"
                "Nordstrom has no set time limit for most returns, as long as items are in new or gently used "
                "condition with proof of purchase. Some categories (like luxury handbags, fine jewelry, or "
                "hygiene-sensitive items) may have specific restrictions. "
                "Do you have a particular product category in mind?")
    sections = []
    for p in policies:
        conds = "<li>" + "</li><li>".join(p.get("conditions", [])) + "</li>" if p.get("conditions") else ""
        excs = "<li>" + "</li><li>".join(p.get("exceptions", [])) + "</li>" if p.get("exceptions") else ""
        sections.append(
            f"<h4>{p.get('category')}</h4>"
            f"<b>Return window:</b> {p.get('return_window')}<br>"
            f"<b>Conditions:</b><ul>{conds}</ul>"
            f"{('<b>Exceptions:</b><ul>'+excs+'</ul>') if excs else ''}"
        )
    return "**[RETURNS Agent]**<br>" + "".join(sections)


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
    Minimal, token-friendly STM context:
    - optional rolling summary
    - last `max_pairs` (user, agent) exchanges as proper chat roles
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

def returns_agent(state: Dict[str, Any], llm=None) -> Dict[str, Any]:
    """
    Enhanced RETURNS agent with Azure vector store:
    1) Calls get_return_policy(query)
    2) Searches Azure AI Studio Responses + file_search (if configured)
    3) If llm is provided, feed STM context + KB findings + policy tool results + user query to model
    4) Otherwise, return the classic HTML fallback
    """
    query = state.get("current_query", "") or ""
    stm = state.get("stm")

    try:
        # 1) Existing policy tool call
        res = get_return_policy(query)

        if not res or (isinstance(res, dict) and res.get("error")):
            if stm:
                try:
                    stm.note_tool_error()
                except Exception:
                    pass

        # 2) Azure Vector Store (AI Studio Responses + file_search) - best-effort
        kb_results = None
        vs_answer = ""
        vs_id = os.getenv("AZURE_OPENAI_VECTOR_STORE_ID") or os.getenv("AZURE_VECTOR_STORE_ID")
        if vs_id:
            try:
                # Optional: pass a tiny STM breadcrumb as assistant context
                extra_msgs = []
                if stm and getattr(stm, "summary", ""):
                    extra_msgs.append({"role": "assistant", "content": f"(context) {stm.summary}"})

                vs = search_with_responses_file_search(
                    query=f"Returns policy question: {query}",
                    vector_store_id=vs_id,
                    max_output_tokens=500,
                    temperature=0.0,
                    system_instruction="You are a Nordstrom returns policy expert. Use file_search to ground your answer. Be concise.",
                    extra_messages=extra_msgs,
                )
                # Normalize to a simple diagnostics block we can stash in state
                kb_results = {
                    "ok": bool(vs.get("ok")),
                    "answer_present": bool(vs.get("answer")),
                    "citations": vs.get("citations") or [],
                    "error": vs.get("error"),
                }
                if vs.get("ok") and isinstance(vs.get("answer"), str) and vs["answer"].strip():
                    vs_answer = vs["answer"].strip()
                else:
                    debug_print(f"[RETURNS] vector-store not available/empty: {vs.get('error')}", level="WARN")
            except Exception as _vs_err:
                debug_print(f"[RETURNS] vector-store search error: {_vs_err}", level="WARN")
                kb_results = {"ok": False, "answer_present": False, "citations": [], "error": str(_vs_err)}
        else:
            debug_print("[RETURNS] No AZURE_OPENAI_VECTOR_STORE_ID configured; skipping file_search.", level="WARN")

        # 3) No LLM? Return fallback HTML (still record kb_results for diagnostics)
        if not llm:
            html = _fallback_html(res)
            if stm:
                try:
                    stm.add_agent(html)
                    stm.note_resolution("?" not in (html or ""))
                except Exception:
                    pass
            return {
                **state,
                "active_agent": "RETURNS",
                "policy_results": res,
                "kb_results": kb_results,
                "final_response": html,
            }

        # 4) Prepare messages for LLM (system -> STM -> KB -> tool -> user)
        tool_summary = _summarize_policies_for_llm(res)

        messages = [SystemMessage(content=returns_agent_system_prompt)]
        messages += _stm_context_messages(stm, max_pairs=3)

        if vs_answer:
            messages.append(SystemMessage(content=f"File search (vector store) findings:\n{vs_answer}"))

        messages.append(SystemMessage(content=f"Returns policy tool results:\n{tool_summary}"))

        messages.append(HumanMessage(content=(
            f"Customer query: {query}\n\n"
            "Task: Answer precisely using the most relevant information above. Prefer grounded 'File search' findings "
            "when they directly address the query; corroborate with the tool summary. If details are insufficient "
            "(e.g., product category or purchase channel), ask exactly one concise clarifying question. Keep the response "
            "short, customer-friendly, and avoid inventing policy details."
        )))

        response = llm.invoke(messages)
        agent_text = _trim_code_fences(getattr(response, "content", "") or "")

        # Optional JSON unwrapping if your template returns structured output
        final_html = agent_text
        try:
            maybe_json = json.loads(agent_text)
            if isinstance(maybe_json, dict) and "answer" in maybe_json:
                final_html = maybe_json["answer"]
        except Exception:
            pass

        # Rolling messages
        state_msgs = state.get("messages")
        if isinstance(state_msgs, list):
            try:
                state_msgs = state_msgs + [AIMessage(content=final_html)]
            except Exception:
                pass

        # STM updates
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
            "active_agent": "RETURNS",
            "policy_results": res,
            "kb_results": kb_results,   # keep for diagnostics / handoff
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
            "active_agent": "RETURNS",
            "error": str(e),
            "final_response": f"**[RETURNS Agent Error]**<br>{str(e)}",
        }
