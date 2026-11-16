from typing import Dict, Any
import json
import re
from langchain_core.messages import SystemMessage, HumanMessage

try:
    from .prompts import escalation_agent_system_prompt
except Exception:
    from firstline_ai.agents.prompts import escalation_agent_system_prompt

# logging
try:
    from firstline_ai.utils.debug import debug_print
except Exception:
    def debug_print(*args, **kwargs): print(*args)

# --- PII regexes (lightweight) ---
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
ORDER_RE = re.compile(r"\bORD\d{4,}\b", re.I)

# Preference heuristics
PREF_EMAIL_PHRASES = re.compile(r"\b(prefer|best|reach|contact).{0,12}\bemail\b", re.I)
PREF_PHONE_PHRASES = re.compile(r"\b(prefer|best|reach|contact).{0,12}\b(phone|call|text|sms)\b", re.I)
BARE_EMAIL = re.compile(r"^\s*email\s*$", re.I)
BARE_PHONE = re.compile(r"^\s*(phone|call|text|sms)\s*$", re.I)

def _scrub(text: str) -> str:
    if not text:
        return text
    text = EMAIL_RE.sub("[email]", text)
    text = PHONE_RE.sub("[phone]", text)
    text = ORDER_RE.sub("[order_id]", text)
    return text

def _parse_contact_from_text(text: str) -> Dict[str, Any]:
    """Extract email/phone and bare preference hints from a single text."""
    if not text:
        return {"email": None, "phone": None, "preferred": None}
    email = None
    phone = None
    preferred = None

    m = EMAIL_RE.search(text)
    if m:
        email = m.group(0)

    m = PHONE_RE.search(text)
    if m:
        phone = m.group(0)

    # Preference detection (bare word or phrase)
    if BARE_EMAIL.search(text) or PREF_EMAIL_PHRASES.search(text):
        preferred = "email"
    elif BARE_PHONE.search(text) or PREF_PHONE_PHRASES.search(text):
        preferred = "phone"

    return {"email": email, "phone": phone, "preferred": preferred}

def _merge_contact_info(state: Dict[str, Any], info: Dict[str, Any]) -> Dict[str, Any]:
    """Merge parsed contact info into state['contact_info'] (in-turn convenience)."""
    ci = state.get("contact_info") or {}
    if info.get("email"):
        ci["email"] = info["email"]
    if info.get("phone"):
        ci["phone"] = info["phone"]
    if info.get("preferred"):
        ci["preferred"] = info["preferred"]
    state["contact_info"] = ci
    return ci

def _detect_presence_and_pref(state: Dict[str, Any], query: str, transcript: str) -> Dict[str, Any]:
    """
    Detect whether we already have contact info and a preferred method.
    Looks at:
      - latest user query,
      - short-term transcript,
      - tool outputs (rarely have email/phone, but harmless).
    Also folds in state['contact_info'] from this turn.
    """
    # Start with current-turn parsed info
    parsed = _parse_contact_from_text(query or "")
    _merge_contact_info(state, parsed)

    # Build a blob to scan (raw; scrub only for logs)
    blob = " ".join([
        query or "",
        transcript or "",
        json.dumps(state.get("order_results") or {}, ensure_ascii=False),
        json.dumps(state.get("contact_info") or {}, ensure_ascii=False),
    ])

    has_email = bool(EMAIL_RE.search(blob)) or bool((state.get("contact_info") or {}).get("email"))
    has_phone = bool(PHONE_RE.search(blob)) or bool((state.get("contact_info") or {}).get("phone"))

    preferred = (state.get("contact_info") or {}).get("preferred")
    if not preferred:
        # Phrase-based preference anywhere in the blob
        if PREF_EMAIL_PHRASES.search(blob) or BARE_EMAIL.search(query or ""):
            preferred = "email"
        elif PREF_PHONE_PHRASES.search(blob) or BARE_PHONE.search(query or ""):
            preferred = "phone"

    # Persist preferred if we just inferred it
    if preferred:
        state.setdefault("contact_info", {})["preferred"] = preferred

    return {"has_email": has_email, "has_phone": has_phone, "preferred": preferred}

def _build_handoff_payload(state: Dict[str, Any], query: str) -> Dict[str, Any]:
    stm = state.get("stm")
    transcript = stm.recent_transcript() if stm else ""
    presence = _detect_presence_and_pref(state, query, transcript)

    need_contact = not (presence["has_email"] or presence["has_phone"])
    need_preference = presence["preferred"] is None

    payload = {
        "last_route": getattr(stm, "last_route", None),
        "summary": getattr(stm, "summary", ""),
        "recent_transcript": transcript,
        "product_results": state.get("product_results"),
        "order_results": state.get("order_results"),
        "policy_results": state.get("policy_results"),
        "action_hint": state.get("action_required") or False,
        "errors": {
            "state_error": state.get("error"),
            "stm_tool_errors": getattr(stm, "tool_errors", 0) if stm else 0,
        },
        "escalation_reason": state.get("escalation_reason"),
        "escalation_confidence": state.get("escalation_confidence"),
        "contact_presence": presence,
        "missing_fields": {
            "contact": need_contact,
            "preference": need_preference,
        },
        "contact_info": state.get("contact_info") or {},
    }

    # Log scrubbed payload
    try:
        scrubbed = json.loads(_scrub(json.dumps(payload, ensure_ascii=False)))
        debug_print("[Escalation] Handoff payload:", level="INFO")
        debug_print(json.dumps(scrubbed, ensure_ascii=False, indent=2), level="INFO")
    except Exception:
        debug_print(f"[Escalation] Handoff payload (raw): {payload}", level="INFO")

    return payload

def escalation_agent(state: Dict[str, Any], llm=None) -> Dict[str, Any]:
    query = state.get("current_query", "") or ""
    handoff_payload = _build_handoff_payload(state, query)

    presence = handoff_payload["contact_presence"]
    need_contact = handoff_payload["missing_fields"]["contact"]
    need_preference = handoff_payload["missing_fields"]["preference"]

    # Same-window handoff phrasing
    desired_phrase = "I’ll bring a specialist into this chat to assist further."

    # Build the ask line for missing pieces
    if need_contact and need_preference:
        ask_line_text = "If we get disconnected, could you share a phone number or email, and which you’d prefer we use to reconnect?"
    elif need_contact and not need_preference:
        pref = presence["preferred"]  # should exist, but guard anyway
        ask_line_text = f"If we get disconnected, could you share your {pref or 'preferred contact'} so we can reconnect?"
    elif not need_contact and need_preference:
        ask_line_text = "If we get disconnected, which would you prefer we use to reconnect—phone or email?"
    else:
        ask_line_text = ""  # nothing missing

    if llm:
        ask_instruction = ("Do not ask for any additional information."
                           if not ask_line_text else
                           f"Ask exactly this in one sentence: {ask_line_text}")
        messages = [
            SystemMessage(content=escalation_agent_system_prompt),
            SystemMessage(content=f"Handoff context (JSON): {handoff_payload}"),
            HumanMessage(content=(
                f"Customer says: {query}\n\n"
                "Compose a brief, empathetic handoff message.\n"
                f"- Start with exactly: \"{desired_phrase}\"\n"
                "- Do NOT mention follow-up outside this chat or any timelines.\n"
                f"- {ask_instruction}\n"
                "- Keep it under 80 words."
            )),
        ]
        try:
            resp = llm.invoke(messages)
            final_html = (getattr(resp, "content", "") or "").strip()
        except Exception:
            final_html = (
                f"**[ESCALATION]**<br>{desired_phrase} "
                + (ask_line_text if ask_line_text else "")
            )
    else:
        final_html = (
            f"**[ESCALATION]**<br>{desired_phrase} "
            + (ask_line_text if ask_line_text else "")
        )

    # Record agent reply into STM
    if state.get("stm"):
        try:
            state["stm"].add_agent(final_html)
            state["stm"].note_resolution(True)
            if hasattr(state["stm"], "enter_escalation_cooldown"):
                state["stm"].enter_escalation_cooldown(1)
        except Exception:
            pass

    return {
        **state,
        "active_agent": "ESCALATE",
        "handoff_payload": handoff_payload,
        "final_response": final_html,
        "error": None,
    }
