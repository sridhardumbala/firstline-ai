import json
import re
import random
from typing import Dict, Any
from datetime import datetime
import uuid

from langchain_core.messages import SystemMessage, HumanMessage
from .prompts import router_system_prompt
from ..utils.intent import detect_action_required, detect_escalation_language
from firstline_ai.utils.debug import debug_print


# -------------------------------
# Trace helpers (lightweight, safe)
# -------------------------------

def _trace_init(state: Dict[str, Any], current_query: str) -> Dict[str, Any]:
    """Initialize per-message routing trace and attach to state."""
    trace = {
        "decision_id": (state.get("decision_id") or str(uuid.uuid4()))[:8],
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "query": current_query,
        "steps": []
    }
    state["routing_trace"] = trace
    return trace


def _trace_step(state: Dict[str, Any], rule: str, decision: str = None, reason: str = "", data: Dict[str, Any] = None):
    """Append a step to routing trace + emit a compact one-liner log."""
    t = state.get("routing_trace") or _trace_init(state, state.get("current_query", "") or "")
    step = {"rule": rule}
    if reason:
        step["reason"] = reason
    if decision:
        step["decision"] = decision
    if data is not None:
        step["data"] = data
    t["steps"].append(step)
    try:
        debug_print(f"[RouterTrace] rule={rule} decision={decision or '-'} reason={reason or '-'} data={data or {}}")
    except Exception:
        pass


def _trace_finalize(state: Dict[str, Any], final_decision: str):
    """Finalize trace and emit the final routing decision line."""
    t = state.get("routing_trace")
    if not t:
        return
    t["final_decision"] = final_decision
    try:
        stm = state.get("stm")
        turn_id = None
        if stm and hasattr(stm, "turn_id"):
            try:
                turn_id = stm.turn_id()
            except Exception:
                turn_id = None
        debug_print(
            f"[RouterDecision] turn={turn_id or '-'} id={t['decision_id']} "
            f"final={final_decision} query={t.get('query','')!r}"
        )
    except Exception:
        pass


# -------------------------------
# Core prompt & utilities
# -------------------------------

def _final_router_system_prompt() -> str:
    # Allow ASK as a valid "hold-and-clarify" outcome with optional 'ask' text
    return (
        router_system_prompt.strip()
        + """
Use the conversation summary and recent turns (if provided).
Return ONLY JSON (no prose, no code fences):
{ "route": "PRODUCT" | "ORDER" | "RETURNS" | "ESCALATE" | "ASK", "ask": "<optional-clarifying-one-liner>" }
- Use "ASK" when the message is a greeting/small-talk or vague/underspecified, and include a single concise question in "ask".
"""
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


def _is_first_turn(state: Dict[str, Any]) -> bool:
    stm = state.get("stm")
    if not stm:
        return True
    try:
        if hasattr(stm, "is_first_turn"):
            return stm.is_first_turn()
        u = sum(1 for r, _ in getattr(stm, "turns", []) if r == "user")
        a = sum(1 for r, _ in getattr(stm, "turns", []) if r == "agent")
        return u == 1 and a == 0 and not getattr(stm, "last_route", None)
    except Exception:
        return True


def _has_prior_turns(stm) -> bool:
    try:
        return (getattr(stm, "user_turns", 0) + getattr(stm, "agent_turns", 0)) > 1 or bool(stm.last_route)
    except Exception:
        return False


# Hints/regexes
_order_hint     = re.compile(r"\border\b", re.I)
_return_hint    = re.compile(r"\breturn(s)?\b", re.I)
GREETING_RE     = re.compile(r"^\s*(hi|hello|hey|yo|howdy|good (?:morning|afternoon|evening)|sup)\b[!.]?\s*$", re.I)
SMALLTALK_RE    = re.compile(r"\b(thanks|thank you|how are you|what'?s up|how'?s it going)\b", re.I)
AFFIRM_RE       = re.compile(r"^\s*(yes|yep|yeah|yup|sure|ok|okay|alright|sounds good|please|go ahead|that works)\s*[.!]?\s*$", re.I)
PRICE_ACTION_RE = re.compile(r"\bprice\s+(adjust(ment)?|match|protection|difference)\b", re.I)

# --- Minimal patch: robust order-tracking hints ---
TRACK_HINT_RE   = re.compile(r"\b(track|status|where(?:'s| is)?|locate|find)\b", re.I)
ORDER_TOKEN_RE  = re.compile(r"\b(?:ord(?:er)?)[\s\-#:]*[A-Z0-9]{3,}\b", re.I)  # matches "ORD6004", "order 6004", "order#6004"


def _mark_escalation(state: Dict[str, Any], reason: str, confidence: float) -> None:
    state["escalation_reason"] = reason
    state["escalation_confidence"] = float(confidence)
    stm = state.get("stm")
    if stm and hasattr(stm, "note_escalation"):
        try:
            stm.note_escalation(reason, confidence)
        except Exception:
            pass


def _is_low_info(query: str) -> bool:
    # --- Minimal patch awareness: order tracking is NOT low-info
    if TRACK_HINT_RE.search(query) and ORDER_TOKEN_RE.search(query):
        return False
    toks = re.findall(r"\w+", query or "")
    # Very short, non-tasky utterances: <= 3 tokens and no strong keywords
    if len(toks) <= 3 and not (_order_hint.search(query) or _return_hint.search(query)):
        return True
    return False


_CLARIFY_VARIANTS = [
    "Hi! I can help you <b>shop styles</b>, <b>check an order</b>, or <b>start a return</b>. What would you like to do?",
    "Welcome! Need to <b>find a style</b>, <b>track an order</b>, or <b>handle a return</b>?",
    "Hey there—looking for <b>new pieces</b>, need <b>order help</b>, or want to <b>start a return/exchange</b>?",
    "Hi! I can help with <b>styles</b>, <b>orders</b>, or <b>returns</b>. What should we do first?",
    "Hi! Shopping for something new, checking an order, or making a return—I’ve got you. What’s next?",
    "Hello! Whether it’s <b>styles</b>, <b>order status</b>, or <b>returns</b>, I’m here to help. How can I assist?",
]

def _default_clarify_message(stm=None) -> str:
    """Pick a random variant; avoid repeating the last one in-session."""
    n = len(_CLARIFY_VARIANTS)
    idx = random.randrange(n)
    if stm is not None:
        last_idx = getattr(stm, "last_clarify_idx", None)
        if n > 1 and last_idx is not None and idx == last_idx:
            idx = (idx + 1) % n  # simple anti-repeat nudge
        try:
            stm.last_clarify_idx = idx
        except Exception:
            pass
    text = _CLARIFY_VARIANTS[idx]
    examples = ['"Nike sneakers under $150"', '"Track ORD6005"', '"Return policy for handbags"']
    return f"{text}<br><small>Try {', '.join(examples)}.</small>"


# -------------------------------
# Router
# -------------------------------

def router(state: Dict[str, Any], llm=None) -> Dict[str, Any]:
    current_query = state.get("current_query", "") or ""
    decision_key = "SAFE_FALLBACK"

    # init trace early (always safe; you can gate on state.get("debug") if desired)
    _trace_init(state, current_query)

    # --- Compute debug/decision vars UP FRONT ---
    stm = state.get("stm")
    try:
        first_turn = _is_first_turn(state)
    except Exception:
        first_turn = True
    try:
        has_prior_turn = _has_prior_turns(stm) if stm else False
    except Exception:
        has_prior_turn = False
    try:
        explicit_human = detect_escalation_language(current_query)
    except Exception:
        explicit_human = False
    try:
        action_req, _action_hits = detect_action_required(current_query)
    except Exception:
        action_req, _action_hits = (False, [])

    # Log snapshot
    try:
        debug_print(
            f"[Router] first_turn={first_turn} action_req={action_req} explicit_human={explicit_human} "
            f"has_prior_turn={has_prior_turn} | {stm!r}"
        )
    except Exception:
        pass

    _trace_step(state, "vars.snapshot", data={
        "first_turn": first_turn,
        "has_prior_turn": has_prior_turn,
        "explicit_human": explicit_human,
        "action_req": action_req
    })

    # --- Cheap, explicit pre-checks (return early on clear signals) ---
    if explicit_human:
        _trace_step(state, "guard.explicit_human", decision="ESCALATE", reason="customer requested human")
        _mark_escalation(state, reason="explicit_human", confidence=0.95)
        _trace_finalize(state, "ESCALATE")
        return {**state, "routing_decision": "ESCALATE", "active_agent": "Router"}

    if action_req:
        _trace_step(state, "guard.action_required", decision="ESCALATE", reason="action keyword detected")
        state["action_required"] = True
        _mark_escalation(state, reason="action_request", confidence=0.90)
        _trace_finalize(state, "ESCALATE")
        return {**state, "routing_decision": "ESCALATE", "active_agent": "Router"}
    
    # Deterministic price-adjustment/match → escalate
    if PRICE_ACTION_RE.search(current_query):
        _trace_step(state, "guard.price_adjustment", decision="ESCALATE", reason="price adjustment/match/protection")
        state["action_required"] = True
        try:
            debug_print("[Router] price-adjustment detected → ESCALATE")
        except Exception:
            pass
        try:
            _mark_escalation(state, reason="price_adjustment", confidence=0.92)
        except Exception:
            pass
        _trace_finalize(state, "ESCALATE")
        return {**state, "routing_decision": "ESCALATE", "active_agent": "Router"}

    if stm and has_prior_turn and getattr(stm, "should_escalate", None):
        try:
            if stm.should_escalate(threshold_turns=4, threshold_errors=2):
                reason = "unresolved_turns" if getattr(stm, "unresolved_turns", 0) >= 4 else "tool_errors"
                _trace_step(state, "guard.stm_escalate", decision="ESCALATE", reason=reason)
                _mark_escalation(state, reason=reason, confidence=0.80)
                _trace_finalize(state, "ESCALATE")
                return {**state, "routing_decision": "ESCALATE", "active_agent": "Router"}
            else:
                _trace_step(state, "guard.stm_escalate", reason="threshold_not_met")
        except Exception as e:
            _trace_step(state, "guard.stm_escalate", reason=f"error:{e.__class__.__name__}")

    # --- Minimal patch: direct ORDER intent before low-info/greetings ---
    if (TRACK_HINT_RE.search(current_query) and ORDER_TOKEN_RE.search(current_query)) or _order_hint.search(current_query):
        _trace_step(state, "intent.order_detected", decision="ORDER", data={"match": "track+order_token or 'order' word"})
        if stm:
            try:
                stm.set_route("ORDER")
                _trace_step(state, "stm.set_route", data={"route": "ORDER"})
            except Exception as e:
                _trace_step(state, "stm.set_route.error", reason=str(e))
        _trace_finalize(state, "ORDER")
        return {**state, "routing_decision": "ORDER", "active_agent": "Router"}

    # --- Affirmation handling: reuse last route instead of ASK ---
    if stm and has_prior_turn and AFFIRM_RE.match(current_query):
        last_route = getattr(stm, "last_route", None)
        if last_route in {"PRODUCT", "ORDER", "RETURNS"}:
            debug_print(f"[Router] affirmation → reusing last_route={last_route}")
            _trace_step(state, "affirm.reuse_last_route", decision=last_route)
            _trace_finalize(state, last_route)
            return {**state, "routing_decision": last_route, "active_agent": "Router"}
        _trace_step(state, "affirm.no_last_route")

    # --- Small-talk / low-info handling (Router asks or reuses last route) ---
    # 1) Greetings/small talk -> clarify + end turn
    if GREETING_RE.match(current_query) or SMALLTALK_RE.search(current_query):
        _trace_step(state, "lowinfo.greeting_smalltalk", decision="SAFE_FALLBACK")
        ask_html = _default_clarify_message(stm)
        if stm:
            try:
                stm.add_agent(ask_html)
                stm.note_resolution(False)  # asked a question; not resolved yet
            except Exception:
                pass
        _trace_finalize(state, "SAFE_FALLBACK")
        return {**state, "routing_decision": "SAFE_FALLBACK", "active_agent": "Router", "final_response": ask_html}

    # 2) Other low-info replies -> reuse last route if we have one, else clarify
    if _is_low_info(current_query):
        last_route = getattr(stm, "last_route", None) if stm else None
        if last_route in {"PRODUCT", "ORDER", "RETURNS"}:
            debug_print(f"[Router] low-info continuation → reusing last_route={last_route}")
            _trace_step(state, "lowinfo.reuse_last_route", decision=last_route)
            _trace_finalize(state, last_route)
            return {**state, "routing_decision": last_route, "active_agent": "Router"}
        # No prior route to reuse -> clarify
        _trace_step(state, "lowinfo.no_last_route", decision="SAFE_FALLBACK")
        ask_html = _default_clarify_message(stm)
        if stm:
            try:
                stm.add_agent(ask_html)
                stm.note_resolution(False)
            except Exception:
                pass
        _trace_finalize(state, "SAFE_FALLBACK")
        return {**state, "routing_decision": "SAFE_FALLBACK", "active_agent": "Router", "final_response": ask_html}

    # No LLM? bail out safely
    if not llm:
        _trace_step(state, "llm.absent", decision="SAFE_FALLBACK", reason="LLM unavailable")
        _trace_finalize(state, "SAFE_FALLBACK")
        return {
            **state,
            "routing_decision": decision_key,
            "active_agent": "Router",
            "error": "LLM unavailable",
        }

    # --- LLM routing (supports ASK + optional 'ask') ---
    ask = ""
    try:
        msgs = [SystemMessage(content=_final_router_system_prompt())]
        if stm and getattr(stm, "as_router_context", None):
            try:
                ctx = stm.as_router_context()
                if ctx:
                    msgs.append(SystemMessage(content=f"Conversation context:\n{ctx}"))
            except Exception:
                pass
        msgs.append(HumanMessage(content=current_query))

        resp = llm.invoke(msgs)
        txt = _trim_code_fences(getattr(resp, "content", "") or "")
        parsed = json.loads(txt)
        route = str(parsed.get("route", "")).upper().strip()
        ask = (parsed.get("ask") or "").strip() if isinstance(parsed, dict) else ""
        _trace_step(state, "llm.raw", data={"parsed": {"route": route, "ask": bool(ask)}})

        if route in {"PRODUCT", "ORDER", "RETURNS", "ESCALATE", "ASK"}:
            decision_key = route
            _trace_step(state, "llm.route.accepted", decision=decision_key)
        else:
            state["error"] = f"Invalid LLM route '{route}'"
            _trace_step(state, "llm.route.invalid", reason=state["error"])
    except Exception as e:
        state["error"] = f"LLM routing error: {str(e)}"
        _trace_step(state, "llm.error", reason=state["error"])

    # If the LLM chose ASK, respond with clarifying prompt and end the turn
    if decision_key == "ASK":
        _trace_step(state, "ask.respond_with_clarify", decision="SAFE_FALLBACK", data={"ask_present": bool(ask)})
        ask_html = ask or _default_clarify_message(stm)
        if stm:
            try:
                stm.add_agent(ask_html)
                stm.note_resolution(False)
            except Exception:
                pass
        _trace_finalize(state, "SAFE_FALLBACK")
        return {**state, "routing_decision": "SAFE_FALLBACK", "active_agent": "Router", "final_response": ask_html}

    # --- First-turn safety override: never escalate on first turn unless explicit action/human ---
    if first_turn and decision_key == "ESCALATE" and not action_req and not explicit_human:
        override = None
        if _return_hint.search(current_query):
            override = "RETURNS"
        elif _order_hint.search(current_query):
            override = "ORDER"
        else:
            override = "PRODUCT"
        _trace_step(state, "safety.first_turn_override", decision=override, reason="no explicit human/action")
        decision_key = override

    # remember last route (record even on first turn)
    if stm and decision_key in {"PRODUCT", "ORDER", "RETURNS", "ESCALATE"}:
        try:
            stm.set_route(decision_key)
            _trace_step(state, "stm.set_route", data={"route": decision_key})
        except Exception as e:
            _trace_step(state, "stm.set_route.error", reason=str(e))

    # If final decision is ESCALATE (via LLM), mark reason if not already set
    if decision_key == "ESCALATE" and "escalation_reason" not in state:
        _mark_escalation(state, reason="llm_escalate", confidence=0.65)
        _trace_step(state, "escalation.mark_reason", data={"reason": "llm_escalate", "confidence": 0.65})

    _trace_finalize(state, decision_key)
    return {**state, "routing_decision": decision_key, "active_agent": "Router"}
