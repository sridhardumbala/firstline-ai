from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque
from typing import Deque, Dict, Any, Optional, Tuple, List

@dataclass
class ShortTermMemory:
    max_turns: int = 4                      # how many turns the router sees
    turns: Deque[Tuple[str, str]] = field(default_factory=lambda: deque(maxlen=16))  # (role, text)
    summary: str = ""                       # rolling conversation summary
    last_route: Optional[str] = None        # PRODUCT | ORDER | RETURNS
    # explicit counters (robust “first turn” signal)
    user_turns: int = 0
    agent_turns: int = 0
    unresolved_turns: int = 0
    tool_errors: int = 0
    # --- Escalation telemetry ---
    escalations: int = 0
    last_escalation_reason: Optional[str] = None
    last_escalation_confidence: float = 0.0
    escalation_history: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=20))


    def note_resolution(self, resolved: bool) -> None:
        if resolved:
            self.unresolved_turns = 0
        else:
            self.unresolved_turns += 1

    def note_tool_error(self) -> None:
        self.tool_errors += 1

    def should_escalate(self, threshold_turns: int = 2, threshold_errors: int = 1) -> bool:
        return (self.unresolved_turns >= threshold_turns) or (self.tool_errors >= threshold_errors)

    def reset(self) -> None:
        self.turns.clear()
        self.summary = ""
        self.last_route = None
        self.user_turns = 0    
        self.agent_turns = 0   
        self.unresolved_turns = 0
        self.tool_errors = 0 
        self.escalations = 0
        self.last_escalation_reason = None
        self.last_escalation_confidence = 0.0
        self.escalation_history.clear()
       
    def note_escalation(self, reason: str, confidence: float = 0.5) -> None:
        """Record an escalation decision for observability."""
        self.escalations += 1
        self.last_escalation_reason = reason
        try:
            self.last_escalation_confidence = float(confidence)
        except Exception:
            self.last_escalation_confidence = 0.0
        self.escalation_history.append({
            "reason": reason,
            "confidence": self.last_escalation_confidence,
            "turn": {"user": self.user_turns, "agent": self.agent_turns},
        })

    def add_user(self, text: str) -> None:
        self.turns.append(("user", text or ""))
        self.user_turns += 1 

    def add_agent(self, text: str) -> None:
        self.turns.append(("agent", text or ""))
        self.agent_turns += 1 

    def set_route(self, route: Optional[str]) -> None:
        if route:
            self.last_route = route

    def is_first_turn(self) -> bool:
        """First message of the session (after Clear)."""
        return self.user_turns == 1 and self.agent_turns == 0 

    def recent_transcript(self, max_turns: Optional[int] = None) -> str:
        k = (max_turns or self.max_turns) * 2
        window: List[Tuple[str, str]] = list(self.turns)[-k:]
        lines = []
        for role, text in window:
            t = (text or "").strip()
            if len(t) > 600:
                t = t[:597] + "..."
            lines.append(f"{'User' if role=='user' else 'Agent'}: {t}")
        return "\n".join(lines)

    def as_router_context(self) -> str:
        """Compact context for routing."""
        parts: List[str] = []
        if self.summary:
            parts.append(f"Summary: {self.summary}")
        if self.last_route:
            parts.append(f"Last chosen route: {self.last_route}")
        transcript = self.recent_transcript()
        if transcript:
            parts.append(f"Recent turns:\n{transcript}")
        return "\n\n".join(parts).strip()
    
    def snapshot(self, tail_pairs: int = 1) -> dict:
        tail = list(self.turns)[-tail_pairs*2:]
        return {
            "user_turns": self.user_turns,
            "agent_turns": self.agent_turns,
            "last_route": self.last_route,
            "unresolved_turns": self.unresolved_turns,
            "tool_errors": self.tool_errors,
            "summary_len": len(self.summary or ""),
            "turns_len": len(self.turns or []),
            "escalations": self.escalations,
            "last_escalation_reason": self.last_escalation_reason,
            "last_escalation_confidence": self.last_escalation_confidence,
            "tail": [
                {"role": role, "text": (txt[:60] + "…") if txt and len(txt) > 60 else (txt or "")}
                for role, txt in tail
            ],
        }

    def __repr__(self) -> str:
        s = self.snapshot(tail_pairs=1)
        tail_str = " | ".join(f"{t['role']}:{t['text']}" for t in s["tail"])
        return (
            "STM{"
            f"user_turns={s['user_turns']}, agent_turns={s['agent_turns']}, "
            f"last_route={s['last_route']}, unresolved={s['unresolved_turns']}, "
            f"tool_errors={s['tool_errors']}, summary_len={s['summary_len']}, "
            f"escalations={s['escalations']}, last_escalation_reason={s['last_escalation_reason']}, "
            f"last_escalation_confidence={s['last_escalation_confidence']}, "
            f"turns_len={s['turns_len']}"
            + (f", tail=[{tail_str}]" if tail_str else "")
            + "}"
        )
