import re
from typing import Tuple, List

# Non-exhaustive, tweak as you learn
ACTION_KEYWORDS = [
    # core changes
    r"\b(cancel|refund|exchange|replace|resend|reship|modify|change|update)\b",
    r"\b(change|update)\s+(address|shipping|delivery|payment|card|billing)\b",
    r"\b(dispute|chargeback|wrong item|damaged|missing item)\b",

    # price adjustments / price matches
    r"\bprice\s+(adjust(ment)?|match|protection|difference)\b",
    r"\b(price[-\s]?match(ing)?)\b",
    r"\b(adjust|credit)\s+(the\s+)?price\b",
    r"\bretro(active|actively)\s+(discount|credit|promo|coupon)\b",

    # promo/code changes after purchase
    r"\b(apply|add|use)\s+(promo|coupon|discount|code)\b.*\b(after|post[-\s]?purchase)\b",
    r"\brefund\b", r"\bchargeback\b", r"\bdispute\b", r"\bcancel\b", r"\bmodify\b",
    r"\bexchange\b", r"\bchange (?:address|size|color|payment|shipping)\b",
    r"\bupdate (?:address|payment|card|email)\b",
    r"\bresend\b", r"\bexpedite\b", r"\bpartial refund\b",
    r"\breturn\b.*\bstart\b", r"\bstart\b.*\breturn\b",
]

ESCALATION_KEYWORDS = [
    r"\b(human|agent|representative|manager|supervisor|real person)\b",
    r"\b(connect|talk|speak)\b.*\b(human|agent|rep)\b",
    r"\bescalat(e|ion)\b",
]

def detect_action_required(text: str) -> Tuple[bool, List[str]]:
    hits: List[str] = []
    t = text or ""
    for pat in ACTION_KEYWORDS:
        if re.search(pat, t, re.I):
            hits.append(pat)
    return (len(hits) > 0, hits)

def detect_escalation_language(text: str) -> bool:
    text_l = (text or "").lower()
    return any(re.search(kw, text_l) for kw in ESCALATION_KEYWORDS)
