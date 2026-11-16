# src/firstline_ai/utils/debug.py

from __future__ import annotations
import json
import os
import re
import shutil
import sys
import textwrap
from datetime import datetime
from typing import Any, Mapping

# --- ANSI colors (zero-dep) ---
RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
COLORS = {
    "DEBUG": "\033[36m",   # cyan
    "INFO":  "\033[34m",   # blue
    "WARN":  "\033[33m",   # yellow
    "ERROR": "\033[31m",   # red
}

USE_COLOR = sys.stdout.isatty() and os.getenv("NO_COLOR", "0") != "1"
WRAP_WIDTH = max(60, min(140, shutil.get_terminal_size((100, 20)).columns))

def _ts() -> str:
    # ISO-like but compact
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def _clr(text: str, level: str) -> str:
    if not USE_COLOR:
        return text
    return f"{COLORS.get(level, '')}{text}{RESET}"

def _indent(text: str, indent: int = 2) -> str:
    pad = " " * indent
    return "\n".join(pad + line if line else line for line in text.splitlines())

def _maybe_parse_json(s: str) -> Any | None:
    s = s.strip()
    # Exact JSON
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            return None
    # Try to pull JSON after a colon (e.g., "Handoff payload: { ... }")
    m = re.search(r":\s*(\{.*\}|\[.*\])\s*$", s, flags=re.DOTALL)
    if m:
        chunk = m.group(1)
        try:
            return json.loads(chunk)
        except Exception:
            return None
    return None

def _format_payload(payload: Any) -> str:
    # dict/list -> pretty JSON; string -> wrap
    if isinstance(payload, (dict, list)):
        return json.dumps(payload, ensure_ascii=False, indent=2)
    if isinstance(payload, str):
        # try parse JSON inside string
        j = _maybe_parse_json(payload)
        if j is not None:
            return json.dumps(j, ensure_ascii=False, indent=2)
        return "\n".join(textwrap.wrap(payload, WRAP_WIDTH))
    return str(payload)

def debug_print(msg: Any, level: str = "INFO", component: str | None = None) -> None:
    """
    Smart logger:
      - colorized level + timestamp
      - optional component tag (e.g., "Router")
      - dict/list pretty-printed as JSON
      - wraps long lines for terminal
    Backwards-compatible with debug_print("string...").
    """
    level = (level or "INFO").upper()
    ts = _ts()
    lvl = _clr(level, level)
    head = f"[{ts}] [{lvl}]"
    if component:
        head += f" [{component}]"

    body = _format_payload(msg)
    # indent body so multi-line payloads are aligned
    out = f"{head} {body if '\n' not in body else ''}\n"
    if "\n" in body:
        out = f"{head}\n{_indent(body, 2)}\n"
    print(out, end="")

# Optional helpers (nice ergonomics)

def log_json(level: str = "INFO", component: str | None = None, **fields: Any) -> None:
    debug_print(fields, level=level, component=component)

def log_stm(stm: Any, level: str = "INFO", component: str | None = None, tail_pairs: int = 1) -> None:
    snap = None
    try:
        snap = stm.snapshot(tail_pairs=tail_pairs) if hasattr(stm, "snapshot") else None
    except Exception:
        snap = None
    debug_print({"stm": snap or repr(stm)}, level=level, component=component)
